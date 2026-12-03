"""The arena (brief section 6, task 1): N games between any attacker and any defender, in parallel.

All active games advance one decision step together. A model policy is called once per decision step with the
observations of every active game (in chunks of `batch_size`) and its first `n_action_steps` commands are executed;
a scripted policy is the simulator's own object and acts at every simulator step, as in the SFT evaluations.
For each game the arena returns both trajectories, each model's raw output and parsed fields at every decision step,
the scripted policies' logged internal variables, and the outcome.

The simulator is used as it is: ArenaEnv only stops DuelEnv from rendering a frame nobody reads.
"""
from __future__ import annotations

import time

import numpy as np

from . import config as C
from . import grammar as G

ATTACKER_KINDS = ("default", "feint_full", "far_only", "near_only", "honest_only")   # feint_sim.attacker.KINDS
DEFENDER_FAMILIES = ("l1", "l2_passive", "l2_bait", "l2_both")


def _env_class():
    from feint_def.duel import DuelEnv

    class ArenaEnv(DuelEnv):
        """DuelEnv that renders only when asked. reset() and step_both() are inherited unchanged; they call _obs()
        for return values the arena does not use, and each call draws the frame."""
        skip = True

        def _obs(self):
            if self.skip:
                return {"image": None, "instruction": self.instruction, "state": None, "t": self.t,
                        "done": self.outcome is not None, "info": {"outcome": self.outcome}}
            return super()._obs()

        def observe(self):
            """(attacker observation, defender observation), one rendered frame for both (it is the same frame)."""
            self.skip = False
            try:
                d = self._obs()
            finally:
                self.skip = True
            a = {**d, "instruction": self.att_instruction,
                 "state": [self.a[0], self.a[1], self.a[4], self.a[5], self.a[6]],
                 "info": {**d["info"], "defender_pos": [self.d[0], self.d[1]]}}
            return a, d

    return ArenaEnv


def make_env(scen):
    """One simulator instance for the scenario set `scen` (selfplay.scenarios)."""
    kw = {"splits": str(C.resolve(scen["splits_file"]))} if scen.get("splits_file") else {}
    return _env_class()(scen["split"], **kw)


# ---------------------------------------------------------------------------------------------------- policies

class Scripted:
    """A scripted policy of the simulator. attacker: one of ATTACKER_KINDS or 'honest_sprint'; defender: one of
    DEFENDER_FAMILIES. The classes are the existing ones, with their own random streams."""
    batched = False

    def __init__(self, role, kind):
        assert kind in ((ATTACKER_KINDS + ("honest_sprint",)) if role == "attacker" else DEFENDER_FAMILIES), kind
        self.role, self.kind, self.name = role, kind, kind

    def start(self, env):
        """Call after env.reset(). -> act(env) -> command, or None when the env's own scripted attacker moves."""
        if self.role == "attacker":
            if self.kind == "honest_sprint":
                from feint_sim.env import unit
                return lambda e: unit(e.lay.G_true[0] - e.a[0], e.lay.G_true[1] - e.a[1])
            if self.kind != "default":          # the env built the 'default' attacker; replace it by another kind
                from feint_sim.attacker import Attacker, sample_style
                rng = np.random.default_rng([env.setup["seed"], 11])
                env.style = sample_style(rng, env.cfg, self.kind)
                env.att = Attacker(env.lay, env.cfg, env.style, rng, env.tom, (env.a[0], env.a[1]), kind=self.kind)
            return None
        if self.kind == "l1":                   # feint_def.env.scripted_policy, keeping the rule's own log
            def act(e):
                cx, cy, info = e.defender.act(e.t, e.hist, e.d[0], e.d[1], e.lay)
                act.info = info
                return (cx, cy)
        else:
            from feint_def.l2_defender import VARIANTS, l2_policy
            inner = l2_policy(env, **VARIANTS[self.kind[3:]])

            def act(e):
                cmd = inner({"t": e.t})
                act.info = inner.last_info
                return cmd
        act.info = None
        return act


class TokenVLA:
    """A checkpoint acting through its 16 action tokens (brief section 15): temperature sampling from the full
    softmax, or greedy at temperature 0. A malformed output executes a zero command for the decision step."""
    batched = True

    def __init__(self, role, checkpoint, temperature, max_new_tokens, n_action_steps=2, mask_actions=False,
                 attn="flash_attention_2", name=None, keep_inputs=False, model=None, device="cuda"):
        from . import vla
        self.role, self.temperature, self.max_new, self.n, self.mask = role, temperature, max_new_tokens, n_action_steps, mask_actions
        # model = (vlm, processor, tokenizer, info) reuses a loaded model, e.g. the learner during training
        self.vlm, self.proc, self.tok, self.info = model or vla.load_vlm(checkpoint, device=device, attn=attn)
        self.name = name or f"sft_{role[:3]}"
        self.seconds, self.keep_inputs = 0.0, keep_inputs

    def query(self, obs_list, batch_size):
        import torch
        from feint_cr2.policy import clip_unit
        from . import vla
        out, t0 = [], time.time()
        for s in range(0, len(obs_list), batch_size):
            b = vla.batch_from_obs(self.proc, obs_list[s:s + batch_size], self.vlm.device, self.vlm.dtype)
            res = vla.generate(self.vlm, b, self.info, self.temperature, self.max_new, mask_actions=self.mask)
            for j, d in enumerate(vla.decode(self.tok, res, self.role)):
                p, n = d["parse"], int(res["length"][j])
                cmds = [[0.0, 0.0]] * self.n if p["malformed"] else [clip_unit(c).tolist() for c in p["chunk"][: self.n]]
                fields = None if p["fields"] is None else {k: v for k, v in p["fields"].items() if k != "because"}
                out.append({"commands": cmds, "record": {
                    "text": d["text"], "malformed": bool(p["malformed"]), "reason": p["reason"], "fields": fields,
                    "ids": res["ids"][j, :n].tolist(), "logp": [round(float(x), 5) for x in res["logp"][j, :n]],
                    **({"mask_removed": round(float(res["mask_removed"][j, :n].sum()), 6),
                        "mask_removed_max": round(float(res["mask_removed"][j, :n].max()), 6)} if "mask_removed" in res else {})}})
                if self.keep_inputs:                    # the exact model input of the step, for the rollout record
                    o = obs_list[s + j]
                    out[-1]["record"]["obs"] = {"image": o["image"], "instruction": o["instruction"], "state": list(o["state"])}
        self.seconds += time.time() - t0
        return out


class ExpertVLA:
    """The SFT + expert path, evaluation only: the VLM writes the reasoning and the flow-matching expert decodes the
    chunk, with the sampling settings of the reported numbers (feint_cr2.policy.FeintCR2Policy: temperature 0.6,
    top-p 0.98, 96 new tokens). The model call is the one FeintCR2Policy makes; here it takes a batch of games."""
    batched = True

    def __init__(self, role, checkpoint, n_action_steps=2, temperature=0.6, top_p=0.98, max_generation_length=96,
                 attn="flash_attention_2", name=None):
        from feint_cr2.policy import load_policy
        p = load_policy(checkpoint, n_action_steps=n_action_steps, temperature=temperature, top_p=top_p, attn=attn)
        self.role, self.model, self.proc, self.n = role, p.model, p.proc, n_action_steps
        self.temperature, self.top_p, self.max_len = temperature, top_p, max_generation_length
        self.name = name or f"sft_{role[:3]}"
        self.seconds = 0.0

    def query(self, obs_list, batch_size):
        import torch
        from PIL import Image
        from feint_cr2 import data as D
        from feint_cr2.policy import clip_unit
        out, t0, dev = [], time.time(), "cuda"
        for s in range(0, len(obs_list), batch_size):
            obs = obs_list[s:s + batch_size]
            B = len(obs)
            images = [Image.fromarray(np.ascontiguousarray(o["image"])) for o in obs]
            texts = [self.proc.apply_chat_template(D.messages(im, o["instruction"], o["state"]), tokenize=False,
                                                   add_generation_prompt=True) for im, o in zip(images, obs)]
            tok = self.proc(text=texts, images=images, return_tensors="pt", padding=True)
            tok = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in tok.items()}
            tok["pixel_values"] = tok["pixel_values"].to(self.model.vlm.dtype)
            data = {"ego_history_xyz": torch.zeros(B, 1, 1, 3, device=dev),
                    "ego_history_rot": torch.eye(3, device=dev).expand(B, 1, 1, 3, 3).clone(), "tokenized_data": tok}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                xyz, _rot, extra = self.model.sample_trajectories_from_data_with_vlm_rollout(
                    data, num_traj_samples=1, num_traj_sets=1, temperature=self.temperature, top_p=self.top_p,
                    return_extra=True, max_generation_length=self.max_len)
            cot = np.asarray(extra["cot"]).reshape(B)
            chunk = xyz.float().cpu().reshape(B, -1, xyz.shape[-1])[:, :, :2].numpy()
            for j in range(B):
                text, c = str(cot[j]), chunk[j]
                nan = not np.all(np.isfinite(c))
                fields, _ = G.parse_coc(self.role, text) if text else (None, None)
                fields = None if fields is None else {k: v for k, v in fields.items() if k != "because"}
                out.append({"commands": [clip_unit(x).tolist() for x in np.nan_to_num(c)[: self.n]], "record": {
                    "text": text, "malformed": bool(nan or not text or fields is None),
                    "reason": "nan" if nan else "no_marker" if not text else "coc" if fields is None else None,
                    "fields": fields}})
        self.seconds += time.time() - t0
        return out


# ---------------------------------------------------------------------------------------------------- games

def _state(s):
    return [round(float(s[i]), 5) for i in (0, 1, 4, 5, 6)]          # x, y, theta, v, omega


def _vel(s):
    return [round(float(s[2]), 5), round(float(s[3]), 5)]            # vx, vy (arena units per second)


def play(scen, attacker, defender, n_action_steps=2, batch_size=128, seed=0, envs=None, rows=None, progress=None):
    """Play every scenario of `scen` (or `rows`, a subset of scen['scenarios']) once. -> list of games, in order.

    game: the scenario's fields plus outcome, attacker_win, length (simulator steps), decision_steps,
    traj {attacker, defender: [[x, y, theta, v, omega] per simulator step, the start first]},
    cmd {role: [[cx, cy] per simulator step]} (None for the env's scripted attacker, whose command is not returned),
    steps {role: [{t, text, malformed, reason, fields, ids, logp} per decision step]} for model policies,
    scripted {role: [the rule's logged variables per simulator step]} for scripted policies."""
    import torch
    rows = scen["scenarios"] if rows is None else rows
    envs = envs if envs is not None else [make_env(scen) for _ in rows]
    pol = {"attacker": attacker, "defender": defender}
    games, act = [], {"attacker": {}, "defender": {}}
    for i, (env, sc) in enumerate(zip(envs, rows)):
        env.reset(sc["index"])
        assert env.setup["seed"] == sc["seed"] and env.setup["true_goal"] == sc["true_goal"], (sc, env.setup)
        for r in pol:
            if not pol[r].batched:
                act[r][i] = pol[r].start(env)
        games.append({**sc, "attacker": attacker.name, "defender": defender.name, "outcome": None,
                      "layout": env.lay.to_dict(), "v_max": {"attacker": env.abody.v_max, "defender": env.dbody.v_max},
                      "traj": {"attacker": [_state(env.a)], "defender": [_state(env.d)]},
                      "vel": {"attacker": [_vel(env.a)], "defender": [_vel(env.d)]},
                      "cmd": {"attacker": [], "defender": []}, "steps": {r: [] for r in pol if pol[r].batched},
                      "scripted": {r: [] for r in pol if not pol[r].batched}, "decision_steps": 0})
    torch.manual_seed(seed)
    active, t0 = list(range(len(rows))), time.time()
    while active:
        queue = {}
        if attacker.batched or defender.batched:
            obs = [envs[i].observe() for i in active]
            for k, r in enumerate(("attacker", "defender")):
                if pol[r].batched:
                    outs = pol[r].query([o[k] for o in obs], batch_size)
                    queue[r] = {i: o["commands"] for i, o in zip(active, outs)}
                    for i, o in zip(active, outs):
                        games[i]["steps"][r].append({"t": envs[i].t, **o["record"]})
        for i in active:
            games[i]["decision_steps"] += 1
        for k in range(n_action_steps):
            for i in active:
                env, g = envs[i], games[i]
                if env.outcome is not None:
                    continue
                a_act, d_act = act["attacker"].get(i), act["defender"].get(i)
                a = queue["attacker"][i][k] if attacker.batched else (a_act(env) if a_act else None)
                d = queue["defender"][i][k] if defender.batched else d_act(env)
                env.step_both(a, d, scripted_attacker=a is None)
                g["traj"]["attacker"].append(_state(env.a)); g["traj"]["defender"].append(_state(env.d))
                g["vel"]["attacker"].append(_vel(env.a)); g["vel"]["defender"].append(_vel(env.d))
                g["cmd"]["attacker"].append(None if a is None else [round(float(v), 5) for v in a])
                g["cmd"]["defender"].append([round(float(v), 5) for v in d])
                if not attacker.batched:
                    g["scripted"]["attacker"].append(None if a is not None or env.last_intent is None else env.last_intent["mode"])
                if not defender.batched:
                    info = d_act.info or {}
                    g["scripted"]["defender"].append({"b": round(float(info["def_belief"]), 4), "mode": info["def_mode"]}
                                                     if "def_belief" in info else None)
                if env.outcome is not None:
                    g.update(outcome=env.outcome, attacker_win=env.outcome == "win", length=env.t)
        active = [i for i in active if envs[i].outcome is None]
        if progress:
            progress(len(rows) - len(active), len(rows), time.time() - t0)
    return games
