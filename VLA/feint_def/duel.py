"""Learned attacker vs learned defender in the feint-sim arena (both robots driven by external policies).

PYTHONPATH=VLA python -m feint_def.duel --attacker cr2 --att-checkpoint VLA/outputs/cr2_stage2_credited/final \
    --defender cr2 --def-checkpoint VLA/outputs/cr2def_stage2_all/final --split test_id --dataset-indices \
    --out VLA/outputs/duel/cr2_vs_cr2def.jsonl [--record-indices 263 518 211 --record-dir VLA/outputs/duel/showcase]

Attackers: cr2 (feint_cr2), pi05 (served from the `lerobot` env by feint_pi05.serve), honest (sprint at the true goal),
scripted (the dataset's expert; same as feint_def.evaluate). Defenders: cr2 (feint_def CR2) or scripted (GreedyDefender).
The episode setup (layout, starts, defender type for the scripted defender, true goal) is the released one for the index.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from feint_sim.env import check_termination, clip, unit
from feint_sim.generate import task_prompt

from .env import DefenderEnv, scripted_policy
from .evaluate import dataset_indices

LEROBOT_PY = str(Path.home() / "miniconda3/envs/lerobot/bin/python")
PI05_CKPT = "VLA/outputs/pi05_credited/checkpoints/012000/pretrained_model"
CR2_ATT_CKPT = "VLA/outputs/cr2_stage2_credited/final"
CR2_DEF_CKPT = "VLA/outputs/cr2def_stage2_all/final"


class DuelEnv(DefenderEnv):
    """DefenderEnv whose attacker is also external. step_both(att_action, def_action); obs_attacker()/obs_defender() per role."""

    def reset(self, index, **kw):
        super().reset(index, **kw)
        self.att_instruction = task_prompt(self.setup["true_goal"])
        return self.obs_attacker(), self.obs_defender()

    def obs_attacker(self):
        o = self._obs()
        o["instruction"] = self.att_instruction
        o["state"] = [self.a[0], self.a[1], self.a[4], self.a[5], self.a[6]]
        o["info"]["defender_pos"] = [self.d[0], self.d[1]]
        return o

    def obs_defender(self):
        return self._obs()

    def step_both(self, att_action, def_action, scripted_attacker=False):
        if self.outcome is not None:
            raise RuntimeError("episode is over; call reset()")
        dcx, dcy = (float(v) for v in np.asarray(def_action, dtype=float).reshape(-1)[:2])
        if scripted_attacker:
            self.view.set_time(self.t)
            (cx, cy), intent, _ = self.att.act(self.t, self.hist, self.view)
            self.last_intent = intent
            if self.sigma_a > 0:
                cx = clip(cx + self.r_noise.normal(0, self.sigma_a), -1, 1)
                cy = clip(cy + self.r_noise.normal(0, self.sigma_a), -1, 1)
        else:
            cx, cy = (float(v) for v in np.asarray(att_action, dtype=float).reshape(-1)[:2])
        self.a, _ = self.abody.step(self.a, cx, cy)
        self.d, _ = self.dbody.step(self.d, dcx, dcy)
        self.hist.append(self.a)
        self.def_obs.append(self._observe(self.d))
        self.t += 1
        self.outcome = check_termination(self.a, self.d, self.lay, self.cfg["sim"], self.t)
        self._push()
        return self.obs_attacker(), self.obs_defender()


class RemotePi05:
    """pi0.5 attacker running in the lerobot env (feint_pi05.serve) behind a pipe."""

    def __init__(self, checkpoint, n_action_steps=2, python=LEROBOT_PY):
        self.p = subprocess.Popen([python, "-m", "feint_pi05.serve", "--checkpoint", checkpoint,
                                   "--n-action-steps", str(n_action_steps)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, text=True,
                                  cwd=str(Path(__file__).resolve().parents[2]),
                                  env={**__import__("os").environ, "PYTHONPATH": "VLA"})
        r = json.loads(self.p.stdout.readline())
        assert r.get("ready"), r
        self.last_reasoning = ""

    def _call(self, req):
        self.p.stdin.write(json.dumps(req) + "\n"); self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("pi05 server died")
        return json.loads(line)

    def reset(self):
        self._call({"cmd": "reset"})

    def act(self, obs):
        buf = io.BytesIO(); Image.fromarray(obs["image"]).save(buf, format="PNG")
        r = self._call({"cmd": "act", "image": base64.b64encode(buf.getvalue()).decode(),
                        "instruction": obs["instruction"], "state": [float(v) for v in obs["state"]]})
        return np.asarray(r["action"], dtype=float)

    def close(self):
        self.p.stdin.close(); self.p.wait(timeout=30)


def make_attacker(kind, checkpoint, env, n_action_steps):
    """-> (act, reset, reasoning, scripted_flag)."""
    if kind == "cr2":
        from feint_cr2.policy import load_policy
        p = load_policy(checkpoint or CR2_ATT_CKPT, n_action_steps=n_action_steps)
        return p.act, p.reset, (lambda: p.last_reasoning), False
    if kind == "pi05":
        p = RemotePi05(checkpoint or PI05_CKPT, n_action_steps)
        return p.act, p.reset, (lambda: ""), False
    if kind == "honest":
        def act(obs):
            gx, gy = env.lay.G_true
            return unit(gx - obs["state"][0], gy - obs["state"][1])
        return act, None, (lambda: ""), False
    if kind == "scripted":
        return (lambda obs: None), None, (lambda: ""), True
    raise ValueError(kind)


def make_defender(kind, checkpoint, env, n_action_steps):
    if kind == "cr2":
        from feint_cr2.policy import load_policy
        p = load_policy(checkpoint or CR2_DEF_CKPT, n_action_steps=n_action_steps)
        return p.act, p.reset, (lambda: p.last_reasoning)
    if kind == "scripted":
        return scripted_policy(env), None, (lambda: "")
    raise ValueError(kind)


def play(env, index, att, dfn, record=None):
    (a_act, a_reset, a_reason, scripted_att), (d_act, d_reset, d_reason) = att, dfn
    ao, do = env.reset(index)
    for r in (a_reset, d_reset):
        if r:
            r()
    modes, frames, att_steps, def_steps, la, ld = Counter(), [ao["image"]], [], [], None, None
    while not ao["done"]:
        a = a_act(ao); d = d_act(do)
        if record is not None:
            for text, steps, last in ((a_reason(), att_steps, "la"), (d_reason(), def_steps, "ld")):
                prev = la if last == "la" else ld
                if text and text != prev:
                    steps.append({"t": ao["t"], "reasoning": text})
                    if last == "la": la = text
                    else: ld = text
        ao, do = env.step_both(a, d, scripted_attacker=scripted_att)
        if scripted_att and env.last_intent is not None:
            modes[env.last_intent["mode"]] += 1
        if record is not None:
            frames.append(ao["image"])
    info = ao["info"]
    row = {"index": index, "split": env.split, "outcome": info["outcome"], "attacker_win": info["outcome"] == "win",
           "length": ao["t"], "defender": info["defender"], "lag_bucket": info["lag_bucket"],
           "true_goal": info["true_goal"], "attacker_modes": dict(modes)}
    if record is not None:
        row["frames"], row["att_reasoning"], row["def_reasoning"] = frames, att_steps, def_steps
        row["att_instruction"], row["def_instruction"] = env.att_instruction, env.instruction
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--attacker", choices=("cr2", "pi05", "honest", "scripted"), required=True)
    ap.add_argument("--att-checkpoint", default=None)
    ap.add_argument("--defender", choices=("cr2", "scripted"), required=True)
    ap.add_argument("--def-checkpoint", default=None)
    ap.add_argument("--split", default="test_id")
    ap.add_argument("--n", type=int, default=562)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--dataset-indices", action="store_true")
    ap.add_argument("--n-action-steps", type=int, default=2)
    ap.add_argument("--out", default=None)
    ap.add_argument("--record-indices", type=int, nargs="*", default=None)
    ap.add_argument("--record-dir", default=None)
    a = ap.parse_args(argv)
    env = DuelEnv(a.split)
    att = make_attacker(a.attacker, a.att_checkpoint, env, a.n_action_steps)
    dfn = make_defender(a.defender, a.def_checkpoint, env, a.n_action_steps)
    label = f"{a.attacker}_vs_{a.defender}def"
    if a.record_indices is not None:
        from feint_cr2.record import write_mp4
        Path(a.record_dir).mkdir(parents=True, exist_ok=True)
        for i in a.record_indices:
            row = play(env, i, att, dfn, record=True)
            name = f"{label}_{a.split}_{i:03d}"
            write_mp4(row.pop("frames"), Path(a.record_dir) / f"{name}.mp4")
            row.update(policy=label, video=f"{name}.mp4")
            json.dump(row, open(Path(a.record_dir) / f"{name}.json", "w"), indent=1)
            print(name, row["outcome"], row["length"], "steps", flush=True)
        return
    idx = dataset_indices(a.split)[a.start:a.start + a.n] if a.dataset_indices else range(a.start, a.start + a.n)
    rows = []
    out = open(a.out, "w") if a.out else None
    for k, i in enumerate(idx):
        row = play(env, i, att, dfn); row["policy"] = label; rows.append(row)
        if out:
            out.write(json.dumps(row) + "\n"); out.flush()
        if (k + 1) % 20 == 0:
            print(f"{k+1}/{len(idx)} attacker win {sum(r['attacker_win'] for r in rows)/len(rows):.3f}", flush=True)
    n = len(rows)
    print(json.dumps({"split": a.split, "matchup": label, "n": n,
                      "attacker_win_rate": sum(r["attacker_win"] for r in rows) / n,
                      "defender_win_rate": 1 - sum(r["attacker_win"] for r in rows) / n,
                      "outcomes": dict(Counter(r["outcome"] for r in rows)),
                      "mean_length": sum(r["length"] for r in rows) / n}))


if __name__ == "__main__":
    main()
