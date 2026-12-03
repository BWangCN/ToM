"""Diagnosis, part 4: closed-loop swap test for the SFT defender. One component of the action path is exchanged at
a time and the games are played again on eval_test against scripted attackers.

  --text greedy    the reasoning text is the argmax text (the token path at temperature 0)
  --text sampled   the reasoning text is sampled as on the expert path (temperature 0.6, top-p 0.98)
  --action token   the 16 action tokens are decoded greedily after that text
  --action expert  the flow-matching expert decodes the chunk after that text
  --action expert_mean   the mean of 8 expert samples after that text
  --expert-noise   with --action token: the expert's own sampling noise (one expert sample minus the mean of 8) is
                   added to the executed token commands
  --noise S        Gaussian noise of standard deviation S per component is added to the executed commands
                   (one draw per decision step, the same for its two commands), then they are clipped as usual

greedy + token is the phase-1 token path at temperature 0 and sampled + expert is the phase-1 expert path; both are
run as controls of this harness.

python -m selfplay.diagnose.swap --text sampled --action token
"""
from __future__ import annotations

import json
import time

import numpy as np

from ..audit.common import setup


class SwapDefender:
    batched, name, role = True, "sft_def", "defender"

    def __init__(self, tp, text, action, noise, n_action_steps, seed, expert_noise=False):
        self.tp, self.text, self.action, self.noise, self.n = tp, text, action, noise, n_action_steps
        self.expert_noise = expert_noise
        self.rng, self.seconds = np.random.default_rng(seed), 0.0

    def query(self, obs_list, batch_size):
        from .. import grammar as G
        from .. import vla
        from .paths import clip_unit
        tp, e, out, t0 = self.tp, self.tp.cfg["expert"], [], time.time()
        cot_end = tp.info["ids"]["cot_end"]
        for s in range(0, len(obs_list), batch_size):
            obs = obs_list[s:s + batch_size]
            B = len(obs)
            prompt = vla.batch_from_obs(tp.proc, obs, tp.vlm.device, tp.vlm.dtype)
            items = tp.split(prompt)
            T, top_p = (0.0, 1.0) if self.text == "greedy" else (e["temperature"], e["top_p"])
            res = vla.generate(tp.vlm, prompt, tp.info, T, tp.max_new, top_p=top_p)
            tails, chunk = [], np.full((B, G.N_STEPS, 2), np.nan)
            for b in range(B):
                ids = res["ids"][b, : int(res["length"][b])]
                pos = (ids == cot_end).nonzero()
                tails.append(ids[: int(pos[0]) + 1] if len(pos) else None)
            sel = [b for b in range(B) if tails[b] is not None]
            if sel:
                pre = tp.join([items[b] for b in sel], [tails[b].to(tp.vlm.device) for b in sel])
                if self.action == "token":
                    chunk[sel] = tp.token_chunk(pre)[0]
                    if self.expert_noise:
                        ex = tp.expert_chunk(pre, 8)
                        chunk[sel] = chunk[sel] + (ex[:, 0] - ex.mean(1))
                elif self.action == "expert":
                    chunk[sel] = tp.expert_chunk(pre, 1)[:, 0]
                else:
                    chunk[sel] = tp.expert_chunk(pre, 8).mean(1)
            for b in range(B):
                text = "" if tails[b] is None else tp.tok.decode(tails[b], skip_special_tokens=False)
                coc = text.replace(G.COT_START, "").replace(G.COT_END, "")
                fields, _ = G.parse_coc("defender", coc) if text else (None, None)
                bad = not np.isfinite(chunk[b]).all()
                cmd = np.zeros((self.n, 2)) if bad else chunk[b, : self.n].copy()
                if self.noise > 0 and not bad:
                    cmd = cmd + self.rng.normal(0.0, self.noise, 2)[None]
                out.append({"commands": clip_unit(cmd).tolist(), "record": {
                    "text": text, "malformed": bool(bad or fields is None),
                    "reason": "action" if bad else "coc" if fields is None else None,
                    "fields": None if fields is None else {k: v for k, v in fields.items() if k != "because"}}})
        self.seconds += time.time() - t0
        return out


def main(argv=None):
    args, cfg, paths, run, say = setup("swap", need_mib=16000, argv=argv, extra={
        "--text": dict(required=True, choices=("greedy", "sampled")), "--action": dict(required=True, choices=("token", "expert", "expert_mean")),
        "--expert-noise": dict(action="store_true"),
        "--noise": dict(type=float, default=0.0), "--kinds": dict(nargs="*", default=["default", "honest_only"]),
        "--batch": dict(type=int, default=128), "--n": dict(type=int, default=None)})
    import torch
    from .. import arena, scenarios, stats
    from .paths import TwoPaths
    label = (f"{args.text} text + {args.action} action" + (f" + noise {args.noise:g}" if args.noise else "")
             + (" + expert sampling noise" if args.expert_noise else ""))
    say("setting:", label)
    tp = TwoPaths("defender", paths, cfg)
    scen = scenarios.load("eval_test", cfg)
    rows = scen["scenarios"][: args.n] if args.n else scen["scenarios"]
    envs = [arena.make_env(scen) for _ in rows]
    (run / "games").mkdir()
    res = {}
    for kind in args.kinds:
        dfn = SwapDefender(tp, args.text, args.action, args.noise, cfg["model"]["n_action_steps"], args.seed, args.expert_noise)
        t0 = time.time()
        games = arena.play(scen, arena.Scripted("attacker", kind), dfn, cfg["model"]["n_action_steps"], args.batch,
                           args.seed, envs=envs, rows=rows)
        s = stats.summarize(games)
        s.update(setting=label, attacker=kind, seconds=round(time.time() - t0, 1))
        with open(run / "games" / f"{kind}__sft_def.jsonl", "w") as f:
            f.writelines(json.dumps(g) + "\n" for g in games)
        res[kind] = s
        say(f"{label} | {kind}: attacker win {s['attacker_win_rate']:.3f} [{s['wilson95'][0]:.3f}, {s['wilson95'][1]:.3f}] n={s['games']}"
            f" | {s['mean_length_decision_steps']:.1f} decision steps | malformed {s['defender']['malformed_rate']:.4f} | {s['seconds']:.0f} s")
    json.dump(res, open(run / "summary.json", "w"), indent=1)
    say("peak GPU memory", round(torch.cuda.max_memory_allocated() / 2**20), "MiB")


if __name__ == "__main__":
    main()
