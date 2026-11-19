"""Re-simulate the released episodes with the level-2 defender (feint_def.l2_defender) and write a defender-side
episode log in the dataset's layout: frames/tNNN.png (what the defender policy saw), states.jsonl, meta.json.

PYTHONPATH=VLA python -m feint_def.generate_l2 --variant both --split train --part 0 --nparts 12   # -> VLA/l2_data/both/episodes
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from PIL import Image

from feint_sim import rules

from .env import DefenderEnv
from .evaluate import dataset_indices
from .l2_defender import VARIANTS, l2_policy


def run_episode(env, index, pol, ep_dir, variant):
    (ep_dir / "frames").mkdir(parents=True, exist_ok=True)
    obs = env.reset(index)
    R = rules.RuleConsts(env.cfg)
    tau = env.setup["defender_type"][0]
    rows, modes = [], Counter()
    while not obs["done"]:
        Image.fromarray(obs["image"]).save(ep_dir / "frames" / f"t{obs['t']:03d}.png")
        cmd = pol(obs)
        info = pol.last_info
        t = obs["t"]
        i = max(t - tau, 0)
        est = rules.extrapolate(env.hist[i], t - i, R)
        l2 = {k: info["l2"][k] for k in ("b_hat", "att_reads_side", "cut_open", "bait", "bait_state", "bait_side", "tag", "held_engage",
                                          "b_eff", "att_tau_hat", "att_type_entropy", "sell")}
        rows.append({"t": t, "state": obs["state"], "action": list(info["clean"]), "action_noisy": list(info["def_cmd"]),
                     "mode": info["def_mode"], "belief": info["def_belief"], "att_est": [est[0], est[1]],
                     "attacker_pos": obs["info"]["attacker_pos"], "l2": l2, "image": f"frames/t{t:03d}.png"})
        obs = env.step(cmd)
        if obs["info"]["attacker_mode"]:
            modes[obs["info"]["attacker_mode"]] += 1
        rows[-1]["attacker_mode"] = obs["info"]["attacker_mode"]
    inf = obs["info"]
    meta = {"index": index, "split": env.split, "seed": env.setup["seed"], "true_goal": inf["true_goal"],
            "defender": dict(inf["defender"], role="L2", variant=variant, **VARIANTS[variant]), "lag_bucket": inf["lag_bucket"],
            "honest_control": inf["honest_control"], "outcome": inf["outcome"], "length": obs["t"],
            "attacker_modes": dict(modes), "layout": env.lay.to_dict()}
    with open(ep_dir / "states.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump(meta, open(ep_dir / "meta.json", "w"), indent=1)
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--variant", default="both", choices=sorted(VARIANTS))
    ap.add_argument("--out", default=None, help="default VLA/l2_data/<variant>/episodes")
    a = ap.parse_args(argv)
    a.out = a.out or f"VLA/l2_data/{a.variant}/episodes"
    env = DefenderEnv(a.split)
    pol = l2_policy(env, **VARIANTS[a.variant])
    idx = dataset_indices(a.split)[a.part::a.nparts]
    if a.max_episodes:
        idx = idx[:a.max_episodes]
    out = Path(a.out) / a.split
    wins, n = 0, 0
    for k, i in enumerate(idx):
        m = run_episode(env, i, pol, out / f"ep{i:06d}", a.variant)
        wins += m["outcome"] != "win"; n += 1
        if (k + 1) % 50 == 0:
            print(f"{a.split} part {a.part}: {k+1}/{len(idx)} defender win {wins/n:.3f}", flush=True)
    print(json.dumps({"split": a.split, "part": a.part, "episodes": n, "defender_win_rate": wins / max(n, 1)}), flush=True)


if __name__ == "__main__":
    main()
