"""Outcome diversity inside groups (brief section 15, 2026-12-03): 64 eval_dev scenarios x 8 games, SFT against
SFT on the token path, and the share of groups whose 8 games do not all end the same way. A group whose games all
end alike gives the group-relative policy gradient no signal.

python -m selfplay.diversity --config configs/selfplay/rerun.yaml --temperature 0.5
python -m selfplay.diversity --config configs/selfplay/rerun.yaml --temperature 0.7 --mask
"""
from __future__ import annotations

import json

from .audit.common import setup


def main(argv=None):
    args, cfg, paths, run, say = setup("phase1-diversity", need_mib=13000, argv=argv, extra={
        "--temperature": dict(type=float, required=True), "--mask": dict(action="store_true"),
        "--groups": dict(type=int, default=64), "--games": dict(type=int, default=8), "--batch": dict(type=int, default=128)})
    from collections import Counter
    from . import arena, scenarios, stats
    scen = scenarios.load(cfg["eval"].get("dev_set", "eval_dev"), cfg)
    cells = {}
    for r in scen["scenarios"]:                                  # the same number of scenarios from every (rho, goal) cell
        cells.setdefault((r["defender_type"][2], r["true_goal"]), []).append(r)
    per = args.groups // len(cells)
    base = [r for k in sorted(cells) for r in cells[k][:per]]
    assert len(base) == args.groups, (len(base), args.groups)
    rows = [r for r in base for _ in range(args.games)]
    n_act, mx = cfg["model"]["n_action_steps"], cfg["model"]["max_new_tokens"]
    pol = {r: arena.TokenVLA(r, paths[f"{r}_sft_ckpt"], args.temperature, mx[r], n_act, args.mask, cfg["model"]["attn"]) for r in ("attacker", "defender")}
    games = arena.play(scen, pol["attacker"], pol["defender"], n_act, args.batch, args.seed, rows=rows)
    wins = [sum(g["attacker_win"] for g in games[k:k + args.games]) for k in range(0, len(games), args.games)]
    outc = [len({g["outcome"] for g in games[k:k + args.games]}) for k in range(0, len(games), args.games)]
    s = stats.summarize(games)
    res = {"setting": f"T{args.temperature:g}" + ("+mask" if args.mask else ""), "set": scen["name"], "groups": len(wins),
           "games_per_group": args.games, "mixed_groups": sum(0 < w < args.games for w in wins),
           "mixed_share": sum(0 < w < args.games for w in wins) / len(wins),
           "attacker_wins_per_group": dict(sorted(Counter(wins).items())),
           "groups_with_more_than_one_outcome_type": sum(o > 1 for o in outc),
           "attacker_win_rate": s["attacker_win_rate"], "malformed": {r: s[r]["malformed_rate"] for r in ("attacker", "defender")},
           "mean_length_decision_steps": s["mean_length_decision_steps"]}
    with open(run / "games.jsonl", "w") as f:
        f.writelines(json.dumps({k: g[k] for k in ("seed", "outcome", "attacker_win", "length")}) + "\n" for g in games)
    json.dump(res, open(run / "summary.json", "w"), indent=1)
    say(json.dumps(res))


if __name__ == "__main__":
    main()
