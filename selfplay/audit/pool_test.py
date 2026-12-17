"""The versions of a self-play run (selfplay.rounds) on eval_test_v2: the cross-play matrix and the scripted opponents.

python -m selfplay.audit.pool_test --gpu 1 --run sp1 --out <file.jsonl>

Every version is loaded from the run's pool, so it plays in bf16, as it does when it is a frozen opponent in training.
Both sides sample at the rollout temperature of the config. Cells:
  matrix    attacker vI against defender vJ, every pair
  scripted  attacker vI against every defender family (the test scenarios hold both train and held-out (tau, g) combos);
            defender vJ against the held-out attacker kind and the fixed scripted attacker of phase 3
One JSON line per cell, with the outcome of every scenario. Cells already in --out are skipped, so the job can be resumed.
"""
import argparse
import json
import os
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/selfplay/steps8.yaml")
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=None, help="only the first n scenarios (for a smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    import torch
    import yaml
    from .. import agreement as A, arena, config as C, hindsight as H, scenarios, stats, vla
    cfg = C.load(a.config)
    paths = C.check_paths(cfg)
    pool = C.resolve(cfg["paths"]["output_root"]) / "runs" / a.run / "pool"
    vers = {r: sorted(int(p.stem.rsplit("_v", 1)[1]) for p in pool.glob(f"{r}_v*.pt")) for r in ("attacker", "defender")}
    opp = yaml.safe_load(open(C.REPO_ROOT / "configs" / "selfplay" / "opponents.yaml"))
    scen = scenarios.load(cfg["eval"]["test_set"], cfg)
    rows = scen["scenarios"][: a.n] if a.n else scen["scenarios"]
    lab = H.Labeller(cfg, scen)
    n_act, T = cfg["model"]["n_action_steps"], cfg["rollout"]["rollout_temperature"]
    models = {r: vla.load_vlm(paths[f"{r}_sft_ckpt"], device="cuda:0", attn=cfg["model"]["attn"]) for r in vers}
    loaded = {r: None for r in vers}

    def neural(role, k):
        if loaded[role] != k:
            models[role][0].load_state_dict(torch.load(pool / f"{role}_v{k}.pt", map_location="cpu"))
            loaded[role] = k
        return arena.TokenVLA(role, None, T, cfg["model"]["max_new_tokens"][role], n_act, cfg["rollout"]["mask_action_block"],
                              model=models[role], keep_inputs=False, name=f"{role}_v{k}")

    cells = [("matrix", f"v{i}", f"v{j}") for i in vers["attacker"] for j in vers["defender"]]
    cells += [("scripted", f"v{i}", fam) for i in vers["attacker"] for fam in opp["defender"]["families"]]
    cells += [("scripted", kind, f"v{j}") for j in vers["defender"] for kind in opp["attacker"]["held_out"] + ["feint_full"]]
    done = set()
    if os.path.exists(a.out):
        done = {(r["kind"], r["attacker"], r["defender"]) for r in map(json.loads, open(a.out))}
    out = open(a.out, "a")
    is_v = lambda s: s[0] == "v" and s[1:].isdigit()
    for kind, an, dn in cells:
        if (kind, an, dn) in done:
            continue
        att = neural("attacker", int(an[1:])) if is_v(an) else arena.Scripted("attacker", an)
        dfn = neural("defender", int(dn[1:])) if is_v(dn) else arena.Scripted("defender", dn)
        t0 = time.time()
        games = arena.play(scen, att, dfn, n_act, 128, a.seed, rows=rows)
        s = stats.summarize(games)
        wins = sum(g["attacker_win"] for g in games)
        lo, hi = stats.wilson(wins, len(games))
        row = {"kind": kind, "attacker": an, "defender": dn, "games": len(games), "attacker_wins": wins,
               "attacker_win_rate": wins / len(games), "wilson95": [lo, hi], "mean_length": s["mean_length_decision_steps"],
               "outcomes": {o: sum(g["outcome"] == o for g in games) for o in sorted({g["outcome"] for g in games})},
               "attacker_win_by_scenario": [bool(g["attacker_win"]) for g in games],
               "held_out_defender": [bool(g.get("held_out_defender")) for g in games], "models": {}}
        for role, name in (("attacker", an), ("defender", dn)):
            if not is_v(name):
                continue
            acc = {}
            for g in games:
                for f, (k, n) in H.accuracy([x["fields"] for x in g["steps"][role]], lab.labels(g, role), H.BELIEF_FIELDS[role]).items():
                    c = acc.setdefault(f, [0, 0]); c[0] += k; c[1] += n
            cs = [c for g in games for c in A.game_agreement(g, role) if c is not None]
            row["models"][role] = {"malformed_rate": s[role]["malformed_rate"],
                                   "belief_accuracy": {f: (k / n if n else None) for f, (k, n) in acc.items()},
                                   "belief_labelled": {f: n for f, (k, n) in acc.items()},
                                   "agreement_rate": sum(cs) / max(1, len(cs))}
        row["seconds"] = round(time.time() - t0, 1)
        print(json.dumps({k: v for k, v in row.items() if k not in ("attacker_win_by_scenario", "held_out_defender")}), flush=True)
        out.write(json.dumps(row) + "\n"); out.flush()
    print("all cells are done", flush=True)


if __name__ == "__main__":
    main()
