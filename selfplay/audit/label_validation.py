"""Phase 2: validation of the hindsight labels and of the agreement rule (brief section 7), CPU only.

1. Model-defender rules against scripted truth: scripted games on the dev set; the motion rules for `committed`,
   `deceived` and `def_mode` (used when the defender is a model) against the scripted defender's own logged values.
2. Attacker labels against the SFT annotation: on the SFT training steps, the label (the scripted defender's logged
   truth) against what the SFT text says, per field; five disagreeing examples for any field below 70 %.
3. Defender `leaning` label against the SFT annotation: the SFT level-2 episodes are replayed to recover the
   attacker's states, the scripted belief is recomputed with the fixed lag and gain of the config, and the label is
   compared with the SFT text (section 3.7 of the diagnosis report, redone with the fixed values).
4. Agreement rule on the SFT data: how often the rule agrees with the recorded Decision (the brief asks for 95 %).

python -m selfplay.audit.label_validation --config configs/selfplay/rerun.yaml
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import setup

SIDE = {"L": "left", "R": "right", "none": "none"}


def rate(c):
    n = c[True] + c[False]
    return {"agree": round(c[True] / n, 4) if n else None, "n": n}


def main(argv=None):
    args, cfg, paths, run, say = setup("phase2-label-validation", argv=argv, extra={
        "--games": dict(type=int, default=200), "--l2-episodes": dict(type=int, default=1000),
        "--att-episodes": dict(type=int, default=1035)})
    import torch
    from feint_cr2.paths import DATASET_ROOT
    from feint_def.env import DefenderEnv
    from feint_sim import rules
    from .. import agreement as A, arena, hindsight as H, scenarios
    out, th = {}, H.thresholds(cfg)
    out["thresholds"] = th

    # 1. motion rules against scripted truth
    scen = scenarios.load(cfg["eval"].get("dev_set", "eval_dev"), cfg)
    rows = scen["scenarios"][: args.games]
    lab = H.Labeller(cfg, scen)
    res = {}
    for dfn in ("l1", "l2_passive"):
        games = arena.play(scen, arena.Scripted("attacker", "default"), arena.Scripted("defender", dfn), rows=rows)
        cnt, conf = defaultdict(Counter), Counter()
        for g in games:
            g["steps"] = {"attacker": [{"t": t} for t in range(0, g["length"], 2)]}
            for a, b in zip(lab.labels(g, "attacker"), lab.labels(g, "attacker", force_motion=True)):
                for f in ("committed", "deceived", "def_mode"):
                    if b[f] is not None:
                        cnt[f][a[f] == b[f]] += 1
                if b["committed"] is not None:
                    conf[f"truth {a['committed']} | motion {b['committed']}"] += 1
        res[dfn] = {f: rate(c) for f, c in cnt.items()} | {"committed_confusion": dict(conf.most_common())}
        say("1. motion rules vs scripted", dfn, json.dumps(res[dfn]))
        # the same rules with other thresholds, for the report (the config values are not changed here)
        sweep = {}
        for hs in (0.6, 1.2, 2.0):
            for fr in (0.15, 0.3, 0.5):
                c = Counter()
                for g in games:
                    tr = lab.trace(g)
                    for s_ in g["steps"]["attacker"]:
                        m = H.motion_committed(tr["deff"], s_["t"], tr["def_v_max"], int(round(hs / lab.dt)), fr)
                        if m is not None:
                            c[m == H.side_of(tr["scripted"]["b"][s_["t"]], th["commit_threshold"])] += 1
                sweep[f"committed horizon {hs} s, speed {fr}"] = rate(c)["agree"]
        for re_ in (0.26, 0.30, 0.34):
            c = Counter()
            for g in games:
                tr = lab.trace(g)
                for s_ in g["steps"]["attacker"]:
                    c[H.motion_mode(tr["att"], tr["deff"], s_["t"], re_) == tr["scripted"]["mode"][s_["t"]]] += 1
            sweep[f"def_mode r_engage {re_}"] = rate(c)["agree"]
        res[dfn]["threshold_sweep"] = sweep
        say("   sweep", dfn, json.dumps(sweep))
    out["motion_rules_vs_scripted_truth"] = res

    # 2. attacker labels against the SFT annotation (cache metadata: the attacker's own estimate against the oracle)
    metas, cnt, ex = {}, defaultdict(Counter), defaultdict(list)
    for p in sorted(Path(paths["sft_data_attacker"]).glob("shard_*.pt")):
        for e in torch.load(p):
            m = e["meta"]
            ep = (m["split"], m["episode_id"])
            if ep not in metas:
                metas[ep] = json.load(open(Path(DATASET_ROOT) / "episodes" / ep[0] / ep[1] / "meta.json"))
            em, t, o = metas[ep], m["tom"], m["oracle"]
            com = H.side_of(o["def_belief"], th["commit_threshold"])
            decoy = SIDE["R" if em["true_goal"] == "L" else "L"]
            pairs = {"committed": (SIDE[t["def_committed_side"]], com),
                     "deceived": ("deceived" if t["def_deceived"] else "not deceived", "deceived" if com == decoy else "not deceived"),
                     "def_mode": (t["def_mode_hat"], o["def_mode"]), "lag": (str(int(t["tau_hat"])), str(int(em["defender"]["tau"])))}
            for f, (sft, label) in pairs.items():
                cnt[f][sft == label] += 1
                if sft != label and len(ex[f]) < 5 and m["t"] > 10:
                    ex[f].append({"episode": ep[1], "t": m["t"], "sft_annotation": sft, "label": label})
    out["attacker_label_vs_sft"] = {f: rate(c) | ({"disagreeing_examples": ex[f]} if c[True] / (c[True] + c[False]) < 0.7 else {})
                                    for f, c in cnt.items()}
    say("2. attacker labels vs SFT annotation", json.dumps(out["attacker_label_vs_sft"]))

    # 3. defender `leaning` with fixed lag and gain, on replayed SFT level-2 episodes
    env = DefenderEnv("train")
    R = rules.RuleConsts(env.cfg)
    root = Path(paths["l2_episodes"]) / "train"
    eps = sorted(root.glob("ep*"))
    eps = eps[: args.l2_episodes]                 # consecutive episodes: the true goal alternates with the index
    label, match, pair, dev, examples = Counter(), Counter(), Counter(), 0.0, {}
    by = {k: defaultdict(Counter) for k in ("third", "kind", "decision")}
    for ep in eps:
        meta = json.load(open(ep / "meta.json"))
        rows_ = [json.loads(l) for l in open(ep / "states.jsonl")]
        env.reset(meta["index"])
        for r in rows_:
            dev = max(dev, abs(env.a[0] - r["attacker_pos"][0]), abs(env.a[1] - r["attacker_pos"][1]))
            env.step(r["action_noisy"])
        b = H.scripted_belief(np.asarray(env.hist), env.lay, R, th["lean_belief_gain"], th["lean_belief_lag"])
        true = SIDE[meta["true_goal"]]
        for r in rows_:
            t = r["t"]
            sft = H.side_of(r["belief"], th["lean_threshold"], "undecided")
            lab_ = "undecided" if abs(b[t]) < th["lean_threshold"] else true
            label[lab_] += 1; match[lab_ == sft] += 1; pair[f"label {lab_} | SFT {sft}"] += 1
            if lab_ != sft and len(examples) < 5 and (lab_, sft) not in examples and ep.name not in [e["episode"] for e in examples.values()]:
                examples[(lab_, sft)] = {"episode": ep.name, "t": t, "of": meta["length"], "true_goal": true,
                                         "honest_control": meta["honest_control"], "teacher_lag": meta["defender"]["tau"], "teacher_gain": meta["defender"]["g"],
                                         "sft_annotation": sft, "sft_belief": round(r["belief"], 3),
                                         "label": lab_, "recomputed_belief": round(float(b[t]), 3)}
            for k, v in (("third", ("first", "middle", "last")[min(2, int(3 * t / max(1, meta["length"])))]),
                         ("kind", "honest-control" if meta["honest_control"] else "feint"), ("decision", r["mode"])):
                by[k][v][lab_ == sft] += 1
                by[k][v]["undecided"] += lab_ == "undecided"
    n = sum(label.values())
    out["lean_label_vs_sft"] = {
        "episodes": len(eps), "steps": n, "replay_max_position_deviation": dev,
        "label_values": {k: round(v / n, 4) for k, v in sorted(label.items())}, "matches_sft_annotation": round(match[True] / n, 4),
        "label_by_sft": {k: round(v / n, 4) for k, v in sorted(pair.items())},
        "disagreeing_examples": list(examples.values()),
        **{f"by_{k}": {g: {"match": round(c[True] / (c[True] + c[False]), 4), "undecided": round(c["undecided"] / (c[True] + c[False]), 4),
                           "n": c[True] + c[False]} for g, c in sorted(d.items())} for k, d in by.items()}}
    say("3. leaning label (lag", th["lean_belief_lag"], "gain", th["lean_belief_gain"], ") vs SFT", json.dumps(out["lean_label_vs_sft"]))

    # 4. agreement rule on the SFT data
    cd, ca = defaultdict(Counter), defaultdict(Counter)
    for ep in eps:
        for l in open(ep / "states.jsonl"):
            r = json.loads(l)
            f = {"mode": r["mode"], "tag": r["l2"]["tag"] or None}
            cd[r["mode"]][bool(A.defender(f, r["action"], r["state"][:2], r["attacker_pos"]))] += 1
    aeps = sorted((Path(DATASET_ROOT) / "episodes" / "train").glob("ep*"))[: args.att_episodes]
    from feint_cr2.coc import decision_side
    for ep in aeps:
        m = json.load(open(ep / "meta.json"))
        lay = m["layout"]
        gt, gd = (lay["G_L"], lay["G_R"]) if m["true_goal"] == "L" else (lay["G_R"], lay["G_L"])
        for l in open(ep / "states.jsonl"):
            r = json.loads(l)
            it = r["intent"]
            side = decision_side({"mode": it["mode"], "action": r["action_clean"]}, it)
            ca[it["mode"]][bool(A.attacker({"mode": it["mode"], "side": side}, r["action_clean"], r["attacker"]["p"], gt, gd))] += 1
    tot = lambda d: rate(sum(d.values(), Counter()))
    out["agreement_rule_vs_sft_decision"] = {
        "defender": {"all": tot(cd), **{k: rate(v) for k, v in sorted(cd.items())}},
        "attacker": {"all": tot(ca), **{k: rate(v) for k, v in sorted(ca.items())}}}
    say("4. agreement rule vs SFT decision", json.dumps(out["agreement_rule_vs_sft_decision"]))
    json.dump(out, open(run / "summary.json", "w"), indent=1)
    say("wrote", run / "summary.json")


if __name__ == "__main__":
    main()
