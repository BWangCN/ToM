"""Defender-side training labels from the released episode logs (no re-simulation).

Every step of `episodes/<split>/<ep>/states.jsonl` records the defender's state, its post-update belief and mode
(`oracle`), and its noisy command `oracle.def_cmd` (= clean rule output + N(0, sigma_cmd) per axis). The attacker
dataset trains on `action_clean`, so the matching defender label is the clean rule output, recomputed here with the
simulator's own `rules.command` from the logged belief, the tau-delayed attacker state and the layout.

python -m feint_def.labels check --split train --n 200     # mode agreement and noise residual vs the logged command
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from feint_sim import load_config, repo_path
from feint_sim import rules
from feint_sim.embodiment import resolve
from feint_sim.env import Layout

from feint_pi05.paths import DATASET_ROOT

PROMPT = ("You are the orange robot. The blue robot is heading for one of the two green squares, but you are not "
          "told which. Intercept it before it gets there.")

_CFG = None


def cfg():
    global _CFG
    if _CFG is None:
        _CFG = resolve(load_config(repo_path("configs", "default.yaml")))
    return _CFG


def _att_tuple(a):
    return (a["p"][0], a["p"][1], a["v"][0], a["v"][1], a["theta"], a["speed"], a["omega"])


def defender_steps(ep_dir):
    """Per step: dict(t, state, action, action_noisy, mode, belief, tau_delay). state = [x, y, theta, v, omega]."""
    ep_dir = Path(ep_dir)
    meta = json.load(open(ep_dir / "meta.json"))
    lines = [json.loads(l) for l in open(ep_dir / "states.jsonl")]
    L = meta["layout"]
    lay = Layout(L["xL"], L["xR"], L["yg"], meta["true_goal"])
    dt = meta["defender"]
    tau, depth, law, rho = int(dt["tau"]), float(dt["depth"]), dt["law"], float(dt["rho"])
    c = cfg()
    R = rules.RuleConsts(c)
    v_max = rules.type_limits(rho, c)["v_max"]
    att = [_att_tuple(l["attacker"]) for l in lines]
    out = []
    for l in lines:
        t = l["t"]
        i = max(t - tau, 0)
        d = l["defender"]
        o = l["oracle"]
        cx, cy, mode = rules.command(d["p"][0], d["p"][1], o["def_belief"], att[i], lay, R, v_max, depth, law,
                                     age=t - i)
        est = rules.extrapolate(att[i], t - i, R)
        out.append({"t": t, "state": [d["p"][0], d["p"][1], d["theta"], d["speed"], d["omega"]],
                    "action": [cx, cy], "action_noisy": o["def_cmd"], "mode": mode, "mode_logged": o["def_mode"],
                    "belief": o["def_belief"], "err_burst": o["err_burst"], "att_est": [est[0], est[1]]})
    return meta, out


def check(split, n, dataset_root=DATASET_ROOT):
    eps = sorted((Path(dataset_root) / "episodes" / split).glob("ep*"))[:n]
    steps = agree = bursts = 0
    res = []
    for ep in eps:
        _, rows = defender_steps(ep)
        for r in rows:
            steps += 1
            agree += r["mode"] == r["mode_logged"]
            bursts += bool(r["err_burst"])
            res += [r["action_noisy"][0] - r["action"][0], r["action_noisy"][1] - r["action"][1]]
    mean = sum(res) / len(res)
    std = math.sqrt(sum((x - mean) ** 2 for x in res) / len(res))
    rep = {"split": split, "episodes": len(eps), "steps": steps, "mode_agreement": agree / steps,
           "err_bursts": bursts, "residual_mean": mean, "residual_std": std,
           "sigma_cmd": cfg()["defender"]["sigma_cmd"]}
    print(json.dumps(rep))
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check"])
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args(argv)
    check(a.split, a.n)


if __name__ == "__main__":
    main()
