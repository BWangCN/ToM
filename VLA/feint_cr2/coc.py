"""Chain-of-causation text for one dataset step, built only from what the expert itself believed.

Decision: CUT right
Defender: left, deceived, lag ~3, ENGAGE, cut safe
Because: It has bought the fake; the lane is open. ...
"""
from __future__ import annotations

import re

SIDE = {"L": "left", "R": "right", "none": "none"}


def decision_side(sample):
    mode = sample["mode"]
    if mode == "MISDIRECT":
        return "decoy"
    if mode in ("JAB", "CUT"):          # the lateral sign of the action itself (sequence strings only name the first jab)
        return "left" if sample["action"][0] < 0 else "right"
    return None


def build_coc(sample):
    t = sample["tom"]
    side = decision_side(sample)
    decision = sample["mode"] + (f" {side}" if side else "")
    defender = (f"{SIDE[t['def_committed_side']]}, {'deceived' if t['def_deceived'] else 'not deceived'}, "
                f"lag ~{int(t['tau_hat'])}, {t['def_mode_hat']}, cut {'safe' if t['cut_now_safe'] else 'unsafe'}")
    return f"Decision: {decision}\nDefender: {defender}\nBecause: {sample['reasoning']}"


_DEF = re.compile(r"Defender:\s*(\w+),\s*(not deceived|deceived),\s*lag ~(\d+),\s*(GUARD|ENGAGE),\s*cut (safe|unsafe)")


def parse_coc(text):
    out = {"decision": None, "side": None,
           "defender": {"committed": None, "deceived": None, "lag": None, "mode": None, "cut_safe": None},
           "because": None}
    for line in text.strip().split("\n"):
        line = line.strip()
        if line.startswith("Decision:"):
            parts = line[len("Decision:"):].split()
            if parts:
                out["decision"] = parts[0]
                out["side"] = parts[1] if len(parts) > 1 and parts[1] in ("left", "right", "decoy") else None
        elif line.startswith("Defender:"):
            m = _DEF.match(line)
            if m:
                out["defender"] = {"committed": m.group(1), "deceived": m.group(2) == "deceived",
                                   "lag": int(m.group(3)), "mode": m.group(4), "cut_safe": m.group(5) == "safe"}
        elif line.startswith("Because:"):
            out["because"] = line[len("Because:"):].strip()
    return out
