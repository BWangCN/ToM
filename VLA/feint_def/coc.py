"""Chain-of-causation text for one DEFENDER step, built only from what the rule itself knows (its belief, its mode,
its lag, its distance estimate). The attacker's true goal or intent never enters.

Decision: GUARD left
Attacker: leaning left 0.49, far 0.52, seen ~4 steps late
Because: It is still outside my engage radius, so I hold the guard line between the goals, shaded toward the left as
its heading and position suggest.
"""
from __future__ import annotations

import math
import re

SIDE_T = 0.15      # |belief| below this = undecided


def lean(b):
    return "undecided" if abs(b) < SIDE_T else ("right" if b > 0 else "left")


def build_coc(mode, belief, tau, dist, r_engage, law, depth):
    side = lean(belief)
    decision = f"{mode} {side}" if mode == "GUARD" else mode
    rng = "far" if dist > r_engage else "close"
    attacker = f"leaning {side} {abs(belief):.2f}, {rng} {dist:.2f}, seen ~{int(tau)} steps late"
    if mode == "GUARD":
        shade = ("staying centered because its heading gives nothing away yet" if side == "undecided" else
                 f"shaded toward the {side} as its heading and position suggest")
        because = (f"It is still outside my engage radius, so I hold the guard line between the goals at depth "
                   f"{depth:.2f}, {shade}.")
    elif law == "bearing":
        because = "It is within reach, so I steer for its intercept point along its current velocity."
    else:
        because = "It is within reach, so I drive straight at where I expect it to be now."
    return f"Decision: {decision}\nAttacker: {attacker}\nBecause: {because}"


_ATT = re.compile(r"Attacker:\s*leaning (\w+) ([\d.]+), (far|close) ([\d.]+), seen ~(\d+) steps late")


def parse_coc(text):
    out = {"decision": None, "side": None, "attacker": {"lean": None, "conf": None, "range": None, "dist": None,
                                                        "lag": None}, "because": None}
    for line in text.strip().split("\n"):
        line = line.strip()
        if line.startswith("Decision:"):
            parts = line[len("Decision:"):].split()
            if parts:
                out["decision"] = parts[0]
                out["side"] = parts[1] if len(parts) > 1 else None
        elif line.startswith("Attacker:"):
            m = _ATT.match(line)
            if m:
                out["attacker"] = {"lean": m.group(1), "conf": float(m.group(2)), "range": m.group(3),
                                   "dist": float(m.group(4)), "lag": int(m.group(5))}
        elif line.startswith("Because:"):
            out["because"] = line[len("Because:"):].strip()
    return out
