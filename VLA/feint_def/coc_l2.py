"""Chain-of-causation text for the level-2 defender. The level-1 lines, with the second-order read appended to the
Attacker line (format agreed in the hand-off note):

    Decision: GUARD left (bait) | GUARD right (catch) | GUARD left (holding) | GUARD left (hedged) | GUARD left | ENGAGE
    Attacker: leaning left 0.49, far 0.52, seen ~4 steps late, thinks I guard left, bait on
    Because: ...

"thinks I guard <left|right|none>" is the mirrored estimator's read of me (the attacker's committed-side judgement),
"bait <on|off|catch>" my second-order decision state. Only variables the rule computed; never the attacker's true goal.
"""
from __future__ import annotations

import re

from .coc import lean

_SIDE = {"L": "left", "R": "right", "none": "none"}


def build_coc_l2(mode, belief, tau, dist, r_engage, law, depth, l2):
    side = lean(belief)
    rng = "far" if dist > r_engage else "close"
    reads = _SIDE[l2["att_reads_side"]]
    other = {"left": "right", "right": "left"}.get(reads)
    state = l2.get("bait_state", "off")
    attacker = (f"leaning {side} {abs(belief):.2f}, {rng} {dist:.2f}, seen ~{int(tau)} steps late, "
                f"thinks I guard {reads}, bait {state}")
    tag = l2.get("tag", "")
    if mode == "GUARD":
        decision = f"GUARD {side}" + (f" ({tag})" if tag else "")
        if tag == "bait":
            bs = _SIDE[l2["bait_side"]]
            because = (f"It is selling the {bs} and does not read me as committed yet, so I lean hard {bs} like a quick "
                       f"defender would: once it believes I guard {bs} it will go the other way, and I can still get back.")
        elif tag == "catch":
            because = (f"It believes I guard {reads} and a cut {other} is open, so it is about to go {other}: I shift "
                       f"toward the {other} goal to meet it.")
        elif tag == "holding":
            because = (f"It is within reach, but it still has a cut to the {other} open, so I hold the guard line at depth "
                       f"{depth:.2f} instead of engaging until that door closes.")
        elif tag == "hedged":
            because = (f"It believes I guard {reads} and can still cut {other}, so my lean may be what it is playing on: "
                       f"I shade only halfway and keep the {other} covered.")
        else:
            shade = ("staying centered because its heading gives nothing away yet" if side == "undecided" else
                     f"shaded toward the {side} as its heading and position suggest")
            because = (f"It is still outside my engage radius, so I hold the guard line between the goals at depth "
                       f"{depth:.2f}, {shade}.")
    else:
        decision = "ENGAGE"
        if law == "bearing":
            because = "It is within reach and has no cut left, so I steer for its intercept point along its current velocity."
        else:
            because = "It is within reach and has no cut left, so I drive straight at where I expect it to be now."
    return f"Decision: {decision}\nAttacker: {attacker}\nBecause: {because}"


_DEC = re.compile(r"Decision:\s*(GUARD|ENGAGE)\s*(left|right|undecided)?\s*(?:\((bait|catch|hedged|holding)\))?")
_ATT = re.compile(r"Attacker:\s*leaning (\w+) ([\d.]+), (far|close) ([\d.]+), seen ~(\d+) steps late, "
                  r"thinks I guard (left|right|none), bait (on|off|catch)")


def parse_coc_l2(text):
    d, a = _DEC.search(text), _ATT.search(text)
    out = {"decision": d.group(1) if d else None, "side": d.group(2) if d else None, "tag": d.group(3) if d else None}
    if a:
        out["attacker"] = {"lean": a.group(1), "conf": float(a.group(2)), "range": a.group(3), "dist": float(a.group(4)),
                           "lag": int(a.group(5)), "thinks_i_guard": a.group(6), "bait": a.group(7)}
    m = re.search(r"Because:\s*(.*)", text, re.S)
    out["because"] = m.group(1).strip() if m else None
    return out
