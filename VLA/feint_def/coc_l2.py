"""Chain-of-causation text for the level-2 defender: the level-1 lines plus one second-order line.

    Decision: GUARD left (hedged) | GUARD left (holding) | GUARD left | GUARD undecided | ENGAGE
    Attacker: leaning left 0.62, far 0.41, seen ~3 steps late            (my first-order read, as feint_def.coc)
    Attacker thinks: I am committed left (0.58); a cut right is open     (what its estimator says about me)
    Because: ...

Everything in the second-order line comes from the mirrored estimator (feint_def.l2_defender): the attacker's estimate
of my belief, whether it reads me as committed, and whether its rollout says a cut to the other goal is still safe.
No goal information (the defender never knows which square is real).
"""
from __future__ import annotations

import re

from .coc import SIDE_T, lean

_SIDE = {"L": "left", "R": "right"}


def build_coc_l2(mode, belief, tau, dist, r_engage, law, depth, l2):
    side = lean(belief)
    rng = "far" if dist > r_engage else "close"
    attacker = f"leaning {side} {abs(belief):.2f}, {rng} {dist:.2f}, seen ~{int(tau)} steps late"
    reads = l2["att_reads_side"]
    if reads == "none":
        thinks = f"I am undecided ({abs(l2['b_hat']):.2f})"
    else:
        other = "right" if reads == "L" else "left"
        thinks = f"I am committed {_SIDE[reads]} ({abs(l2['b_hat']):.2f}); " + (f"a cut {other} is open" if l2["cut_open"] else f"no cut {other} is open")
    bait = l2["bait"]
    if mode == "GUARD":
        tag = " (holding)" if l2["held_engage"] else (" (hedged)" if bait else "")
        decision = f"GUARD {side}{tag}"
        if l2["held_engage"]:
            other = "right" if reads == "L" else "left"
            because = (f"It is within reach, but it still has a cut to the {other} open, so I hold the guard line at depth "
                       f"{depth:.2f} instead of engaging until that door closes.")
        elif bait:
            other = "right" if reads == "L" else "left"
            because = (f"It reads me as committed to the {_SIDE[reads]} and can still cut {other}, so this lean may be bait: "
                       f"I shade only halfway toward it and keep the {other} covered.")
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
    return f"Decision: {decision}\nAttacker: {attacker}\nAttacker thinks: {thinks}\nBecause: {because}"


_DEC = re.compile(r"Decision:\s*(GUARD|ENGAGE)\s*(left|right|undecided)?\s*(\((hedged|holding)\))?")
_ATT = re.compile(r"Attacker:\s*leaning (\w+) ([\d.]+), (far|close) ([\d.]+), seen ~(\d+) steps late")
_THK = re.compile(r"Attacker thinks:\s*I am (undecided|committed (left|right)) \(([\d.]+)\)(?:; (a|no) cut (left|right) is open)?")


def parse_coc_l2(text):
    d, a, k = _DEC.search(text), _ATT.search(text), _THK.search(text)
    out = {"decision": d.group(1) if d else None, "side": d.group(2) if d else None, "tag": d.group(4) if d else None}
    if a:
        out["attacker"] = {"lean": a.group(1), "conf": float(a.group(2)), "range": a.group(3), "dist": float(a.group(4)), "lag": int(a.group(5))}
    if k:
        out["thinks"] = {"committed": k.group(2), "conf": float(k.group(3)), "cut_open": (k.group(4) == "a") if k.group(4) else None,
                         "cut_side": k.group(5)}
    m = re.search(r"Because:\s*(.*)", text, re.S)
    out["because"] = m.group(1).strip() if m else None
    return out
