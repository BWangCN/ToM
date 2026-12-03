"""Agreement c (brief section 7): 1 when the declared Decision and the executed motion do not contradict each
other, else 0. The rule reads the declared Decision and the simulator log: the first executed command of the step
and the two robots' positions.

The Decision's values cannot be told apart from the motion alone in every case (a scripted defender engages by a
delayed estimate of the distance; a goal-aimed CUT moves like HONEST). So the rule flags clear contradictions only:

defender   ENGAGE while the attacker is farther than engage_far, or while the command does not head for the attacker
           (share of the command along the line to the attacker below engage_approach);
           GUARD (without the "holding" tag) while the attacker is nearer than guard_near.
attacker   HONEST or HESITATE while the command heads nearer to the decoy goal than to the true goal;
           MISDIRECT <side> while the command heads nearer to the other goal than to the named one;
           JAB <side> while the command's lateral component points to the other side;
           CUT while the command heads away from the true goal (more than cut_max_angle off).
           WITHHOLD is not checked.
A malformed step has no Decision; the trainer scores it separately.
"""
from __future__ import annotations

import math

import numpy as np

DEFAULT = {"engage_far": 0.34, "guard_near": 0.26, "engage_approach": 0.3, "cut_max_angle": 90.0}


def _angle(c, v):
    n = float(np.linalg.norm(c) * np.linalg.norm(v))
    return 180.0 if n < 1e-9 else math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(c, v)) / n))))


def defender(fields, cmd, p_def, p_att, th=DEFAULT):
    v = np.asarray(p_att, float) - np.asarray(p_def, float)
    d = float(np.linalg.norm(v))
    if fields["mode"] == "ENGAGE":
        n = float(np.linalg.norm(cmd))
        approach = 0.0 if n < 1e-9 or d < 1e-9 else float(np.dot(cmd, v)) / (n * d)
        return int(d <= th["engage_far"] and approach >= th["engage_approach"])
    return int(not (fields.get("tag") != "holding" and d < th["guard_near"]))


def attacker(fields, cmd, p_att, goal_true, goal_decoy, th=DEFAULT):
    """goal_true / goal_decoy = (x, y) of the two goals; the decoy is on the side opposite to the true goal."""
    c, p = np.asarray(cmd, float), np.asarray(p_att, float)
    at, ad = _angle(c, np.asarray(goal_true, float) - p), _angle(c, np.asarray(goal_decoy, float) - p)
    mode, side = fields["mode"], fields.get("side")
    if mode in ("HONEST", "HESITATE"):
        return int(not ad < at)
    if mode == "MISDIRECT":
        true_side = "right" if goal_true[0] > goal_decoy[0] else "left"
        named_is_true = side == true_side                     # "decoy" or the decoy side: the usual case
        return int(not (at < ad)) if not named_is_true else int(not (ad < at))
    if mode == "JAB":
        return int(side not in ("left", "right") or (c[0] > 0) == (side == "right") or abs(c[0]) < 1e-9)
    if mode == "CUT":
        return int(at <= th["cut_max_angle"])
    return 1


def game_agreement(game, role, th=DEFAULT):
    """c for every decision step of `role` in an arena game; None for a malformed step."""
    lay, out = game["layout"], []
    gt, gd = (lay["G_L"], lay["G_R"]) if game["true_goal"] == "L" else (lay["G_R"], lay["G_L"])
    for s in game["steps"][role]:
        t = s["t"]
        if s["malformed"] or s["fields"] is None:
            out.append(None)
            continue
        cmd, pa, pd = game["cmd"][role][t], game["traj"]["attacker"][t][:2], game["traj"]["defender"][t][:2]
        out.append(defender(s["fields"], cmd, pd, pa, th) if role == "defender" else attacker(s["fields"], cmd, pa, gt, gd, th))
    return out
