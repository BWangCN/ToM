"""Hindsight labels (brief section 7 and section 15): for one finished game, the value every `belief` field should
have had at each decision step, or None when the game holds no evidence. The rules read simulator logs only
(positions, velocities, goals, and a scripted opponent's own parameters and logged variables); never a model's text.

A game is passed as a `trace`:
    true_goal   "L" | "R"
    lay         the simulator's layout object of the scenario
    att, deff   [T + 1, 7] simulator states (x, y, vx, vy, theta, v, omega), index = simulator step, the start first
    def_v_max   the defender body's top speed
    scripted    None against a model defender, else {"tau": int, "b": [T], "mode": [T]}: the scripted defender's
                reaction lag and its logged belief and mode at every simulator step

Defender field
    lean        the scripted belief recomputed from the attacker's trajectory with fixed lag and gain
                (labels.lean_belief_lag = 0, labels.lean_belief_gain = 0.25): "undecided" while |belief| is below
                lean_threshold, otherwise the true goal side.
Attacker fields
    committed   scripted defender: the side of its logged belief, "none" below commit_threshold.
                model defender: the side the defender moves toward over the next predict_horizon_s (mean lateral
                velocity above lateral_speed_frac of its top speed), else "none"; None if the game ends first.
    deceived    "deceived" iff the committed label is the decoy side; None when committed is None.
    lag         scripted defender: its tau. Model defender: None.
    def_mode    scripted defender: its logged mode. Model defender: ENGAGE iff the defender is within r_engage and
                the distance shrinks over the next 2 simulator steps, else GUARD.
"""
from __future__ import annotations

import math

import numpy as np

SIDE = {"L": "left", "R": "right"}
BELIEF_FIELDS = {"attacker": ("committed", "deceived", "lag", "def_mode"), "defender": ("lean",)}


def thresholds(cfg):
    import yaml
    from . import config as C
    th = dict(yaml.safe_load(open(C.resolve(cfg["paths"]["schema_map"])))["thresholds"])
    th["predict_horizon_s"] = cfg["labels"]["predict_horizon_s"]
    th["lean_belief_lag"] = cfg["labels"].get("lean_belief_lag", 0)
    th["lean_belief_gain"] = cfg["labels"].get("lean_belief_gain", 0.25)
    th["use_motion_rules"] = bool(cfg["labels"].get("use_motion_rules", False))
    return th


def scripted_belief(att, lay, R, gain, lag=0):
    """The scripted defender's belief filter run on an attacker trajectory: b[t] for t = 0 .. T - 1."""
    from feint_sim import rules
    b, out = 0.0, []
    for t in range(len(att) - 1):
        b = rules.belief_step(b, rules.goal_evidence(tuple(att[max(t - lag, 0)]), lay, R), gain)
        out.append(b)
    return out


def side_of(b, threshold, none="none"):
    return none if abs(b) < threshold else ("right" if b > 0 else "left")


def motion_committed(deff, t, v_max, horizon_steps, frac):
    """Model-defender rule for `committed`: mean lateral velocity over the next horizon; None if the game ends first."""
    if t + horizon_steps >= len(deff):
        return None
    vx = float(np.mean(deff[t + 1: t + 1 + horizon_steps, 2]))
    return "none" if abs(vx) < frac * v_max else ("right" if vx > 0 else "left")


def motion_mode(att, deff, t, r_engage):
    """Model-defender rule for `def_mode`."""
    d = np.linalg.norm(att[:, :2] - deff[:, :2], axis=1)
    k = min(t + 2, len(d) - 1)
    return "ENGAGE" if d[t] < r_engage and d[k] < d[t] else "GUARD"


def label_defender(trace, steps, th, R):
    b = scripted_belief(trace["att"], trace["lay"], R, th["lean_belief_gain"], th["lean_belief_lag"])
    true = SIDE[trace["true_goal"]]
    return [{"lean": "undecided" if abs(b[t]) < th["lean_threshold"] else true} for t in steps]


def label_attacker(trace, steps, th, R, dt, force_motion=False):
    """force_motion=True applies the model-defender rules even though the defender is scripted (rule validation).
    Against a model defender the motion rules are used only if labels.use_motion_rules is set; they did not reach
    90 % against scripted truth in phase 2, so by default those steps carry no label."""
    sc = None if force_motion else trace.get("scripted")
    if sc is None and not force_motion and not th.get("use_motion_rules", False):
        return [{"committed": None, "deceived": None, "lag": None, "def_mode": None} for _ in steps]
    decoy = SIDE["R" if trace["true_goal"] == "L" else "L"]
    H = int(round(th["predict_horizon_s"] / dt))
    out = []
    for t in steps:
        if sc is not None:
            com = side_of(sc["b"][t], th["commit_threshold"])
            lab = {"committed": com, "lag": str(int(sc["tau"])), "def_mode": sc["mode"][t]}
        else:
            com = motion_committed(trace["deff"], t, trace["def_v_max"], H, th["lateral_speed_frac"])
            lab = {"committed": com, "lag": None, "def_mode": motion_mode(trace["att"], trace["deff"], t, th["r_engage"])}
        lab["deceived"] = None if com is None else ("deceived" if com == decoy else "not deceived")
        out.append(lab)
    return out


# ------------------------------------------------------------------------------------------------- traces

def _states(traj, vel):
    """Arena columns (x, y, theta, v, omega) + (vx, vy) -> the simulator's 7-tuple layout."""
    t, v = np.asarray(traj, dtype=float), np.asarray(vel, dtype=float)
    return np.stack([t[:, 0], t[:, 1], v[:, 0], v[:, 1], t[:, 2], t[:, 3], t[:, 4]], 1)


def trace_from_game(game, lay):
    """An arena game (selfplay.arena.play) -> trace. `lay` = the layout object of the game's scenario."""
    sd = game["scripted"].get("defender")
    scripted = None
    if sd is not None and all(x is not None for x in sd):
        scripted = {"tau": game["defender_type"][0], "b": [x["b"] for x in sd], "mode": [x["mode"] for x in sd]}
    return {"true_goal": game["true_goal"], "lay": lay, "att": _states(game["traj"]["attacker"], game["vel"]["attacker"]),
            "deff": _states(game["traj"]["defender"], game["vel"]["defender"]), "def_v_max": game["v_max"]["defender"],
            "scripted": scripted}


class Labeller:
    """Labels for arena games of one scenario set. One simulator instance is kept to rebuild layouts."""

    def __init__(self, cfg, scen):
        from feint_sim import rules
        from . import arena
        self.env, self.th = arena.make_env(scen), thresholds(cfg)
        self.R, self.dt = rules.RuleConsts(self.env.cfg), self.env.cfg["sim"]["dt"]

    def trace(self, game):
        self.env.reset(game["index"])
        assert self.env.setup["seed"] == game["seed"]
        return trace_from_game(game, self.env.lay)

    def labels(self, game, role, force_motion=False):
        """-> one dict(field -> label or None) per decision step of `role` (the steps of game['steps'][role])."""
        tr, steps = self.trace(game), [s["t"] for s in game["steps"][role]]
        if role == "defender":
            return label_defender(tr, steps, self.th, self.R)
        return label_attacker(tr, steps, self.th, self.R, self.dt, force_motion)


def accuracy(written, labels, fields):
    """Belief accuracy per field over decision steps: share of labelled steps whose written value equals the label.
    written = list of parsed-field dicts (None for a malformed step). -> {field: (correct, labelled)}."""
    out = {f: [0, 0] for f in fields}
    for w, lab in zip(written, labels):
        for f in fields:
            if lab.get(f) is None:
                continue
            out[f][1] += 1
            out[f][0] += int(w is not None and str(w.get(f)) == str(lab[f]))
    return {f: tuple(v) for f, v in out.items()}
