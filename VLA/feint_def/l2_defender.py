"""Level-2 defender: the GreedyDefender plus the attacker's own ToM estimator, run in mirror.

The attacker (feint_sim.attacker) carries a Bayesian ToM (feint_sim.tom.ToM) that infers the defender's type and
simulates the defender's belief; its feints are driven by `def_belief_hat` (what it thinks I believe) and by rollouts
(`cut_now`: can it still cut to the far goal safely). Everything that estimator consumes is visible to the defender
too (the attacker's trajectory and the defender's own motion), so the defender can run the same estimator with the
roles swapped and read off *what the attacker thinks the defender believes*: a second-order quantity. On top of the
level-1 rule it adds two responses, mirroring the attacker's two triggers:

  hedge     while the attacker reads me as committed to a side (|b_hat| > commit_threshold) and a cut to the other goal
            is still open, shade the guard point toward my belief by only (1 - hedge) of the usual amount;
  patience  do not switch to ENGAGE while that cut is open: hold the (hedged) guard line until the attacker has
            passed the point where a cut can still beat me;
  counter   push the guard point toward the *other* goal by `counter` (belief units) while the cut is open: the
            attacker's rule cuts when it reads me as committed, so the committed side is the bait.

The 2nd-order record returned per step feeds the CoC ("Attacker thinks: ..."). The defender does not know the true
goal, so it never uses lay.G_true / decoy_side; "the other goal" is the one opposite to the side the attacker reads
me as committed to.
"""
from __future__ import annotations

import math

import numpy as np

from feint_sim import rules
from feint_sim.defender import GreedyDefender
from feint_sim.env import LaggedView
from feint_sim.kinematics import Body
from feint_sim.tom import ToM


class MirrorToM(ToM):
    """The attacker's estimator with a rollout toward an arbitrary goal (the attacker's `rollout` only knows G_true)."""

    def rollout_to(self, goal, H=None):
        H = self.H if H is None else H
        ta, g, r, de, la = self.map_type()
        i = self.map_index()
        L = self.lims[r]
        dvmax = L["v_max"]
        b = float(self.b[i])
        R, lay = self.R, self.lay
        dbody = Body(self.kin, dvmax, L["a_max"], L["w_max"], L["alpha_max"], self.dt, self.gain,
                     self.att_body.norm_clip, reverse=self.d_reverse, v_rev=dvmax * self.rev_ratio)
        own = self.own
        t = len(own) - 1
        a = own[-1]
        d = self.defender_state()
        gx, gy = goal
        future = []
        captured, reached, passed = False, False, False
        for k in range(H):
            idx = t + k - ta
            da = own[max(idx, 0)] if idx <= t else future[idx - t - 1]
            if k > 0:
                b = rules.belief_step(b, rules.goal_evidence(da, lay, R), g)
            dcx, dcy, _ = rules.command(d[0], d[1], b, da, lay, R, dvmax, de, la, age=t + k - max(idx, 0))
            ux, uy = gx - a[0], gy - a[1]
            n = math.hypot(ux, uy)
            a, _ = self.att_body.step(a, ux / n if n > 1e-9 else 0.0, uy / n if n > 1e-9 else 0.0)
            d, _ = dbody.step(d, dcx, dcy)
            future.append(a)
            dist = math.hypot(a[0] - d[0], a[1] - d[1])
            if math.hypot(a[0] - gx, a[1] - gy) <= self.r_goal:
                reached = True
                break
            if dist <= self.r_cap:
                captured = True
                break
            if a[1] > d[1] + self.r_cap:
                passed = True
        return {"captured": captured, "reached_goal": reached, "passed": passed,
                "safe": (not captured) and (reached or passed)}


class L2Defender:
    """Same constructor as GreedyDefender plus `lay`, `lag` (the attacker's observation lag of me) and the two
    level-2 knobs. act() takes the defender observation list the attacker sees (x, y, theta per step)."""

    def __init__(self, tau, g, rho, cfg, rng, p_err=None, sigma_cmd=None, depth=None, law=None, *, lay, lag=0,
                 hedge=0.5, patience=True, counter=0.0):
        self.base = GreedyDefender(tau, g, rho, cfg, rng, p_err=p_err, sigma_cmd=sigma_cmd, depth=depth, law=law)
        self.tau, self.g, self.rho, self.depth, self.law = self.base.tau, self.base.g, self.base.rho, self.base.depth, self.base.law
        self.limits, self.v_max, self.R, self.sigma_cmd, self.rng = self.base.limits, self.base.v_max, self.base.R, self.base.sigma_cmd, rng
        self.lay = lay
        self.tom = MirrorToM(lay, cfg)
        self.lag = int(lag)
        self.hedge = float(hedge)
        self.patience = bool(patience)
        self.counter = float(counter)
        self.commit_thr = cfg["tom"]["commit_threshold"]
        self.b = 0.0
        self.last = None

    def second_order(self, t, att_hist, def_obs):
        """Run the attacker's estimator on (attacker history, my observed motion) -> what it thinks about me."""
        view = LaggedView(def_obs, self.lag)
        view.set_time(t)
        self.tom.update(att_hist, view, self.lay)
        s = self.tom.summary()
        b_hat = s["def_belief_hat"]
        side = s["def_committed_side"]                  # 'L' / 'R' / 'none' as the attacker would read it
        other = None if side == "none" else (self.lay.G_L if side == "R" else self.lay.G_R)
        cut = self.tom.rollout_to(other) if other is not None else None
        return {"b_hat": b_hat, "att_reads_side": side, "att_tau_hat": s["tau_hat"], "att_type_entropy": s["type_entropy"],
                "att_expect_err": s["def_expect_err"], "cut_open": bool(cut and cut["safe"]), "obs_lag": self.lag}

    def act(self, t, att_hist, pdx, pdy, lay, def_obs):
        i = max(t - self.tau, 0)
        a = att_hist[i]
        self.b = rules.belief_step(self.b, rules.goal_evidence(a, lay, self.R), self.g)
        so = self.second_order(t, att_hist, def_obs)
        committed = so["att_reads_side"] != "none"
        bait = committed and so["cut_open"]
        b_eff = self.b
        if bait:   # it reads me as committed to one side and can still cut to the other: expect the cut
            sgn = 1.0 if so["att_reads_side"] == "R" else -1.0
            b_eff = max(-1.0, min(1.0, self.b * (1.0 - self.hedge) - self.counter * sgn))
        cx, cy, mode = rules.command(pdx, pdy, b_eff, a, lay, self.R, self.v_max, self.depth, self.law, age=t - i)
        held = False
        if self.patience and bait and mode == "ENGAGE":
            # hold the guard line instead: rules.command ENGAGEs purely by range, so recompute the GUARD branch
            cx, cy = _guard_command(pdx, pdy, b_eff, a, lay, self.R, self.v_max, self.depth, age=t - i)
            mode, held = "GUARD", True
        clean = (cx, cy)
        if self.sigma_cmd > 0:
            cx += self.rng.normal(0.0, self.sigma_cmd)
            cy += self.rng.normal(0.0, self.sigma_cmd)
        self.last = dict(so, b=self.b, b_eff=b_eff, bait=bait, hedged=bait, held_engage=held, mode=mode)
        return cx, cy, {"def_belief": self.b, "def_mode": mode, "def_cmd": [cx, cy], "err_burst": False,
                        "clean": clean, "l2": self.last}


def _guard_command(pdx, pdy, b, a, lay, R, v_max, depth, age):
    """The GUARD branch of rules.command (same math as rules.target with mode forced to GUARD)."""
    ax, ay = rules.extrapolate(a, age, R)
    PLx, PLy, PRx, PRy = rules.guard_points(ax, ay, lay, depth)
    w = 0.5 * (b + 1.0)
    gx, gy = R.K_p * (PLx + (PRx - PLx) * w - pdx), R.K_p * (PLy + (PRy - PLy) * w - pdy)
    n = math.hypot(gx, gy)
    sc = min(1.0, v_max / max(n, 1e-12))
    return gx * sc / v_max, gy * sc / v_max


def l2_policy(env, hedge=0.5, patience=True, lag=None, counter=0.0):
    """DefenderEnv policy: an L2Defender of the episode's defender type. `lag` None = the attacker's true lag of me
    (the episode's lag bucket); pass 0 to assume no lag. Re-created on every reset (checks env.t == 0)."""
    state = {"d": None, "index": None}

    def act(obs):
        if obs["t"] == 0 or state["d"] is None:
            tau, g, rho, depth, law = env.setup["defender_type"]
            state["d"] = L2Defender(tau, g, rho, env.cfg, env.defender.rng, p_err=env.setup["p_err"], depth=depth, law=law,
                                    lay=env.lay, lag=env.view.lag if lag is None else lag, hedge=hedge, patience=patience, counter=counter)
        cx, cy, info = state["d"].act(env.t, env.hist, env.d[0], env.d[1], env.lay, env.def_obs)
        act.last_info = info
        return (cx, cy)
    act.last_info = None
    return act
