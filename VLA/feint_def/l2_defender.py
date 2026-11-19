"""Level-2 defender: the GreedyDefender plus the attacker's own ToM estimator, run in mirror.

Second order, defender side (tom_definitions.md): "the attacker thinks [I guard A] -> it can use that to cut to B ->
do not commit early / catch it there". The attacker (feint_sim.attacker) carries a Bayesian ToM (feint_sim.tom.ToM)
that infers my type from my motion and simulates my belief from its own trajectory; it reads me as committed to a
side when that simulated belief passes commit_threshold (0.4), and its feints key on that read and on rollouts
(`cut_now`: can it still cut past me). Everything the estimator consumes is visible to me too, so I run the same
estimator with the roles swapped (MirrorToM) and obtain *what the attacker thinks I guard* as an internal variable.
The attacker's code is untouched; its judgement is modelled, not read.

Decisions computed from that variable every step (all optional knobs; with every knob off this is the GreedyDefender):

  hedge     it reads me as committed to a side and a cut to the other goal is open -> shade toward my belief by only
            (1 - hedge) of the usual amount;
  patience  in that state do not switch to ENGAGE: hold the guard line until the cut closes;
  bait      when it is close enough to read me, not yet reading me as committed, and selling side A with its heading,
            act like a high-gain defender toward A so that it reads me as committed to A (its 0.4 threshold, used
            against it) -- but only while I can still recover: (my offset / v_max + quarter turn / w_max + my lag)
            must be shorter than its cut time to B (dist(it, B) / v_att);
  catch     once it reads me as committed to A and a cut to B is open, its rule will go to B: shift the guard point
            toward B by `catch` (belief units) and engage as soon as its heading flips toward B.

The per-step record (`last`) is what the CoC's second-order text is built from. The defender never uses lay.G_true /
decoy_side: "the other goal" is the one opposite to the side it reads me as guarding.
"""
from __future__ import annotations

import math

from feint_sim import rules
from feint_sim.defender import GreedyDefender
from feint_sim.env import LaggedView
from feint_sim.kinematics import Body
from feint_sim.tom import ToM

READ_DIST = 0.5          # the attacker's NEAR switch is sampled in [0.30, 0.50]: beyond 0.5 it is not reading me yet
SELL_T = 0.15            # |goal evidence| of its heading above this = it is selling that side
BAIT_LEAN = 0.85         # belief I act on while baiting (a g = 0.8 defender's reaction)
BAIT_MARGIN_S = 0.2      # recovery must beat its cut by this much (s)
BAIT_MAX_STEPS = 12      # a bait pulse (lean + catch) lasts at most this long


class MirrorToM(ToM):
    """The attacker's estimator plus a rollout toward an arbitrary goal (its own `rollout` only knows G_true)."""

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


def _guard_command(pdx, pdy, b, a, lay, R, v_max, depth, age):
    """The GUARD branch of rules.command, usable at any range."""
    ax, ay = rules.extrapolate(a, age, R)
    PLx, PLy, PRx, PRy = rules.guard_points(ax, ay, lay, depth)
    w = 0.5 * (b + 1.0)
    gx, gy = R.K_p * (PLx + (PRx - PLx) * w - pdx), R.K_p * (PLy + (PRy - PLy) * w - pdy)
    n = math.hypot(gx, gy)
    sc = min(1.0, v_max / max(n, 1e-12))
    return gx * sc / v_max, gy * sc / v_max


def _guard_point(b, a, lay, R, depth, age):
    ax, ay = rules.extrapolate(a, age, R)
    PLx, PLy, PRx, PRy = rules.guard_points(ax, ay, lay, depth)
    w = 0.5 * (b + 1.0)
    return PLx + (PRx - PLx) * w, PLy + (PRy - PLy) * w


class L2Defender:
    def __init__(self, tau, g, rho, cfg, rng, p_err=None, sigma_cmd=None, depth=None, law=None, *, lay, lag=0,
                 hedge=0.5, patience=True, bait=False, catch=0.0, read_dist=READ_DIST):
        self.base = GreedyDefender(tau, g, rho, cfg, rng, p_err=p_err, sigma_cmd=sigma_cmd, depth=depth, law=law)
        self.tau, self.g, self.rho, self.depth, self.law = self.base.tau, self.base.g, self.base.rho, self.base.depth, self.base.law
        self.limits, self.v_max, self.R, self.sigma_cmd, self.rng = self.base.limits, self.base.v_max, self.base.R, self.base.sigma_cmd, rng
        self.w_max = self.limits["w_max"]
        self.v_att = float(cfg["attacker"]["v_max"])
        self.dt = float(cfg["sim"]["dt"])
        self.lay = lay
        self.tom = MirrorToM(lay, cfg)
        self.lag = int(lag)
        self.hedge, self.patience, self.bait_on, self.catch = float(hedge), bool(patience), bool(bait), float(catch)
        self.read_dist = float(read_dist)
        self.commit_thr = cfg["tom"]["commit_threshold"]
        self.b = 0.0
        self.bait_side = None          # 'L' / 'R' while a bait is running
        self.bait_bitten = False
        self.bait_steps = 0
        self.last = None

    # ------------------------------------------------------------------ second order
    def second_order(self, t, att_hist, def_obs):
        view = LaggedView(def_obs, self.lag)
        view.set_time(t)
        self.tom.update(att_hist, view, self.lay)
        s = self.tom.summary()
        side = s["def_committed_side"]                  # what it thinks I guard: 'L' / 'R' / 'none'
        other = None if side == "none" else (self.lay.G_L if side == "R" else self.lay.G_R)
        cut = self.tom.rollout_to(other) if other is not None else None
        return {"b_hat": s["def_belief_hat"], "att_reads_side": side, "cut_open": bool(cut and cut["safe"]),
                "att_tau_hat": s["tau_hat"], "att_type_entropy": s["type_entropy"], "obs_lag": self.lag}

    def recoverable(self, side, a, pdx, pdy, age):
        """Can I still cover the other goal if I lean to `side` now? offset / v_max + quarter turn / w_max + my lag
        against its straight run to the other goal."""
        sgn = 1.0 if side == "R" else -1.0
        bx, by = _guard_point(sgn * BAIT_LEAN, a, self.lay, self.R, self.depth, age)
        ox, oy = _guard_point(-sgn * 0.5, a, self.lay, self.R, self.depth, age)       # where I would need to be for B
        t_rec = math.hypot(bx - ox, by - oy) / self.v_max + (0.5 * math.pi) / self.w_max + self.tau * self.dt
        other = self.lay.G_L if side == "R" else self.lay.G_R
        ax, ay = rules.extrapolate(a, age, self.R)
        t_cut = math.hypot(other[0] - ax, other[1] - ay) / self.v_att
        return t_rec + BAIT_MARGIN_S < t_cut, t_rec, t_cut

    # ------------------------------------------------------------------ act
    def act(self, t, att_hist, pdx, pdy, lay, def_obs):
        i = max(t - self.tau, 0)
        a = att_hist[i]
        age = t - i
        self.b = rules.belief_step(self.b, rules.goal_evidence(a, lay, self.R), self.g)
        so = self.second_order(t, att_hist, def_obs)
        reads = so["att_reads_side"]
        ax, ay = rules.extrapolate(a, age, self.R)
        dist = math.hypot(ax - pdx, ay - pdy)
        e = rules.goal_evidence(a, lay, self.R)
        sell = "R" if e > SELL_T else ("L" if e < -SELL_T else None)
        committed = reads != "none"
        bait_state, b_eff, tag = "off", self.b, ""

        # ---- bait: a short pulse. While it is close, selling side A, not yet reading me as committed and my own read is
        # still open, lean hard toward A like a quick defender; the moment it reads me as committed to A, snap back
        # (catch: toward B by `catch`, or centre) and stay there until its heading flips toward B or the pulse expires.
        if self.bait_on:
            if self.bait_side is None and not committed and sell is not None and dist <= self.read_dist \
                    and abs(self.b) < self.commit_thr and self.recoverable(sell, a, pdx, pdy, age)[0]:
                self.bait_side, self.bait_bitten, self.bait_steps = sell, False, 0
            if self.bait_side is not None:
                sgn = 1.0 if self.bait_side == "R" else -1.0
                self.bait_steps += 1
                flipped = sell is not None and sell != self.bait_side
                if reads == self.bait_side:
                    self.bait_bitten = True
                if self.bait_bitten:
                    bait_state = "catch"
                    b_eff = max(-1.0, min(1.0, -sgn * self.catch))
                    if flipped or self.bait_steps > BAIT_MAX_STEPS or dist <= self.R.r_engage:
                        self.bait_side = None                                   # over: back to the real read
                        b_eff = self.b
                        bait_state = "off"
                elif not self.recoverable(self.bait_side, a, pdx, pdy, age)[0] or dist <= self.R.r_engage \
                        or self.bait_steps > BAIT_MAX_STEPS:
                    self.bait_side, bait_state = None, "off"                   # not taken in time: stop
                else:
                    bait_state = "on"
                    b_eff = sgn * BAIT_LEAN
        # ---- passive anti-feint (hedge / patience) when it already reads me as committed
        bait_passive = committed and so["cut_open"] and bait_state == "off"
        if bait_passive and self.hedge > 0:
            b_eff = self.b * (1.0 - self.hedge)
        cx, cy, mode = rules.command(pdx, pdy, b_eff, a, lay, self.R, self.v_max, self.depth, self.law, age=age)
        held = False
        if mode == "ENGAGE" and ((self.patience and bait_passive) or bait_state == "on"):
            cx, cy = _guard_command(pdx, pdy, b_eff, a, lay, self.R, self.v_max, self.depth, age)
            mode, held = "GUARD", True
        if mode == "GUARD":
            tag = "bait" if bait_state == "on" else "catch" if bait_state == "catch" else "holding" if held else "hedged" if bait_passive else ""
        clean = (cx, cy)
        if self.sigma_cmd > 0:
            cx += self.rng.normal(0.0, self.sigma_cmd)
            cy += self.rng.normal(0.0, self.sigma_cmd)
        self.last = dict(so, b=self.b, b_eff=b_eff, bait=bait_passive, bait_state=bait_state, bait_side=self.bait_side,
                         held_engage=held, mode=mode, tag=tag, sell=sell, dist=dist)
        return cx, cy, {"def_belief": self.b, "def_mode": mode, "def_cmd": [cx, cy], "err_burst": False,
                        "clean": clean, "l2": self.last}


VARIANTS = {
    "passive": dict(hedge=0.5, patience=True, bait=False, catch=0.0),
    "bait": dict(hedge=0.0, patience=False, bait=True, catch=0.5),
    "both": dict(hedge=0.5, patience=True, bait=True, catch=0.5),
}


def l2_policy(env, lag=None, **knobs):
    """DefenderEnv policy: an L2Defender of the episode's defender type. `lag` None = the attacker's true lag of me
    (the episode's lag bucket); pass 0 to assume no lag. Re-created on every reset (env.t == 0)."""
    state = {"d": None}

    def act(obs):
        if obs["t"] == 0 or state["d"] is None:
            tau, g, rho, depth, law = env.setup["defender_type"]
            state["d"] = L2Defender(tau, g, rho, env.cfg, env.defender.rng, p_err=env.setup["p_err"], depth=depth, law=law,
                                    lay=env.lay, lag=env.view.lag if lag is None else lag, **knobs)
        cx, cy, info = state["d"].act(env.t, env.hist, env.d[0], env.d[1], env.lay, env.def_obs)
        act.last_info = info
        return (cx, cy)
    act.last_info = None
    return act
