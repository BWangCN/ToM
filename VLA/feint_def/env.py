"""feint_sim arena with the roles swapped: the policy drives the DEFENDER, the attacker is the dataset's scripted
expert (feint_sim.attacker.Attacker with its ToM, style latent, observation lag and command noise), reproduced from
the split's episode setup exactly as feint_sim.generate.run_episode draws it. `scripted_policy(env)` plays the
original GreedyDefender, so on any index it must reproduce the dataset outcome (see feint_def.evaluate --policy scripted).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from feint_sim.attacker import Attacker, sample_style
from feint_sim.defender import GreedyDefender
from feint_sim.env import LaggedView, check_termination, clip, sample_layout, sample_starts
from feint_sim.generate import _full_type, episode_setup, lag_value
from feint_sim.kinematics import Body, initial_state
from feint_sim.render import draw_frame
from feint_sim.tom import ToM
from feint_sim.vla_env import FeintEnv

from .labels import PROMPT


class DefenderEnv(FeintEnv):
    def reset(self, index, defender_type=None, true_goal=None):
        cfg = self.cfg
        su = episode_setup(cfg, self.splits, self.split, index, self.base_seed)
        self.setup = dict(su, defender_type=tuple(defender_type or su["defender_type"]),
                          true_goal=true_goal or su["true_goal"])
        ss = np.random.SeedSequence(su["seed"])
        r_setup, r_def, r_att, self.r_noise, _r_text, self.r_obs = [np.random.default_rng(s) for s in ss.spawn(6)]
        self.lay = sample_layout(r_setup, cfg["arena"], self.setup["true_goal"])
        a0, d0 = sample_starts(r_setup, cfg["arena"], self.lay)
        style = sample_style(r_setup, cfg, "default", control=su["control"])
        nz = cfg["noise"]
        self.sigma_a = (float(self.r_noise.choice(nz["dart_sigmas"], p=nz["dart_probs"])) if su["dart"]
                        else nz["sigma_a"])
        tau, g, rho, depth, law = _full_type(cfg, self.setup["defender_type"])
        self.defender = GreedyDefender(tau, g, rho, cfg, r_def, p_err=su["p_err"], depth=depth, law=law)
        self.abody = Body.from_cfg(cfg, "attacker")
        self.dbody = Body.from_cfg(cfg, "defender", limits=self.defender.limits)
        self.tom = ToM(self.lay, cfg)
        self.att = Attacker(self.lay, cfg, style, r_att, self.tom, a0, kind="default")
        self.obs_sigma = cfg["tom"]["obs_noise_sigma"]
        self.a = initial_state(a0[0], a0[1], cfg["attacker"]["theta0"])
        self.d = initial_state(d0[0], d0[1], cfg["defender"]["theta0"])
        self.hist, self.trail, self.t, self.outcome = [self.a], [], 0, None
        self.def_obs = [self._observe(self.d)]
        self.view = LaggedView(self.def_obs, lag_value(su["lag_bucket"], tau))
        self.style, self.last_intent = style, None
        self.meta = {"layout": self.lay.to_dict(), "true_goal": self.setup["true_goal"],
                     "embodiment": cfg["_embodiment_meta"]}
        self.instruction = PROMPT
        self._push()
        return self._obs()

    def _observe(self, s):
        if self.obs_sigma > 0:
            return (s[0] + self.r_obs.normal(0, self.obs_sigma), s[1] + self.r_obs.normal(0, self.obs_sigma), s[4])
        return (s[0], s[1], s[4])

    def step(self, action):
        """`action` = the defender's command (cx, cy); the scripted attacker moves in the same step."""
        if self.outcome is not None:
            raise RuntimeError("episode is over; call reset()")
        dcx, dcy = (float(v) for v in np.asarray(action, dtype=float).reshape(-1)[:2])
        self.view.set_time(self.t)
        (cx, cy), intent, _tom = self.att.act(self.t, self.hist, self.view)
        self.last_intent = intent
        if self.sigma_a > 0:
            cx = clip(cx + self.r_noise.normal(0, self.sigma_a), -1, 1)
            cy = clip(cy + self.r_noise.normal(0, self.sigma_a), -1, 1)
        self.a, _ = self.abody.step(self.a, cx, cy)
        self.d, _ = self.dbody.step(self.d, dcx, dcy)
        self.hist.append(self.a)
        self.def_obs.append(self._observe(self.d))
        self.t += 1
        self.outcome = check_termination(self.a, self.d, self.lay, self.cfg["sim"], self.t)
        self._push()
        return self._obs()

    def _obs(self):
        img = draw_frame(self.meta, self.trail, len(self.trail) - 1, self.rcfg, size=self.size)
        img = img.resize((self.size, self.size), Image.LANCZOS)
        o = self.setup["defender_type"]
        return {"image": np.asarray(img, dtype=np.uint8), "instruction": self.instruction,
                "state": [self.d[0], self.d[1], self.d[4], self.d[5], self.d[6]], "t": self.t,
                "done": self.outcome is not None,
                "info": {"outcome": self.outcome, "true_goal": self.setup["true_goal"],
                         "defender": {"tau": o[0], "g": o[1], "rho": o[2], "depth": o[3], "law": o[4]},
                         "lag_bucket": self.setup["lag_bucket"], "honest_control": bool(self.style["honest_control"]),
                         "attacker_mode": None if self.last_intent is None else self.last_intent["mode"],
                         "attacker_pos": [self.a[0], self.a[1]]}}


def scripted_policy(env):
    """The dataset's GreedyDefender (same RNG stream as generation, so it reproduces the dataset's episodes)."""
    def act(obs):
        cx, cy, _ = env.defender.act(env.t, env.hist, env.d[0], env.d[1], env.lay)
        return (cx, cy)
    return act
