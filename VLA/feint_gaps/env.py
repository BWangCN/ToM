"""feint_sim arena with the human-study `gaps` obstacle layout: two wall segments across the middle of the arena
(x 24-43 % and 57-76 % of the width, as in tom-human-study/game.config.js) leaving a central opening and open
sides. The wall sits just below the defender's start zone, so the attacker must pick a route before it meets the
defender. Zero-shot test bed: nothing in the dataset or the policies knows about walls; they only see the gray
rectangles in the frame.

Robots are treated as discs of radius `robot_r`; a step that would put a disc inside a wall is resolved by sliding
along the wall (keep the free axis), or by staying put if both axes are blocked. The scripted defender gets the
same physics, so it slides along the wall instead of planning around it.
"""
from __future__ import annotations

from PIL import ImageDraw, Image
import numpy as np

from feint_sim.env import check_termination
from feint_sim.render import draw_frame
from feint_sim.vla_env import FeintEnv

WALL_Y = 0.55        # wall centre line (arena units, y up): mid-arena, just below the defender's start zone (0.60-0.75)
WALL_T = 0.02        # thickness (human study: 16 px of 900)
SEGMENTS = ((0.24, 0.43), (0.57, 0.76))   # human study `gaps` middle segments (the short edge stubs are dropped)
ROBOT_R = 0.03       # half footprint width of the Jackal (0.43 m / 8 m / 2)
WALL_RGB = (96, 96, 96)


def gaps_layout(lay=None, wall_y=WALL_Y, t=WALL_T, segments=SEGMENTS):
    """Rectangles (x0, y0, x1, y1) of the two wall segments; independent of the goal positions."""
    y0, y1 = wall_y - t / 2, wall_y + t / 2
    return [(x0, y0, x1, y1) for x0, x1 in segments]


def _blocked(x, y, rects, r):
    return any(x0 - r < x < x1 + r and y0 - r < y < y1 + r for x0, y0, x1, y1 in rects)


def resolve(prev, new, rects, r=ROBOT_R):
    """Slide a unicycle state (x, y, vx, vy, theta, v, w) along the wall; stop if fully blocked."""
    x1, y1 = prev[0], prev[1]
    x2, y2, vx, vy, th, v, w = new
    if not _blocked(x2, y2, rects, r):
        return new
    if not _blocked(x2, y1, rects, r):
        return (x2, y1, vx, 0.0, th, v, w)
    if not _blocked(x1, y2, rects, r):
        return (x1, y2, 0.0, vy, th, v, w)
    return (x1, y1, 0.0, 0.0, th, 0.0, w)


class GapsEnv(FeintEnv):
    def __init__(self, *a, layout="gaps", **kw):
        super().__init__(*a, **kw)
        assert layout == "gaps"
        self.layout_name = layout
        self.rects = []

    def reset(self, index, **kw):
        obs = super().reset(index, **kw)
        self.rects = gaps_layout(self.lay)
        self.meta["obstacles"] = {"layout": self.layout_name, "rects": self.rects}
        return self._obs()

    def step(self, action):
        if self.outcome is not None:
            raise RuntimeError("episode is over; call reset()")
        cx, cy = (float(v) for v in np.asarray(action, dtype=float).reshape(-1)[:2])
        dcx, dcy, _ = self.defender.act(self.t, self.hist, self.d[0], self.d[1], self.lay)
        a2, _ = self.abody.step(self.a, cx, cy)
        d2, _ = self.dbody.step(self.d, dcx, dcy)
        self.a = resolve(self.a, a2, self.rects)
        self.d = resolve(self.d, d2, self.rects)
        self.hist.append(self.a)
        self.t += 1
        self.outcome = check_termination(self.a, self.d, self.lay, self.cfg["sim"], self.t)
        self._push()
        return self._obs()

    def _frame(self):
        img = draw_frame(self.meta, self.trail, len(self.trail) - 1, self.rcfg, size=self.size)
        S = img.size[0]
        d = ImageDraw.Draw(img)
        for x0, y0, x1, y1 in self.rects:
            d.rectangle([x0 * (S - 1), (1 - y1) * (S - 1), x1 * (S - 1), (1 - y0) * (S - 1)], fill=WALL_RGB)
        return img

    def _obs(self):
        if not self.rects:                      # called from FeintEnv.reset before the layout exists
            return super()._obs()
        img = self._frame().resize((self.size, self.size), Image.LANCZOS)
        obs = super()._obs()
        obs["image"] = np.asarray(img, dtype=np.uint8)
        obs["info"]["obstacles"] = self.layout_name
        return obs
