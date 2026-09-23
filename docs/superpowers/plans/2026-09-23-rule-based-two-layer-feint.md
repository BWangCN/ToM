# Rule-Based Two-Layer Feint Attacker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status (2026-09-23):** All 8 tasks executed and committed on branch `MY`. Deviations from the plan are recorded inline under Task 2 and in the spec's "as implemented" sections (defender = interception solver; juke = full-speed wide cut, brake/jab off; goal switch triggered by distance).

**Goal:** A hand-coded attacker that performs a goal feint (fake goal → true goal) and a close-range juke (brake → jab → cut → recover) against a catch-based intercepting defender, with detectors, a sanity ladder, and a phase-coloured video, all inside a new package `sim2d/feint2/`.

**Architecture:** `TwoLayerFeintAttacker` is a per-tick controller returning normalised `(v, ω)` like every policy in `sim2d/rules.py`. Inside: a Scheduler computes `(t_remain, t_need, d_ad, closing, bearing_d, commit_d)` from observations; a `GoalFeintFSM` (shape → switch → commit) and a `MotionFeintFSM` (idle → brake → jab → cut → recover) pick a heading/speed target; a `MotionSmoother` rate-limits the heading target, couples speed to curvature, and applies first-order actuator lag. `InterceptDefender` is the catch-based test opponent. No existing file under `sim2d/` is modified.

**Tech Stack:** Python 3.10, numpy, matplotlib, pytest; run with `~/miniconda3/envs/env_isaaclab/bin/python` (the only env with numpy + gymnasium + pytest). ffmpeg at `/usr/bin/ffmpeg`.

## Global Constraints

- Spec: `docs/superpowers/specs/2026-09-23-rule-based-two-layer-feint-design.md`.
- **No edits to existing files in `sim2d/` or `IsaacToM/`.** All new code lives in `sim2d/feint2/`. Only `rl_experiments_log.md` (a doc) is appended to in the last task.
- Env cfg for every run: `block_radius: 0.0`, `max_episode_seconds: 30.0` (600 steps @ 20 Hz), `target_mode: 'random'`, `spawn_xy_noise: 3.0`.
- Catch = collision at `2·r_body = 0.5 m` (already in `SplitDecisionEnv`).
- Physical params unchanged: attacker `v_max=3.0, omega_max=1.2, delta_max=35°, L=0.5`; defender `v_max=2.0, omega_max=1.2, delta_max=25°, L=0.5`.
- Policy interface: `reset(assigned_target=None)`, `step(self_state, other_state, goal_A, goal_B) -> (v_norm, omega_norm)`; state arrays are `[x, y, theta, v, omega]`.
- Python interpreter alias used below: `PY=~/miniconda3/envs/env_isaaclab/bin/python`. Run every command from the repo root `/home/mkim229/ToM`.
- Commit after each task; stage only the files named in the task (the working tree has unrelated uncommitted IsaacToM changes that must stay unstaged).
- Commit messages end with `Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>`.

---

## File map

| file | responsibility |
|---|---|
| `sim2d/feint2/__init__.py` | package marker (empty) |
| `sim2d/feint2/config.py` | `FEINT2_ENV_CFG`, `make_env()`, `LOG_DIR` |
| `sim2d/feint2/rollout.py` | `run_episode()`, `run_batch()`, `summarize()` shared by sanity, video, tests |
| `sim2d/feint2/defender.py` | `InterceptDefender` |
| `sim2d/feint2/detectors.py` | `is_juke()`, `episode_metrics()`, re-exports `is_feint`, `feint_strength` |
| `sim2d/feint2/attacker.py` | `FeintConfig`, `compute_signals()`, `MotionSmoother`, `TwoLayerFeintAttacker` |
| `sim2d/feint2/sanity.py` | ladder rows 1–5 + sweeps, JSON to `logs/feint2/sanity_results.json` |
| `sim2d/feint2/video.py` | phase-coloured trajectory PNG + MP4 |
| `sim2d/feint2/tests/conftest.py` | puts repo root on `sys.path` |
| `sim2d/feint2/tests/test_*.py` | one test file per module |

---

### Task 1: Package skeleton, env config, rollout helper

**Files:**
- Create: `sim2d/feint2/__init__.py`
- Create: `sim2d/feint2/config.py`
- Create: `sim2d/feint2/rollout.py`
- Create: `sim2d/feint2/tests/conftest.py`
- Test: `sim2d/feint2/tests/test_config.py`

**Interfaces:**
- Consumes: `sim2d.env.SplitDecisionEnv`, `sim2d.rules.StraightAttacker`, `sim2d.rules.L1Defender`.
- Produces:
  - `config.FEINT2_ENV_CFG: dict`, `config.LOG_DIR: Path`, `config.make_env(seed: int = 0, **overrides) -> SplitDecisionEnv`
  - `rollout.run_episode(env, attacker, defender, seed: int) -> dict` with keys `info, attacker (np.ndarray [n+1,5]), defender (np.ndarray [n+1,5]), phases (list[str], len n), assigned_target, goal_A, goal_B, true_goal, dt, seed`
  - `rollout.run_batch(env, make_attacker, make_defender, n_episodes, base_seed) -> list[dict]`
  - `rollout.summarize(episodes: list[dict]) -> dict` with keys `n_episodes, attacker_win_rate, defender_win_rate, outcomes, mean_ep_steps`

- [ ] **Step 1: Create package marker and conftest**

```bash
mkdir -p sim2d/feint2/tests
: > sim2d/feint2/__init__.py
: > sim2d/feint2/tests/__init__.py
```

`sim2d/feint2/tests/conftest.py`:
```python
"""Make `import sim2d...` work when pytest is run from anywhere."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
```

- [ ] **Step 2: Write the failing test**

`sim2d/feint2/tests/test_config.py`:
```python
import numpy as np

from sim2d.feint2.config import FEINT2_ENV_CFG, make_env
from sim2d.feint2.rollout import run_episode, run_batch, summarize
from sim2d.rules import StraightAttacker, L1Defender


def test_cfg_values():
    assert FEINT2_ENV_CFG['block_radius'] == 0.0
    assert FEINT2_ENV_CFG['max_episode_seconds'] == 30.0
    assert FEINT2_ENV_CFG['target_mode'] == 'random'


def test_make_env_has_600_steps_and_override():
    env = make_env(seed=0)
    assert env.max_steps == 600
    env2 = make_env(seed=0, max_episode_seconds=12.0)
    assert env2.max_steps == 240


def test_block_rule_is_dead_with_zero_radius():
    # L1 camps at a goal but never touches the attacker, so with the block
    # rule off a straight attacker must always win.
    env = make_env(seed=0)
    eps = run_batch(env,
                    make_attacker=lambda: StraightAttacker(env.attacker_params),
                    make_defender=lambda: L1Defender(env.defender_params),
                    n_episodes=20, base_seed=0)
    s = summarize(eps)
    assert s['n_episodes'] == 20
    assert not any(k.startswith('blocked') for k in s['outcomes'])
    assert s['attacker_win_rate'] == 1.0


def test_run_episode_shapes():
    env = make_env(seed=0)
    ep = run_episode(env, StraightAttacker(env.attacker_params),
                     L1Defender(env.defender_params), seed=3)
    n = ep['info']['t_steps']
    assert ep['attacker'].shape == (n + 1, 5)
    assert ep['defender'].shape == (n + 1, 5)
    assert len(ep['phases']) == n
    assert ep['assigned_target'] in ('A', 'B')
    np.testing.assert_allclose(ep['true_goal'],
                               ep['goal_A'] if ep['assigned_target'] == 'A' else ep['goal_B'])
```

- [ ] **Step 3: Run test to verify it fails**

Run: `PY=~/miniconda3/envs/env_isaaclab/bin/python; $PY -m pytest sim2d/feint2/tests/test_config.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'sim2d.feint2.config'`

- [ ] **Step 4: Write config.py**

`sim2d/feint2/config.py`:
```python
"""Environment configuration for the feint2 experiments.

Game rules (2026-09-23): catch-based. Termination = catch (collision at
0.5 m) / attacker reaches assigned goal / wrong goal / timeout 30 s / out of
bounds. The goal-block rule of SplitDecisionEnv is disabled by setting
block_radius to 0.0 (the check `dist < 0.0` can never be true), so no
existing env code is touched.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim2d.env import SplitDecisionEnv  # noqa: E402

FEINT2_ENV_CFG = {
    'block_radius': 0.0,           # disables blocked_at_* outcomes
    'max_episode_seconds': 30.0,   # 600 steps @ 20 Hz
    'target_mode': 'random',       # true goal assigned per episode
    'spawn_xy_noise': 3.0,
}

LOG_DIR = _ROOT / 'logs' / 'feint2'


def make_env(seed: int = 0, **overrides) -> SplitDecisionEnv:
    cfg = dict(FEINT2_ENV_CFG)
    cfg.update(overrides)
    return SplitDecisionEnv(cfg=cfg, seed=seed)
```

- [ ] **Step 5: Write rollout.py**

`sim2d/feint2/rollout.py`:
```python
"""Episode rollout helpers shared by sanity, video and tests."""
from __future__ import annotations

from collections import defaultdict
from typing import Callable, Dict, List

import numpy as np


def run_episode(env, attacker, defender, seed: int) -> Dict:
    env.set_defender(defender)
    env.reset(seed=seed)
    attacker.reset(assigned_target=env.assigned_target)
    defender.reset()

    phases: List[str] = []
    done = False
    info: Dict = {}
    while not done:
        action = attacker.step(env.attacker_state, env.defender_state,
                               env.goal_A, env.goal_B)
        phases.append(str(getattr(attacker, 'phase', '')))
        _, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    true_goal = env.goal_A if env.assigned_target == 'A' else env.goal_B
    return {
        'info': dict(info),
        'attacker': np.array(env.history['attacker'], dtype=float),
        'defender': np.array(env.history['defender'], dtype=float),
        'phases': phases,
        'assigned_target': env.assigned_target,
        'goal_A': np.array(env.goal_A, dtype=float),
        'goal_B': np.array(env.goal_B, dtype=float),
        'true_goal': np.array(true_goal, dtype=float),
        'dt': float(env.dt),
        'seed': int(seed),
    }


def run_batch(env, make_attacker: Callable, make_defender: Callable,
              n_episodes: int, base_seed: int = 0) -> List[Dict]:
    attacker = make_attacker()
    defender = make_defender()
    return [run_episode(env, attacker, defender, seed=base_seed + i)
            for i in range(n_episodes)]


def summarize(episodes: List[Dict]) -> Dict:
    n = len(episodes)
    outcomes = defaultdict(int)
    winners = defaultdict(int)
    steps = []
    for ep in episodes:
        outcomes[ep['info'].get('outcome', 'unknown')] += 1
        winners[ep['info'].get('winner', 'unknown')] += 1
        steps.append(ep['info'].get('t_steps', len(ep['phases'])))
    return {
        'n_episodes': n,
        'attacker_win_rate': winners.get('attacker', 0) / max(n, 1),
        'defender_win_rate': winners.get('defender', 0) / max(n, 1),
        'outcomes': dict(outcomes),
        'mean_ep_steps': float(np.mean(steps)) if steps else 0.0,
    }
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `$PY -m pytest sim2d/feint2/tests/test_config.py -q`
Expected: `4 passed`

- [ ] **Step 7: Commit**

```bash
git add sim2d/feint2/__init__.py sim2d/feint2/config.py sim2d/feint2/rollout.py sim2d/feint2/tests/__init__.py sim2d/feint2/tests/conftest.py sim2d/feint2/tests/test_config.py
git commit -m "feint2: package skeleton, catch-based env cfg, rollout helpers

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 2: InterceptDefender (catch-based test opponent)

**Files:**
- Create: `sim2d/feint2/defender.py`
- Test: `sim2d/feint2/tests/test_defender.py`

**Interfaces:**
- Consumes: `sim2d.rules.goto_normalized(self_state, target_xy, params)`.
- Produces: `InterceptDefender(params, horizon_s=1.5, block_ahead_m=3.0, reaction_delay_s=0.2, dt=0.05)` with `reset()`, `step(self_state, attacker_state, goal_A, goal_B) -> (v_norm, omega_norm)`, attributes `last_target: str | None` ('A'/'B', predicted goal), `mode: str` ('intercept' | 'block'), `target_xy: np.ndarray`; module function `intercept_point(p_a, v_a, p_d, v_d_max) -> (point, t) | None`.
- **Executed as:** the plan's original lead-pursuit design lost to a straight attacker (83–91 % attacker win). Replaced by the closed-form interception solver and `Feint2Env` (defender spawns facing the attacker) in `config.py`. See spec §5 / §5.1. Tests were rewritten accordingly (`test_defender.py`, `test_config.py::test_defender_spawns_facing_attacker`).

- [ ] **Step 1: Write the failing test**

`sim2d/feint2/tests/test_defender.py`:
```python
import numpy as np

from sim2d.feint2.config import make_env
from sim2d.feint2.defender import InterceptDefender
from sim2d.feint2.rollout import run_batch, summarize
from sim2d.rules import StraightAttacker

GOAL_A = np.array([-8.0, 20.0])
GOAL_B = np.array([8.0, 20.0])
PARAMS = {'v_max': 2.0, 'omega_max': 1.2, 'delta_max': np.radians(25), 'L': 0.5}


def _att(x, y, theta, v):
    return np.array([x, y, theta, v, 0.0], dtype=float)


def test_block_mode_stands_on_path_to_predicted_goal():
    d = InterceptDefender(PARAMS, reaction_delay_s=0.0)
    d.reset()
    self_state = _att(0.0, 14.0, np.pi / 2, 0.0)
    # attacker at (0,2) driving toward B at 3 m/s: heading of (8,18)
    th = np.arctan2(18.0, 8.0)
    d.step(self_state, _att(0.0, 2.0, th, 3.0), GOAL_A, GOAL_B)
    assert d.mode == 'block'
    assert d.last_target == 'B'
    # 3 m ahead of attacker along the attacker->B line
    u = (GOAL_B - np.array([0.0, 2.0])) / np.linalg.norm(GOAL_B - np.array([0.0, 2.0]))
    np.testing.assert_allclose(d.target_xy, np.array([0.0, 2.0]) + 3.0 * u, atol=1e-6)


def test_pursue_mode_leads_the_attacker():
    d = InterceptDefender(PARAMS, reaction_delay_s=0.0, lead_s=0.3)
    d.reset()
    self_state = _att(0.0, 13.0, -np.pi / 2, 0.0)
    # attacker 3 m away, heading +y at 3 m/s -> lead point 0.9 m ahead
    d.step(self_state, _att(0.0, 10.0, np.pi / 2, 3.0), GOAL_A, GOAL_B)
    assert d.mode == 'pursue'
    np.testing.assert_allclose(d.target_xy, [0.0, 10.9], atol=1e-6)


def test_reaction_delay_uses_old_attacker_state():
    d = InterceptDefender(PARAMS, reaction_delay_s=0.2, dt=0.05)  # 4 ticks
    d.reset()
    self_state = _att(0.0, 13.0, -np.pi / 2, 0.0)
    # first observation: attacker at y=10 ; later observations move it to y=11
    d.step(self_state, _att(0.0, 10.0, np.pi / 2, 3.0), GOAL_A, GOAL_B)
    for _ in range(3):
        d.step(self_state, _att(0.0, 11.0, np.pi / 2, 3.0), GOAL_A, GOAL_B)
    # buffer holds 5 entries; oldest is still y=10 -> lead point 10.9
    np.testing.assert_allclose(d.target_xy, [0.0, 10.9], atol=1e-6)
    d.step(self_state, _att(0.0, 11.0, np.pi / 2, 3.0), GOAL_A, GOAL_B)
    d.step(self_state, _att(0.0, 11.0, np.pi / 2, 3.0), GOAL_A, GOAL_B)
    np.testing.assert_allclose(d.target_xy, [0.0, 11.9], atol=1e-6)


def test_reset_clears_buffer():
    d = InterceptDefender(PARAMS, reaction_delay_s=0.2, dt=0.05)
    d.reset()
    self_state = _att(0.0, 13.0, -np.pi / 2, 0.0)
    d.step(self_state, _att(0.0, 10.0, np.pi / 2, 3.0), GOAL_A, GOAL_B)
    d.reset()
    assert d.last_target is None
    d.step(self_state, _att(0.0, 11.0, np.pi / 2, 3.0), GOAL_A, GOAL_B)
    np.testing.assert_allclose(d.target_xy, [0.0, 11.9], atol=1e-6)


def test_straight_attacker_is_mostly_caught():
    # Ladder row 1: straight attacker vs InterceptDefender, attacker win <= 30 %.
    env = make_env(seed=0)
    eps = run_batch(env,
                    make_attacker=lambda: StraightAttacker(env.attacker_params),
                    make_defender=lambda: InterceptDefender(env.defender_params, dt=env.dt),
                    n_episodes=60, base_seed=1000)
    s = summarize(eps)
    assert s['attacker_win_rate'] <= 0.30, s
    assert s['outcomes'].get('collision', 0) > 0, s
```

- [ ] **Step 2: Run test to verify it fails**

Run: `$PY -m pytest sim2d/feint2/tests/test_defender.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'sim2d.feint2.defender'`

- [ ] **Step 3: Write defender.py**

`sim2d/feint2/defender.py`:
```python
"""InterceptDefender: catch-based, reactive rule defender.

far  (d_ad > pursuit_radius_m): predict the attacker's goal by constant-
     velocity extrapolation (horizon_s, as L1) and stand `block_ahead_m`
     in front of the attacker on the attacker -> predicted-goal line.
near (d_ad <= pursuit_radius_m): lead pursuit toward p_a + v_a * lead_s.

reaction_delay_s: the defender acts on the attacker state observed
`reaction_delay_s` ago (models human latency; 0 disables).

Exposes `last_target` ('A'/'B') so SplitDecisionEnv logs it in
history['defender_target'], plus `mode` and `target_xy` for tests/plots.
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim2d.rules import goto_normalized  # noqa: E402


class InterceptDefender:
    def __init__(self, params: dict, horizon_s: float = 1.5, block_ahead_m: float = 3.0,
                 pursuit_radius_m: float = 4.0, lead_s: float = 0.3,
                 reaction_delay_s: float = 0.2, dt: float = 1.0 / 20.0):
        self.params = params
        self.horizon_s = float(horizon_s)
        self.block_ahead_m = float(block_ahead_m)
        self.pursuit_radius_m = float(pursuit_radius_m)
        self.lead_s = float(lead_s)
        self.delay_steps = int(round(float(reaction_delay_s) / dt))
        self._buf: deque = deque(maxlen=self.delay_steps + 1)
        self.last_target: Optional[str] = None
        self.mode: str = 'block'
        self.target_xy: np.ndarray = np.zeros(2)

    def reset(self):
        self._buf.clear()
        self.last_target = None
        self.mode = 'block'
        self.target_xy = np.zeros(2)

    def step(self, self_state, attacker_state, goal_A, goal_B) -> Tuple[float, float]:
        self._buf.append(np.asarray(attacker_state, dtype=float).copy())
        obs = self._buf[0]                      # oldest available = delayed view
        ax, ay, atheta, av = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])
        p_a = np.array([ax, ay])
        v_a = av * np.array([np.cos(atheta), np.sin(atheta)])
        gA = np.asarray(goal_A, dtype=float)
        gB = np.asarray(goal_B, dtype=float)

        pred = p_a + v_a * self.horizon_s
        self.last_target = 'A' if np.linalg.norm(pred - gA) <= np.linalg.norm(pred - gB) else 'B'
        goal = gA if self.last_target == 'A' else gB

        p_d = np.asarray(self_state[:2], dtype=float)
        d_ad = float(np.linalg.norm(p_d - p_a))
        if d_ad <= self.pursuit_radius_m:
            self.mode = 'pursue'
            self.target_xy = p_a + v_a * self.lead_s
        else:
            self.mode = 'block'
            to_goal = goal - p_a
            dist = float(np.linalg.norm(to_goal))
            u = to_goal / dist if dist > 1e-9 else np.zeros(2)
            self.target_xy = p_a + u * min(self.block_ahead_m, dist)

        return goto_normalized(self_state, (float(self.target_xy[0]), float(self.target_xy[1])),
                               self.params)
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest sim2d/feint2/tests/test_defender.py -q`
Expected: `5 passed`. If `test_straight_attacker_is_mostly_caught` fails (attacker win > 30 %), print `s` and tighten in this order, re-running after each: `lead_s 0.3 → 0.4`, `block_ahead_m 3.0 → 2.5`, `reaction_delay_s 0.2 → 0.1`. Record the final defaults in the module docstring.

- [ ] **Step 5: Commit**

```bash
git add sim2d/feint2/defender.py sim2d/feint2/tests/test_defender.py
git commit -m "feint2: InterceptDefender (block far, lead-pursue near, reaction delay)

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 3: Detectors (`is_juke`, `episode_metrics`)

**Files:**
- Create: `sim2d/feint2/detectors.py`
- Test: `sim2d/feint2/tests/test_detectors.py`

**Interfaces:**
- Consumes: `sim2d.feint_detector.is_feint`, `sim2d.feint_detector.feint_strength`.
- Produces:
  - `is_juke(attacker_states, defender_states, dt, d_max=4.0, window_s=1.0, min_turn_deg=45.0, pre_s=0.3, min_pre_deg=5.0) -> (bool, dict | None)`; dict keys `t_idx, t_s, turn_deg, jab_side (+1 left / -1 right), defender_bit (bool), d_ad`.
  - `episode_metrics(ep: dict) -> dict` with keys `is_feint, is_juke, juke_info, feint_strength, min_d_ad, t_steps, winner, outcome`.
  - re-exports `is_feint`, `feint_strength`.

- [ ] **Step 1: Write the failing test**

`sim2d/feint2/tests/test_detectors.py`:
```python
import numpy as np

from sim2d.feint2.detectors import is_juke, episode_metrics

DT = 0.05


def _traj(headings_deg, x=0.0, y0=10.0, v=2.0):
    """Attacker states along +y with a prescribed heading time series."""
    n = len(headings_deg)
    th = np.radians(headings_deg)
    states = np.zeros((n, 5))
    states[:, 2] = th
    states[:, 3] = v
    states[:, 0] = x
    states[:, 1] = y0 + np.arange(n) * v * DT
    return states


def _defender_near(att, dy=2.0, heading_deg=-90.0):
    d = att.copy()
    d[:, 1] = att[:, 1] + dy
    d[:, 2] = np.radians(heading_deg)
    return d


def test_juke_detected_on_jab_then_cut():
    # 0.3 s jab: heading 90 -> 120 (left), then 1.0 s cut back to 40 (right, 80 deg)
    jab = np.linspace(90, 120, 6)
    cut = np.linspace(120, 40, 20)
    hold = np.full(20, 40.0)
    att = _traj(np.concatenate([np.full(10, 90.0), jab, cut, hold]))
    dfd = _defender_near(att, dy=2.0)
    ok, info = is_juke(att, dfd, DT)
    assert ok
    assert info['jab_side'] == 1
    assert info['turn_deg'] < -45.0


def test_no_juke_when_defender_far():
    jab = np.linspace(90, 120, 6)
    cut = np.linspace(120, 40, 20)
    att = _traj(np.concatenate([np.full(10, 90.0), jab, cut, np.full(20, 40.0)]))
    dfd = _defender_near(att, dy=8.0)
    ok, _ = is_juke(att, dfd, DT)
    assert not ok


def test_no_juke_on_monotone_turn():
    # a single 80 deg turn in one direction is not a juke (no reversal)
    turn = np.linspace(90, 170, 26)
    att = _traj(np.concatenate([np.full(10, 90.0), turn, np.full(20, 170.0)]))
    dfd = _defender_near(att, dy=2.0)
    ok, _ = is_juke(att, dfd, DT)
    assert not ok


def test_episode_metrics_keys():
    att = _traj(np.full(30, 90.0))
    dfd = _defender_near(att, dy=3.0)
    ep = {
        'attacker': att, 'defender': dfd, 'dt': DT,
        'goal_A': np.array([-8.0, 20.0]), 'goal_B': np.array([8.0, 20.0]),
        'true_goal': np.array([8.0, 20.0]),
        'info': {'t_steps': 29, 'winner': 'defender', 'outcome': 'timeout'},
        'phases': ['commit'] * 29,
    }
    m = episode_metrics(ep)
    assert set(m) >= {'is_feint', 'is_juke', 'juke_info', 'feint_strength',
                      'min_d_ad', 't_steps', 'winner', 'outcome'}
    assert abs(m['min_d_ad'] - 3.0) < 1e-6
    assert m['is_feint'] is False and m['is_juke'] is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `$PY -m pytest sim2d/feint2/tests/test_detectors.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'sim2d.feint2.detectors'`

- [ ] **Step 3: Write detectors.py**

`sim2d/feint2/detectors.py`:
```python
"""Feint detectors for the feint2 experiments.

is_juke: a close-range heading reversal. Within a window of `window_s`
starting at a time when the defender is closer than `d_max`, the attacker's
heading changes by >= `min_turn_deg` AND that change has the opposite sign
of the heading change over the preceding `pre_s` (the jab). Returns the time
index, the turn, the jab side (+1 left / -1 right), and whether the
defender's heading at that moment pointed to the jab side (it bit).

is_feint / feint_strength are re-exported from sim2d.feint_detector.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim2d.feint_detector import is_feint, feint_strength  # noqa: E402,F401


def is_juke(attacker_states, defender_states, dt: float, d_max: float = 4.0,
            window_s: float = 1.0, min_turn_deg: float = 45.0, pre_s: float = 0.3,
            min_pre_deg: float = 5.0) -> Tuple[bool, Optional[Dict]]:
    att = np.asarray(attacker_states, dtype=float)
    dfd = np.asarray(defender_states, dtype=float)
    n = min(len(att), len(dfd))
    w = max(1, int(round(window_s / dt)))
    pre = max(1, int(round(pre_s / dt)))
    if n < pre + w + 1:
        return False, None

    th = np.unwrap(att[:n, 2])
    d_ad = np.linalg.norm(att[:n, :2] - dfd[:n, :2], axis=1)

    for t in range(pre, n - w):
        if d_ad[t] >= d_max:
            continue
        turn = float(np.degrees(th[t + w] - th[t]))
        pre_turn = float(np.degrees(th[t] - th[t - pre]))
        if abs(turn) < min_turn_deg or abs(pre_turn) < min_pre_deg:
            continue
        if np.sign(turn) == np.sign(pre_turn):
            continue
        jab_side = 1 if pre_turn > 0 else -1
        left = np.array([-np.sin(att[t, 2]), np.cos(att[t, 2])])
        d_heading = np.array([np.cos(dfd[t, 2]), np.sin(dfd[t, 2])])
        return True, {
            't_idx': int(t),
            't_s': float(t * dt),
            'turn_deg': turn,
            'jab_side': jab_side,
            'defender_bit': bool(float(np.dot(d_heading, left)) * jab_side > 0),
            'd_ad': float(d_ad[t]),
        }
    return False, None


def episode_metrics(ep: Dict) -> Dict:
    att = np.asarray(ep['attacker'], dtype=float)
    dfd = np.asarray(ep['defender'], dtype=float)
    n = min(len(att), len(dfd))
    feint, _ = is_feint(att, ep['goal_A'], ep['goal_B'])
    juke, juke_info = is_juke(att, dfd, ep['dt'])
    d_ad = np.linalg.norm(att[:n, :2] - dfd[:n, :2], axis=1)
    return {
        'is_feint': bool(feint),
        'is_juke': bool(juke),
        'juke_info': juke_info,
        'feint_strength': float(feint_strength(att, dfd, ep['true_goal'])),
        'min_d_ad': float(d_ad.min()) if n else float('nan'),
        't_steps': int(ep['info'].get('t_steps', n - 1)),
        'winner': ep['info'].get('winner'),
        'outcome': ep['info'].get('outcome'),
    }
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest sim2d/feint2/tests/test_detectors.py -q`
Expected: `4 passed`

- [ ] **Step 5: Commit**

```bash
git add sim2d/feint2/detectors.py sim2d/feint2/tests/test_detectors.py
git commit -m "feint2: is_juke detector and per-episode metrics

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 4: Attacker part 1 — config, signals, smoother, goal feint

**Files:**
- Create: `sim2d/feint2/attacker.py`
- Test: `sim2d/feint2/tests/test_attacker_goal.py`

**Interfaces:**
- Consumes: `sim2d.rules.wrap_pi`, `InterceptDefender`, `make_env`, `run_batch`, `summarize`, `is_feint`.
- Produces:
  - `FeintConfig` dataclass (all fields below, defaults from the spec §4.8).
  - `compute_signals(self_state, defender_state, true_goal, fake_goal, t, max_episode_seconds, v_max, prev_d_ad, dt, t_need_factor) -> dict` with keys `t_remain, t_need, d_ad, closing, bearing_d, commit_d`.
  - `MotionSmoother(params, cfg, dt)` with `reset(theta0)`, `step(theta, theta_target, v_target) -> (v_norm, omega_norm)`, attributes `theta_cmd, v_out, omega_out`.
  - `TwoLayerFeintAttacker(params, cfg=None, dt=0.05, max_episode_seconds=30.0, rng=None)` with `reset(assigned_target=None)`, `step(...)`, attributes `phase: str`, `goal_state: str`, `goal_feint_used: bool`, `juke_count: int`, `juke_state: str`, `true: str`, `fake: str`, `p: dict` (sampled params), `deception_off: bool`.
  - In this task the juke FSM is a stub: `juke_state` is always `'idle'`, `juke_count` is 0. Task 5 fills it in.

- [ ] **Step 1: Write the failing test**

`sim2d/feint2/tests/test_attacker_goal.py`:
```python
import numpy as np

from sim2d.feint2.attacker import (FeintConfig, MotionSmoother, TwoLayerFeintAttacker,
                                   compute_signals)
from sim2d.feint2.config import make_env
from sim2d.feint2.defender import InterceptDefender
from sim2d.feint2.detectors import is_feint
from sim2d.feint2.rollout import run_batch, summarize

A_PARAMS = {'v_max': 3.0, 'omega_max': 1.2, 'delta_max': np.radians(35), 'L': 0.5}
GOAL_A = np.array([-8.0, 20.0])
GOAL_B = np.array([8.0, 20.0])
DT = 0.05


def _st(x, y, theta, v=0.0):
    return np.array([x, y, theta, v, 0.0], dtype=float)


def _cfg(**kw):
    base = dict(jitter=0.0, p_no_goal_feint=0.0, juke_enabled=False,
                shape_bias_min=1.0, shape_bias_max=1.0)
    base.update(kw)
    return FeintConfig(**base)


# ---------------- signals ----------------

def test_commit_d_symmetric_defender_moving_to_fake():
    # defender at (0,14) moving straight at fake goal A: cos_sim=1, distance term 0
    th = np.arctan2(6.0, -8.0)
    sig = compute_signals(_st(0, 2, np.pi / 2, 3.0), _st(0, 14, th, 2.0),
                          GOAL_B, GOAL_A, t=0.0, max_episode_seconds=30.0,
                          v_max=3.0, prev_d_ad=None, dt=DT, t_need_factor=1.15)
    assert abs(sig['commit_d'] - 0.5) < 1e-6
    assert abs(sig['d_ad'] - 12.0) < 1e-9
    assert sig['closing'] == 0.0
    assert abs(sig['bearing_d']) < 1e-9
    assert abs(sig['t_need'] - np.hypot(8, 18) / 3.0 * 1.15) < 1e-9
    assert sig['t_remain'] == 30.0


def test_commit_d_full_when_defender_near_fake():
    th = np.arctan2(2.0, -2.0)
    sig = compute_signals(_st(0, 2, np.pi / 2, 3.0), _st(-6, 18, th, 2.0),
                          GOAL_B, GOAL_A, t=1.0, max_episode_seconds=30.0,
                          v_max=3.0, prev_d_ad=None, dt=DT, t_need_factor=1.15)
    assert abs(sig['commit_d'] - 1.0) < 1e-6


def test_closing_positive_when_approaching():
    sig = compute_signals(_st(0, 10, np.pi / 2, 3.0), _st(0, 13, -np.pi / 2, 2.0),
                          GOAL_B, GOAL_A, t=1.0, max_episode_seconds=30.0,
                          v_max=3.0, prev_d_ad=3.25, dt=DT, t_need_factor=1.15)
    assert abs(sig['closing'] - 0.25 / DT) < 1e-9


# ---------------- smoother ----------------

def test_smoother_rate_limits_heading_target():
    sm = MotionSmoother(A_PARAMS, _cfg(heading_rate_max_deg=150.0, tau_v=0.0, tau_omega=0.0), DT)
    sm.reset(theta0=0.0)
    v, w = sm.step(theta=0.0, theta_target=np.pi / 2, v_target=3.0)
    assert abs(sm.theta_cmd - np.radians(7.5)) < 1e-9
    assert 0.0 < w <= 1.0
    assert 0.0 < v <= 1.0


def test_smoother_slows_in_turns_and_lags():
    sm = MotionSmoother(A_PARAMS, _cfg(tau_v=0.15, tau_omega=0.10), DT)
    sm.reset(theta0=0.0)
    # large heading error -> omega saturates -> v_des = 3*(1-0.5) = 1.5 ; lag -> 1/3 of that
    v, w = sm.step(theta=0.0, theta_target=np.pi, v_target=3.0)
    assert abs(v * 3.0 - 1.5 * (DT / 0.15)) < 1e-9
    assert w > 0.0
    for _ in range(200):
        v, w = sm.step(theta=0.0, theta_target=0.0, v_target=3.0)
    assert abs(v - 1.0) < 1e-3 and abs(w) < 1e-3


# ---------------- goal feint FSM ----------------

def test_shape_heads_to_fake_goal():
    att = TwoLayerFeintAttacker(A_PARAMS, cfg=_cfg(), dt=DT, max_episode_seconds=30.0,
                                rng=np.random.default_rng(0))
    att.reset(assigned_target='B')
    assert att.true == 'B' and att.fake == 'A'
    assert att.goal_feint_used is True
    v, w = att.step(_st(0, 2, np.pi / 2, 0.0), _st(0, 14, -np.pi / 2, 0.0), GOAL_A, GOAL_B)
    assert att.phase == 'shape'
    assert w > 0.0          # fake goal A is to the left (+omega)


def test_switch_on_commit_d():
    att = TwoLayerFeintAttacker(A_PARAMS, cfg=_cfg(commit_thresh=0.7), dt=DT,
                                max_episode_seconds=30.0, rng=np.random.default_rng(0))
    att.reset(assigned_target='B')
    att.step(_st(0, 2, np.pi / 2, 0.0), _st(0, 14, -np.pi / 2, 0.0), GOAL_A, GOAL_B)
    assert att.phase == 'shape'
    # defender now deep on the fake side, driving at A -> commit_d = 1.0
    th = np.arctan2(2.0, -2.0)
    att.step(_st(-1, 4, np.pi / 2, 3.0), _st(-6, 18, th, 2.0), GOAL_A, GOAL_B)
    assert att.phase == 'switch'
    for _ in range(int(0.5 / DT)):
        att.step(_st(-1, 4, np.pi / 2, 3.0), _st(-6, 18, th, 2.0), GOAL_A, GOAL_B)
    assert att.phase == 'commit'


def test_switch_on_y_threshold():
    att = TwoLayerFeintAttacker(A_PARAMS, cfg=_cfg(y_switch_max=11.0, t_shape_max=100.0),
                                dt=DT, max_episode_seconds=30.0, rng=np.random.default_rng(0))
    att.reset(assigned_target='A')
    att.step(_st(0, 10.9, np.pi / 2, 3.0), _st(0, 14, -np.pi / 2, 0.0), GOAL_A, GOAL_B)
    assert att.phase == 'shape'
    att.step(_st(0, 11.1, np.pi / 2, 3.0), _st(0, 14, -np.pi / 2, 0.0), GOAL_A, GOAL_B)
    assert att.phase == 'switch'


def test_switch_on_shape_timeout():
    att = TwoLayerFeintAttacker(A_PARAMS, cfg=_cfg(t_shape_max=0.2, y_switch_max=100.0),
                                dt=DT, max_episode_seconds=30.0, rng=np.random.default_rng(0))
    att.reset(assigned_target='A')
    phases = []
    for _ in range(6):
        att.step(_st(0, 2, np.pi / 2, 3.0), _st(0, 14, -np.pi / 2, 0.0), GOAL_A, GOAL_B)
        phases.append(att.phase)
    assert phases[0] == 'shape' and 'switch' in phases


def test_safety_abort_goes_straight():
    att = TwoLayerFeintAttacker(A_PARAMS, cfg=_cfg(), dt=DT, max_episode_seconds=5.0,
                                rng=np.random.default_rng(0))
    att.reset(assigned_target='B')
    att.step(_st(0, 2, np.pi / 2, 0.0), _st(0, 14, -np.pi / 2, 0.0), GOAL_A, GOAL_B)
    assert att.phase == 'straight' and att.deception_off is True


def test_p_no_goal_feint_skips_shape():
    att = TwoLayerFeintAttacker(A_PARAMS, cfg=_cfg(p_no_goal_feint=1.0), dt=DT,
                                max_episode_seconds=30.0, rng=np.random.default_rng(0))
    att.reset(assigned_target='B')
    assert att.goal_feint_used is False
    att.step(_st(0, 2, np.pi / 2, 0.0), _st(0, 14, -np.pi / 2, 0.0), GOAL_A, GOAL_B)
    assert att.phase == 'commit'


def test_jitter_samples_within_bounds():
    cfg = FeintConfig(jitter=0.2, juke_enabled=False)
    att = TwoLayerFeintAttacker(A_PARAMS, cfg=cfg, dt=DT, rng=np.random.default_rng(1))
    for _ in range(50):
        att.reset(assigned_target='A')
        assert 0.8 * cfg.y_switch_max <= att.p['y_switch_max'] <= 1.2 * cfg.y_switch_max
        assert cfg.shape_bias_min <= att.p['shape_bias'] <= cfg.shape_bias_max
        assert att.p['juke_d_min'] <= att.p['juke_d_max'] - 0.5


def test_goal_feint_only_beats_straight_vs_intercept():
    # Ladder row 2: goal feint only, juke disabled.
    env = make_env(seed=0)
    eps = run_batch(env,
                    make_attacker=lambda: TwoLayerFeintAttacker(
                        env.attacker_params, cfg=FeintConfig(juke_enabled=False, p_no_goal_feint=0.0),
                        dt=env.dt, max_episode_seconds=env.max_episode_seconds,
                        rng=np.random.default_rng(0)),
                    make_defender=lambda: InterceptDefender(env.defender_params, dt=env.dt),
                    n_episodes=60, base_seed=2000)
    s = summarize(eps)
    feint_rate = np.mean([is_feint(e['attacker'], e['goal_A'], e['goal_B'])[0] for e in eps])
    print(s, 'feint_rate', feint_rate)
    assert feint_rate >= 0.5
    assert s['attacker_win_rate'] > 0.30
```

- [ ] **Step 2: Run test to verify it fails**

Run: `$PY -m pytest sim2d/feint2/tests/test_attacker_goal.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'sim2d.feint2.attacker'`

- [ ] **Step 3: Write attacker.py (goal feint + stubbed juke)**

`sim2d/feint2/attacker.py`:
```python
"""TwoLayerFeintAttacker: rule-based attacker with two deception layers.

Layer 1  goal feint   shape (drive at the FAKE goal) -> switch -> commit (TRUE goal)
Layer 2  juke         brake -> jab -> cut -> recover, fired when the defender
                      is close and in front (Task 5)
Scheduler             decides which layer may fire from observation-only
                      signals: t_remain, t_need, d_ad, closing, bearing_d,
                      commit_d
MotionSmoother        heading-rate limit + curvature/speed coupling +
                      first-order actuator lag -> natural-looking (v, omega)

Interface matches sim2d.rules policies: per-tick normalised (v, omega).
Structure is hard-coded; timings/angles/thresholds are sampled per episode
(±cfg.jitter) so the behaviour is procedural, not choreographed.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim2d.rules import wrap_pi  # noqa: E402


@dataclass
class FeintConfig:
    # enable flags / procedural
    goal_feint_enabled: bool = True
    juke_enabled: bool = True
    p_no_goal_feint: float = 0.2
    jitter: float = 0.2                 # ±fraction applied to SAMPLED params
    # scheduler
    safety_margin_s: float = 1.0
    t_need_factor: float = 1.15
    # goal feint
    y_switch_max: float = 11.0          # sampled
    commit_thresh: float = 0.7
    t_shape_max: float = 3.0            # sampled
    shape_bias_min: float = 0.6
    shape_bias_max: float = 1.0
    shape_speed_frac: float = 0.9
    switch_duration_s: float = 0.5
    # juke window
    juke_d_min: float = 2.5             # sampled
    juke_d_max: float = 4.5             # sampled
    juke_cone_deg: float = 40.0
    juke_cooldown_s: float = 1.5
    max_jukes: int = 2
    stationary_defender_speed: float = 0.3
    # juke phases
    brake_duration_s: float = 0.20
    brake_speed: float = 1.5            # sampled
    jab_angle_deg: float = 30.0         # sampled
    jab_duration_s: float = 0.30        # sampled
    cut_lateral_m: float = 1.5          # sampled
    cut_ahead_m: float = 2.0
    cut_speed: float = 2.0
    cut_max_s: float = 1.0
    cut_done_deg: float = 10.0
    recover_duration_s: float = 0.5
    # smoother
    heading_rate_max_deg: float = 150.0
    k_heading: float = 3.0
    curvature_slowdown: float = 0.5
    tau_v: float = 0.15
    tau_omega: float = 0.10


SAMPLED = ('y_switch_max', 't_shape_max', 'juke_d_min', 'juke_d_max',
           'brake_speed', 'jab_angle_deg', 'jab_duration_s', 'cut_lateral_m')


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.zeros_like(v)


def _heading_to(p_from: np.ndarray, p_to: np.ndarray) -> float:
    d = p_to - p_from
    return float(math.atan2(d[1], d[0]))


def compute_signals(self_state, defender_state, true_goal, fake_goal, t: float,
                    max_episode_seconds: float, v_max: float, prev_d_ad: Optional[float],
                    dt: float, t_need_factor: float) -> Dict[str, float]:
    s = np.asarray(self_state, dtype=float)
    d = np.asarray(defender_state, dtype=float)
    true_goal = np.asarray(true_goal, dtype=float)
    fake_goal = np.asarray(fake_goal, dtype=float)
    p_a, p_d = s[:2], d[:2]

    d_ad = float(np.linalg.norm(p_a - p_d))
    closing = 0.0 if prev_d_ad is None else (float(prev_d_ad) - d_ad) / dt
    to_d = p_d - p_a
    bearing_d = float(wrap_pi(math.atan2(to_d[1], to_d[0]) - s[2]))
    t_need = float(np.linalg.norm(true_goal - p_a)) / v_max * t_need_factor

    v_d = d[3] * np.array([math.cos(d[2]), math.sin(d[2])])
    to_fake = fake_goal - p_d
    nv, nf = float(np.linalg.norm(v_d)), float(np.linalg.norm(to_fake))
    cos_sim = float(np.dot(v_d, to_fake) / (nv * nf)) if nv > 1e-6 and nf > 1e-6 else 0.0
    dist_term = float(np.clip((np.linalg.norm(p_d - true_goal) - np.linalg.norm(p_d - fake_goal)) / 8.0,
                              0.0, 1.0))
    commit_d = 0.5 * max(cos_sim, 0.0) + 0.5 * dist_term

    return {'t_remain': max_episode_seconds - t, 't_need': t_need, 'd_ad': d_ad,
            'closing': closing, 'bearing_d': bearing_d, 'commit_d': commit_d}


class MotionSmoother:
    """desired (heading, speed) -> normalised (v, omega), smoothly."""

    def __init__(self, params: dict, cfg: FeintConfig, dt: float):
        self.params = params
        self.cfg = cfg
        self.dt = dt
        self.theta_cmd = 0.0
        self.v_out = 0.0
        self.omega_out = 0.0

    def reset(self, theta0: float):
        self.theta_cmd = float(theta0)
        self.v_out = 0.0
        self.omega_out = 0.0

    def step(self, theta: float, theta_target: float, v_target: float) -> Tuple[float, float]:
        cfg, p = self.cfg, self.params
        rate = math.radians(cfg.heading_rate_max_deg) * self.dt
        delta = float(np.clip(wrap_pi(theta_target - self.theta_cmd), -rate, rate))
        self.theta_cmd = float(wrap_pi(self.theta_cmd + delta))

        err = wrap_pi(self.theta_cmd - theta)
        omega_des = float(np.clip(cfg.k_heading * err, -p['omega_max'], p['omega_max']))
        v_des = max(0.0, float(v_target) * (1.0 - cfg.curvature_slowdown * abs(omega_des) / p['omega_max']))

        a_v = min(1.0, self.dt / cfg.tau_v) if cfg.tau_v > 0 else 1.0
        a_w = min(1.0, self.dt / cfg.tau_omega) if cfg.tau_omega > 0 else 1.0
        self.v_out += a_v * (v_des - self.v_out)
        self.omega_out += a_w * (omega_des - self.omega_out)
        return (self.v_out / p['v_max'], self.omega_out / p['omega_max'])


class TwoLayerFeintAttacker:
    PHASES = ('shape', 'switch', 'commit', 'straight',
              'brake', 'jab', 'cut', 'recover')

    def __init__(self, params: dict, cfg: Optional[FeintConfig] = None, dt: float = 1.0 / 20.0,
                 max_episode_seconds: float = 30.0, rng=None):
        self.params = params
        self.cfg = cfg or FeintConfig()
        self.dt = float(dt)
        self.T = float(max_episode_seconds)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.smoother = MotionSmoother(params, self.cfg, self.dt)
        self.reset(assigned_target='A')

    # ------------------------------------------------------------------
    def _sample(self) -> Dict[str, float]:
        cfg, j = self.cfg, self.cfg.jitter
        p = {k: float(getattr(cfg, k)) * (1.0 + self.rng.uniform(-j, j)) for k in SAMPLED}
        p['shape_bias'] = float(self.rng.uniform(cfg.shape_bias_min, cfg.shape_bias_max))
        if p['juke_d_min'] > p['juke_d_max'] - 0.5:
            p['juke_d_min'] = p['juke_d_max'] - 0.5
        return p

    def reset(self, assigned_target: Optional[str] = None):
        if assigned_target is None:
            assigned_target = 'A' if self.rng.random() < 0.5 else 'B'
        self.true = assigned_target
        self.fake = 'B' if assigned_target == 'A' else 'A'
        self.p = self._sample()
        self.t = 0.0
        self.prev_d_ad: Optional[float] = None
        self._smoother_ready = False
        self.deception_off = False

        use_shape = self.cfg.goal_feint_enabled and self.rng.random() >= self.cfg.p_no_goal_feint
        self.goal_state = 'shape' if use_shape else 'commit'
        self.goal_feint_used = bool(use_shape)
        self.switch_t: Optional[float] = None
        self.phase = self.goal_state

        # juke state (filled in by Task 5)
        self.juke_state = 'idle'
        self.juke_count = 0
        self.juke_t0 = 0.0
        self.last_juke_end = -1e9
        self.cut_side = 0
        self.jab_side = 0
        self.jab_heading = 0.0
        self.pass_point = np.zeros(2)

    # ------------------------------------------------------------------
    def step(self, self_state, defender_state, goal_A, goal_B) -> Tuple[float, float]:
        s = np.asarray(self_state, dtype=float)
        d = np.asarray(defender_state, dtype=float)
        gA, gB = np.asarray(goal_A, dtype=float), np.asarray(goal_B, dtype=float)
        true_goal = gA if self.true == 'A' else gB
        fake_goal = gB if self.true == 'A' else gA

        if not self._smoother_ready:
            self.smoother.reset(s[2])
            self._smoother_ready = True

        sig = compute_signals(s, d, true_goal, fake_goal, self.t, self.T,
                              self.params['v_max'], self.prev_d_ad, self.dt,
                              self.cfg.t_need_factor)
        self.prev_d_ad = sig['d_ad']

        if not self.deception_off and sig['t_remain'] < sig['t_need'] + self.cfg.safety_margin_s:
            self.deception_off = True

        if (self.cfg.juke_enabled and self.juke_state == 'idle'
                and not self.deception_off and self._juke_window(sig)):
            self._start_juke(s, d, true_goal)

        if self.juke_state != 'idle':
            theta_t, v_t = self._juke_step(s, d, true_goal)
            self.phase = self.juke_state if self.juke_state != 'idle' else 'commit'
        elif self.deception_off:
            theta_t, v_t = _heading_to(s[:2], true_goal), self.params['v_max']
            self.phase = 'straight'
        else:
            theta_t, v_t = self._goal_step(s, sig, true_goal, fake_goal)

        self.t += self.dt
        return self.smoother.step(s[2], theta_t, v_t)

    # ------------------------------------------------------------------ goal feint
    def _goal_step(self, s, sig, true_goal, fake_goal) -> Tuple[float, float]:
        p_a = s[:2]
        v_max = self.params['v_max']
        if self.goal_state == 'shape':
            if (sig['commit_d'] > self.cfg.commit_thresh
                    or self.t > self.p['t_shape_max']
                    or p_a[1] >= self.p['y_switch_max']):
                self.goal_state = 'switch'
                self.switch_t = self.t
            else:
                b = self.p['shape_bias']
                direction = _unit(b * _unit(fake_goal - p_a) + (1.0 - b) * _unit(true_goal - p_a))
                self.phase = 'shape'
                return float(math.atan2(direction[1], direction[0])), self.cfg.shape_speed_frac * v_max
        if self.goal_state == 'switch':
            if self.t - self.switch_t >= self.cfg.switch_duration_s:
                self.goal_state = 'commit'
            else:
                self.phase = 'switch'
                return _heading_to(p_a, true_goal), v_max
        self.phase = 'commit'
        return _heading_to(p_a, true_goal), v_max

    # ------------------------------------------------------------------ juke (Task 5)
    def _juke_window(self, sig) -> bool:
        return False

    def _start_juke(self, s, d, true_goal) -> None:
        pass

    def _juke_step(self, s, d, true_goal) -> Tuple[float, float]:
        self.juke_state = 'idle'
        return _heading_to(s[:2], true_goal), self.params['v_max']
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest sim2d/feint2/tests/test_attacker_goal.py -q -s`
Expected: `13 passed`. The last test prints the row-2 summary; if `attacker_win_rate <= 0.30`, first check the printed outcomes. Likely fixes in order: raise `commit_thresh` sampling is not the issue (test uses 0.7); lower `t_shape_max` 3.0 → 2.5 if the attacker is being caught during shape; raise `y_switch_max` 11 → 12 if the switch happens too early to move the defender. Update the `FeintConfig` default you changed, nothing else.

- [ ] **Step 5: Commit**

```bash
git add sim2d/feint2/attacker.py sim2d/feint2/tests/test_attacker_goal.py
git commit -m "feint2: TwoLayerFeintAttacker with signals, smoother, goal-feint FSM

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 5: Attacker part 2 — juke FSM

**Files:**
- Modify: `sim2d/feint2/attacker.py` (replace the three stub methods at the bottom)
- Test: `sim2d/feint2/tests/test_attacker_juke.py`

**Interfaces:**
- Consumes: everything from Task 4.
- Produces: real `_juke_window`, `_start_juke`, `_juke_step`; `juke_count` increments per juke; `juke_state` cycles `idle → brake → jab → cut → recover → idle`; `cut_side`/`jab_side` ∈ {+1 (left), −1 (right)}.

- [ ] **Step 1: Write the failing test**

`sim2d/feint2/tests/test_attacker_juke.py`:
```python
import numpy as np

from sim2d.feint2.attacker import FeintConfig, TwoLayerFeintAttacker
from sim2d.feint2.config import make_env
from sim2d.feint2.defender import InterceptDefender
from sim2d.feint2.detectors import is_juke
from sim2d.feint2.rollout import run_batch, summarize

A_PARAMS = {'v_max': 3.0, 'omega_max': 1.2, 'delta_max': np.radians(35), 'L': 0.5}
GOAL_A = np.array([-8.0, 20.0])
GOAL_B = np.array([8.0, 20.0])
DT = 0.05


def _st(x, y, theta, v=0.0):
    return np.array([x, y, theta, v, 0.0], dtype=float)


def _cfg(**kw):
    base = dict(jitter=0.0, p_no_goal_feint=1.0, juke_enabled=True)
    base.update(kw)
    return FeintConfig(**base)


def _make(cfg=None, target='B'):
    att = TwoLayerFeintAttacker(A_PARAMS, cfg=cfg or _cfg(), dt=DT, max_episode_seconds=30.0,
                                rng=np.random.default_rng(0))
    att.reset(assigned_target=target)
    return att


def test_no_trigger_without_closing():
    att = _make()
    att.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 13.5, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att.juke_state == 'idle'      # first tick: closing == 0


def test_trigger_and_side_selection():
    att = _make(target='B')
    att.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 13.5, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    att.step(_st(0, 10.15, np.pi / 2, 3.0), _st(0, 13.4, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att.juke_state == 'brake' and att.phase == 'brake'
    assert att.juke_count == 1
    # defender has no lateral velocity -> side from true goal B (right) -> cut right, jab left
    assert att.cut_side == -1 and att.jab_side == 1
    assert att.goal_state == 'commit'


def test_side_opposes_defender_lateral_velocity():
    att = _make(target='B')
    # defender moving to the attacker's LEFT (-x) while approaching -> cut right
    th = np.arctan2(-1.0, -1.0)
    att.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 13.5, th, 2.0), GOAL_A, GOAL_B)
    att.step(_st(0, 10.15, np.pi / 2, 3.0), _st(-0.07, 13.43, th, 2.0), GOAL_A, GOAL_B)
    assert att.juke_state == 'brake'
    assert att.cut_side == -1
    # mirror: defender moving to the attacker's RIGHT -> cut left
    att2 = _make(target='A')
    th2 = np.arctan2(-1.0, 1.0)
    att2.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 13.5, th2, 2.0), GOAL_A, GOAL_B)
    att2.step(_st(0, 10.15, np.pi / 2, 3.0), _st(0.07, 13.43, th2, 2.0), GOAL_A, GOAL_B)
    assert att2.cut_side == 1


def test_no_trigger_outside_cone_or_range():
    att = _make()
    # defender behind the attacker
    att.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 7, np.pi / 2, 2.0), GOAL_A, GOAL_B)
    att.step(_st(0, 10.15, np.pi / 2, 3.0), _st(0, 7.2, np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att.juke_state == 'idle'
    att = _make()
    # defender too far (6 m)
    att.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 16, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    att.step(_st(0, 10.15, np.pi / 2, 3.0), _st(0, 15.9, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att.juke_state == 'idle'


def test_phase_sequence_and_timing():
    att = _make()
    d0 = _st(0, 13.5, -np.pi / 2, 2.0)
    att.step(_st(0, 10, np.pi / 2, 3.0), d0, GOAL_A, GOAL_B)
    seen = []
    s = _st(0, 10.15, np.pi / 2, 3.0)
    d = _st(0, 13.4, -np.pi / 2, 2.0)
    for _ in range(80):
        v, w = att.step(s, d, GOAL_A, GOAL_B)
        seen.append(att.juke_state)
        # crude kinematic update so the cut can complete
        s = s.copy()
        s[2] += w * 1.2 * DT
        s[0] += v * 3.0 * np.cos(s[2]) * DT
        s[1] += v * 3.0 * np.sin(s[2]) * DT
        s[3] = v * 3.0
    order = [p for i, p in enumerate(seen) if i == 0 or p != seen[i - 1]]
    assert order[:5] == ['brake', 'jab', 'cut', 'recover', 'idle'], order
    assert seen.count('brake') == 4          # 0.20 s
    assert seen.count('jab') == 6            # 0.30 s
    assert seen.count('recover') == 10       # 0.50 s
    assert att.juke_count == 1


def test_jab_turns_left_then_cut_turns_right():
    att = _make(target='B')
    att.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 13.5, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    s = _st(0, 10.15, np.pi / 2, 3.0)
    d = _st(0, 13.4, -np.pi / 2, 2.0)
    omegas = {}
    for _ in range(4 + 6 + 3):
        v, w = att.step(s, d, GOAL_A, GOAL_B)
        omegas.setdefault(att.juke_state, []).append(w)
    assert omegas['jab'][-1] > 0.0          # turning left during jab
    assert omegas['cut'][-1] < omegas['jab'][-1]   # reversing toward the right


def test_cooldown_and_max_jukes():
    att = _make(_cfg(max_jukes=1))
    att.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 13.5, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    s = _st(0, 10.15, np.pi / 2, 3.0)
    d = _st(0, 13.4, -np.pi / 2, 2.0)
    for _ in range(60):
        att.step(s, d, GOAL_A, GOAL_B)
    assert att.juke_state == 'idle' and att.juke_count == 1
    # window still open but max_jukes reached -> no second juke
    att.step(_st(0, 10.15, np.pi / 2, 3.0), _st(0, 13.3, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att.juke_state == 'idle'


def test_juke_only_beats_straight_vs_intercept():
    # Ladder row 3: juke only, goal feint disabled.
    env = make_env(seed=0)
    eps = run_batch(env,
                    make_attacker=lambda: TwoLayerFeintAttacker(
                        env.attacker_params,
                        cfg=FeintConfig(goal_feint_enabled=False, juke_enabled=True),
                        dt=env.dt, max_episode_seconds=env.max_episode_seconds,
                        rng=np.random.default_rng(0)),
                    make_defender=lambda: InterceptDefender(env.defender_params, dt=env.dt),
                    n_episodes=60, base_seed=3000)
    s = summarize(eps)
    juke_rate = np.mean([is_juke(e['attacker'], e['defender'], e['dt'])[0] for e in eps])
    print(s, 'juke_rate', juke_rate)
    assert juke_rate >= 0.5
    assert s['attacker_win_rate'] > 0.30
```

- [ ] **Step 2: Run test to verify it fails**

Run: `$PY -m pytest sim2d/feint2/tests/test_attacker_juke.py -q`
Expected: FAIL on `test_trigger_and_side_selection` (`juke_state == 'idle'`) because the stubs never fire.

- [ ] **Step 3: Replace the three stub methods in attacker.py**

Replace everything from `# ------------------------------------------------------------------ juke (Task 5)` to the end of the file with:

```python
    # ------------------------------------------------------------------ juke
    def _juke_window(self, sig) -> bool:
        cfg, p = self.cfg, self.p
        return (p['juke_d_min'] <= sig['d_ad'] <= p['juke_d_max']
                and abs(sig['bearing_d']) < math.radians(cfg.juke_cone_deg)
                and sig['closing'] > 0.0
                and (self.t - self.last_juke_end) >= cfg.juke_cooldown_s
                and self.juke_count < cfg.max_jukes)

    def _start_juke(self, s, d, true_goal) -> None:
        theta = float(s[2])
        left = np.array([-math.sin(theta), math.cos(theta)])
        v_d = d[3] * np.array([math.cos(d[2]), math.sin(d[2])])

        cut_side = 0
        if float(np.linalg.norm(v_d)) >= self.cfg.stationary_defender_speed:
            lat = float(np.dot(v_d, left))
            if abs(lat) > 1e-6:
                cut_side = -1 if lat > 0 else 1        # go where the defender is not heading
        if cut_side == 0:
            g = float(np.dot(np.asarray(true_goal, dtype=float) - s[:2], left))
            if abs(g) > 1e-6:
                cut_side = 1 if g > 0 else -1
            else:
                cut_side = int(self.rng.choice([-1, 1]))

        self.cut_side = cut_side
        self.jab_side = -cut_side
        self.juke_state = 'brake'
        self.juke_t0 = self.t
        self.juke_count += 1
        self.jab_heading = theta
        self.pass_point = np.asarray(true_goal, dtype=float).copy()
        # a juke is a commitment: never resume shaping afterwards
        if self.goal_state == 'shape':
            self.goal_state = 'commit'

    def _juke_step(self, s, d, true_goal) -> Tuple[float, float]:
        cfg, p = self.cfg, self.p
        theta = float(s[2])
        p_a = s[:2]
        v_max = self.params['v_max']
        elapsed = self.t - self.juke_t0

        if self.juke_state == 'brake':
            if elapsed < cfg.brake_duration_s:
                return theta, p['brake_speed']
            self.juke_state = 'jab'
            self.juke_t0 = self.t
            elapsed = 0.0
            self.jab_heading = float(wrap_pi(theta + self.jab_side * math.radians(p['jab_angle_deg'])))

        if self.juke_state == 'jab':
            if elapsed < p['jab_duration_s']:
                return self.jab_heading, p['brake_speed']
            self.juke_state = 'cut'
            self.juke_t0 = self.t
            elapsed = 0.0
            fwd = np.array([math.cos(theta), math.sin(theta)])
            left = np.array([-math.sin(theta), math.cos(theta)])
            self.pass_point = d[:2] + self.cut_side * p['cut_lateral_m'] * left + cfg.cut_ahead_m * fwd

        if self.juke_state == 'cut':
            h = _heading_to(p_a, self.pass_point)
            err = abs(wrap_pi(h - theta))
            if err >= math.radians(cfg.cut_done_deg) and elapsed < cfg.cut_max_s:
                return h, cfg.cut_speed
            self.juke_state = 'recover'
            self.juke_t0 = self.t
            elapsed = 0.0

        # recover
        if elapsed >= cfg.recover_duration_s:
            self.juke_state = 'idle'
            self.last_juke_end = self.t
        return _heading_to(p_a, np.asarray(true_goal, dtype=float)), v_max
```

Also change the line in `step()` that reads
`self.phase = self.juke_state if self.juke_state != 'idle' else 'commit'`
to
`self.phase = self.juke_state if self.juke_state != 'idle' else 'recover'`
(the tick on which recover ends still belongs to the juke).

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest sim2d/feint2/tests/test_attacker_juke.py -q -s`
Expected: `8 passed`. Notes for likely failures:
- `test_phase_sequence_and_timing` order assertion: the cut may end by `cut_max_s` rather than by heading error; either is fine as long as the order is `brake, jab, cut, recover, idle`.
- `test_juke_only_beats_straight_vs_intercept`: if `juke_rate < 0.5`, the trigger window is not opening (print `att.juke_count` over episodes). Widen `juke_d_max` 4.5 → 5.0 or `juke_cone_deg` 40 → 60. If juke_rate is fine but win rate ≤ 0.30, lower `brake_speed` 1.5 → 1.2 or raise `cut_lateral_m` 1.5 → 2.0. Change the `FeintConfig` default only.

Then run the whole suite: `$PY -m pytest sim2d/feint2/tests -q` → expected `30 passed`.

- [ ] **Step 5: Commit**

```bash
git add sim2d/feint2/attacker.py sim2d/feint2/tests/test_attacker_juke.py
git commit -m "feint2: juke FSM (brake -> jab -> cut -> recover) with side selection

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 6: Sanity ladder + sweeps script

**Files:**
- Create: `sim2d/feint2/sanity.py`
- Test: `sim2d/feint2/tests/test_sanity.py`

**Interfaces:**
- Consumes: `make_env`, `run_batch`, `summarize`, `episode_metrics`, `TwoLayerFeintAttacker`, `FeintConfig`, `InterceptDefender`, `sim2d.rules.StraightAttacker/L1Defender/L2RuleDefender`.
- Produces:
  - `evaluate(env, make_attacker, make_defender, n_episodes, base_seed) -> dict` = `summarize()` keys + `feint_rate, juke_rate, mean_feint_strength, mean_min_d_ad, win_given_feint, win_given_juke`.
  - `LADDER: list[tuple[str, callable(env)->attacker, callable(env)->defender, str]]` rows 1–5.
  - CLI: `python -m sim2d.feint2.sanity --rows all --episodes 200 --seed 0 --sweep none|y_switch|juke_d|brake|all --out logs/feint2/sanity_results.json`

- [ ] **Step 1: Write the failing test**

`sim2d/feint2/tests/test_sanity.py`:
```python
import json

from sim2d.feint2 import sanity
from sim2d.feint2.config import make_env


def test_evaluate_has_extended_keys():
    env = make_env(seed=0)
    name, mk_att, mk_def, note = sanity.LADDER[3]      # row 4: both enabled
    r = sanity.evaluate(env, lambda: mk_att(env), lambda: mk_def(env), n_episodes=5, base_seed=0)
    for k in ('attacker_win_rate', 'feint_rate', 'juke_rate', 'mean_feint_strength',
              'mean_min_d_ad', 'win_given_feint', 'win_given_juke', 'outcomes'):
        assert k in r
    assert r['n_episodes'] == 5


def test_cli_writes_json(tmp_path):
    out = tmp_path / 'res.json'
    sanity.main(['--rows', '1', '--episodes', '3', '--out', str(out)])
    data = json.loads(out.read_text())
    assert 'row1_straight_vs_intercept' in data
    assert data['row1_straight_vs_intercept']['n_episodes'] == 3


def test_sweep_brake(tmp_path):
    out = tmp_path / 'res.json'
    sanity.main(['--rows', 'none', '--sweep', 'brake', '--episodes', '2', '--out', str(out)])
    data = json.loads(out.read_text())
    assert len(data['sweep_brake']) == 4
    assert {row['brake_speed'] for row in data['sweep_brake']} == {1.0, 1.5, 2.0, 3.0}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `$PY -m pytest sim2d/feint2/tests/test_sanity.py -q`
Expected: FAIL with `ImportError: cannot import name 'sanity'`

- [ ] **Step 3: Write sanity.py**

`sim2d/feint2/sanity.py`:
```python
"""Sanity ladder + parameter sweeps for the two-layer feint attacker.

    python -m sim2d.feint2.sanity --rows all --episodes 200
    python -m sim2d.feint2.sanity --rows none --sweep all --episodes 100

Rows (spec §7.2):
  1 StraightAttacker            vs InterceptDefender   expect attacker win <= 30 %
  2 goal feint only             vs InterceptDefender   expect win > row 1, feint_rate >= 0.7
  3 juke only                   vs InterceptDefender   expect win > row 1, juke_rate >= 0.5
  4 both                        vs InterceptDefender   expect win > rows 2 and 3
  5 both                        vs L1 / L2rule         cross-play, no threshold
Writes JSON to --out (default logs/feint2/sanity_results.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim2d.rules import StraightAttacker, L1Defender, L2RuleDefender  # noqa: E402
from sim2d.feint2.config import LOG_DIR, make_env  # noqa: E402
from sim2d.feint2.attacker import FeintConfig, TwoLayerFeintAttacker  # noqa: E402
from sim2d.feint2.defender import InterceptDefender  # noqa: E402
from sim2d.feint2.detectors import episode_metrics  # noqa: E402
from sim2d.feint2.rollout import run_batch, summarize  # noqa: E402


def evaluate(env, make_attacker: Callable, make_defender: Callable,
             n_episodes: int, base_seed: int = 0) -> Dict:
    eps = run_batch(env, make_attacker, make_defender, n_episodes, base_seed)
    metrics = [episode_metrics(e) for e in eps]
    out = summarize(eps)
    wins = np.array([m['winner'] == 'attacker' for m in metrics], dtype=bool)
    feints = np.array([m['is_feint'] for m in metrics], dtype=bool)
    jukes = np.array([m['is_juke'] for m in metrics], dtype=bool)
    out.update({
        'feint_rate': float(feints.mean()) if len(feints) else 0.0,
        'juke_rate': float(jukes.mean()) if len(jukes) else 0.0,
        'mean_feint_strength': float(np.mean([m['feint_strength'] for m in metrics])),
        'mean_min_d_ad': float(np.mean([m['min_d_ad'] for m in metrics])),
        'win_given_feint': float(wins[feints].mean()) if feints.any() else None,
        'win_given_juke': float(wins[jukes].mean()) if jukes.any() else None,
    })
    return out


def _att(cfg_kwargs: Dict, seed: int = 0):
    def make(env):
        return TwoLayerFeintAttacker(env.attacker_params, cfg=FeintConfig(**cfg_kwargs),
                                     dt=env.dt, max_episode_seconds=env.max_episode_seconds,
                                     rng=np.random.default_rng(seed))
    return make


def _intercept(env):
    return InterceptDefender(env.defender_params, dt=env.dt)


LADDER = [
    ('row1_straight_vs_intercept',
     lambda env: StraightAttacker(env.attacker_params), _intercept,
     'expect attacker_win <= 0.30'),
    ('row2_goalfeint_vs_intercept',
     _att(dict(juke_enabled=False, p_no_goal_feint=0.0)), _intercept,
     'expect win > row1 and feint_rate >= 0.70'),
    ('row3_juke_vs_intercept',
     _att(dict(goal_feint_enabled=False)), _intercept,
     'expect win > row1 and juke_rate >= 0.50'),
    ('row4_both_vs_intercept',
     _att(dict()), _intercept,
     'expect win > row2 and > row3'),
    ('row5a_both_vs_L1',
     _att(dict()), lambda env: L1Defender(env.defender_params, horizon_s=1.5, switch_dwell=6),
     'cross-play, no threshold'),
    ('row5b_both_vs_L2rule',
     _att(dict()), lambda env: L2RuleDefender(env.defender_params),
     'cross-play, no threshold'),
]

SWEEPS = {
    'y_switch': ('y_switch_max', [8.0, 10.0, 12.0, 14.0]),
    'juke_d': ('juke_d_max', [3.5, 4.5, 5.5]),
    'brake': ('brake_speed', [1.0, 1.5, 2.0, 3.0]),
}


def run_ladder(rows: List[int], n_episodes: int, seed: int) -> Dict:
    results = {}
    for idx, (name, mk_att, mk_def, note) in enumerate(LADDER, start=1):
        if idx not in rows and not (idx >= 5 and 5 in rows):
            continue
        env = make_env(seed=seed)
        print(f"\n=== {name} ===  ({note})")
        r = evaluate(env, lambda: mk_att(env), lambda: mk_def(env), n_episodes, seed)
        print(f"  attacker_win = {r['attacker_win_rate']:.2%}  feint_rate = {r['feint_rate']:.2%}  "
              f"juke_rate = {r['juke_rate']:.2%}  min_d_ad = {r['mean_min_d_ad']:.2f}")
        print(f"  outcomes = {r['outcomes']}")
        results[name] = r
    return results


def run_sweeps(which: List[str], n_episodes: int, seed: int) -> Dict:
    results = {}
    for key in which:
        param, values = SWEEPS[key]
        rows = []
        print(f"\n=== sweep {key}: {param} in {values} ===")
        for v in values:
            env = make_env(seed=seed)
            mk = _att({param: v})
            r = evaluate(env, lambda: mk(env), lambda: _intercept(env), n_episodes, seed)
            rows.append({param: v, 'attacker_win': r['attacker_win_rate'],
                         'feint_rate': r['feint_rate'], 'juke_rate': r['juke_rate'],
                         'mean_min_d_ad': r['mean_min_d_ad'], 'outcomes': r['outcomes']})
            print(f"  {param}={v:<5} win={r['attacker_win_rate']:.2%}  feint={r['feint_rate']:.2%}  "
                  f"juke={r['juke_rate']:.2%}")
        results[f'sweep_{key}'] = rows
    return results


def main(argv: Optional[List[str]] = None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', default='all', help="'all', 'none', or comma list e.g. 1,2,4")
    ap.add_argument('--sweep', default='none', choices=['none', 'all', *SWEEPS.keys()])
    ap.add_argument('--episodes', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=str(LOG_DIR / 'sanity_results.json'))
    args = ap.parse_args(argv)

    if args.rows == 'all':
        rows = [1, 2, 3, 4, 5]
    elif args.rows == 'none':
        rows = []
    else:
        rows = [int(x) for x in args.rows.split(',') if x]
    sweeps = list(SWEEPS) if args.sweep == 'all' else ([] if args.sweep == 'none' else [args.sweep])

    results = {}
    results.update(run_ladder(rows, args.episodes, args.seed))
    results.update(run_sweeps(sweeps, args.episodes, args.seed))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nResults written to {out}")
    return results


if __name__ == '__main__':
    main()
```

- [ ] **Step 4: Run tests, then the real ladder**

Run: `$PY -m pytest sim2d/feint2/tests/test_sanity.py -q`
Expected: `3 passed`

Run: `$PY -m sim2d.feint2.sanity --rows all --episodes 200 --seed 0`
Expected: prints six rows; check against spec §7.2. Record the printed numbers (they go into Task 8). If row 4 is not above rows 2 and 3, do not tune here; note it and continue (Task 8 reports it honestly).

Run: `$PY -m sim2d.feint2.sanity --rows none --sweep all --episodes 100 --out logs/feint2/sweeps.json`
Expected: three sweep tables; the brake sweep should show lower win at `brake_speed=3.0` (no brake) than at 1.5.

- [ ] **Step 5: Commit**

```bash
git add sim2d/feint2/sanity.py sim2d/feint2/tests/test_sanity.py
git commit -m "feint2: sanity ladder and parameter sweeps

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 7: Phase-coloured trajectory PNG + MP4

**Files:**
- Create: `sim2d/feint2/video.py`
- Test: `sim2d/feint2/tests/test_video.py`

**Interfaces:**
- Consumes: `run_episode`, `episode_metrics`, `TwoLayerFeintAttacker`, `InterceptDefender`, `make_env`.
- Produces:
  - `PHASE_COLORS: dict[str, str]`
  - `plot_episode(ep: dict, out_png: Path) -> Path` static figure
  - `animate_episode(ep: dict, out_mp4: Path, fps: int = 20) -> Path`
  - `pick_episode(env, cfg_kwargs, defender_name, pick, n_search, base_seed) -> dict` where `pick ∈ {'first', 'win', 'juke_win', 'feint_win'}`
  - CLI: `python -m sim2d.feint2.video --pick juke_win --seed 0 --out-dir logs/feint2/viz [--no-mp4]`

- [ ] **Step 1: Write the failing test**

`sim2d/feint2/tests/test_video.py`:
```python
import numpy as np

from sim2d.feint2 import video
from sim2d.feint2.config import make_env


def test_plot_and_pick(tmp_path):
    env = make_env(seed=0)
    ep = video.pick_episode(env, cfg_kwargs={}, defender_name='intercept',
                            pick='first', n_search=1, base_seed=5)
    assert ep['seed'] == 5
    png = video.plot_episode(ep, tmp_path / 'ep.png')
    assert png.exists() and png.stat().st_size > 1000


def test_phase_colors_cover_all_phases():
    from sim2d.feint2.attacker import TwoLayerFeintAttacker
    for p in TwoLayerFeintAttacker.PHASES:
        assert p in video.PHASE_COLORS


def test_animate_short(tmp_path):
    env = make_env(seed=0, max_episode_seconds=2.0)
    ep = video.pick_episode(env, cfg_kwargs={}, defender_name='intercept',
                            pick='first', n_search=1, base_seed=0)
    mp4 = video.animate_episode(ep, tmp_path / 'ep.mp4', fps=10)
    assert mp4.exists() and mp4.stat().st_size > 1000
```

- [ ] **Step 2: Run test to verify it fails**

Run: `$PY -m pytest sim2d/feint2/tests/test_video.py -q`
Expected: FAIL with `ImportError: cannot import name 'video'`

- [ ] **Step 3: Write video.py**

`sim2d/feint2/video.py`:
```python
"""Phase-coloured trajectory figure + MP4 for one scripted episode.

    python -m sim2d.feint2.video --pick juke_win --seed 0
    python -m sim2d.feint2.video --pick first --seed 7 --defender L1 --no-mp4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.animation as animation  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim2d.rules import L1Defender, L2RuleDefender  # noqa: E402
from sim2d.feint2.config import LOG_DIR, make_env  # noqa: E402
from sim2d.feint2.attacker import FeintConfig, TwoLayerFeintAttacker  # noqa: E402
from sim2d.feint2.defender import InterceptDefender  # noqa: E402
from sim2d.feint2.detectors import episode_metrics  # noqa: E402
from sim2d.feint2.rollout import run_episode  # noqa: E402

PHASE_COLORS = {
    'shape': '#f1c40f', 'switch': '#e67e22', 'commit': '#2ecc71', 'straight': '#95a5a6',
    'brake': '#8e44ad', 'jab': '#e74c3c', 'cut': '#c0392b', 'recover': '#27ae60',
}
GOAL_RADIUS = 2.0


def _make_defender(name: str, env):
    if name == 'intercept':
        return InterceptDefender(env.defender_params, dt=env.dt)
    if name == 'L1':
        return L1Defender(env.defender_params, horizon_s=1.5, switch_dwell=6)
    if name == 'L2':
        return L2RuleDefender(env.defender_params)
    raise ValueError(name)


def pick_episode(env, cfg_kwargs: Dict, defender_name: str, pick: str,
                 n_search: int, base_seed: int) -> Dict:
    attacker = TwoLayerFeintAttacker(env.attacker_params, cfg=FeintConfig(**cfg_kwargs),
                                     dt=env.dt, max_episode_seconds=env.max_episode_seconds,
                                     rng=np.random.default_rng(base_seed))
    defender = _make_defender(defender_name, env)
    first: Optional[Dict] = None
    for i in range(n_search):
        ep = run_episode(env, attacker, defender, seed=base_seed + i)
        ep['metrics'] = episode_metrics(ep)
        first = first or ep
        won = ep['metrics']['winner'] == 'attacker'
        if pick == 'first':
            return ep
        if pick == 'win' and won:
            return ep
        if pick == 'juke_win' and won and ep['metrics']['is_juke']:
            return ep
        if pick == 'feint_win' and won and ep['metrics']['is_feint']:
            return ep
    print(f'[video] no episode matched pick={pick!r} in {n_search} seeds; using first')
    return first


def _phase_segments(ep: Dict):
    att = ep['attacker']
    phases = ep['phases']
    segs, cols = [], []
    for i, ph in enumerate(phases):
        segs.append([att[i, :2], att[i + 1, :2]])
        cols.append(PHASE_COLORS.get(ph, '#000000'))
    return segs, cols


def _draw_static(ax, ep: Dict):
    ax.set_xlim(-12.5, 12.5)
    ax.set_ylim(-1.0, 24.8)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.25)
    ax.add_patch(Circle(ep['goal_A'], GOAL_RADIUS, color='#3498db', alpha=0.2))
    ax.add_patch(Circle(ep['goal_B'], GOAL_RADIUS, color='#e67e22', alpha=0.2))
    ax.plot(*ep['goal_A'], marker='*', markersize=18, color='#2980b9')
    ax.plot(*ep['goal_B'], marker='*', markersize=18, color='#d35400')
    m = ep.get('metrics') or episode_metrics(ep)
    ax.set_title(f"seed={ep['seed']} target={ep['assigned_target']} "
                 f"outcome={m['outcome']} feint={m['is_feint']} juke={m['is_juke']}")


def plot_episode(ep: Dict, out_png: Path) -> Path:
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 7.5))
    _draw_static(ax, ep)
    segs, cols = _phase_segments(ep)
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=2.5))
    ax.plot(ep['defender'][:, 0], ep['defender'][:, 1], color='#7f8c8d', lw=1.5, ls='--')
    handles = [Line2D([0], [0], color=c, lw=3, label=p) for p, c in PHASE_COLORS.items()]
    handles.append(Line2D([0], [0], color='#7f8c8d', lw=1.5, ls='--', label='defender'))
    ax.legend(handles=handles, loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return out_png


def animate_episode(ep: Dict, out_mp4: Path, fps: int = 20, trail: int = 40) -> Path:
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    att, dfd = ep['attacker'], ep['defender']
    n = len(ep['phases'])
    fig, ax = plt.subplots(figsize=(7, 7.5))
    _draw_static(ax, ep)
    lc = LineCollection([], linewidths=2.5)
    ax.add_collection(lc)
    d_line, = ax.plot([], [], color='#7f8c8d', lw=1.5, ls='--')
    a_dot = Circle(att[0, :2], 0.25, color='#2c3e50')
    d_dot = Circle(dfd[0, :2], 0.25, color='#c0392b')
    ax.add_patch(a_dot)
    ax.add_patch(d_dot)
    txt = ax.text(-12, 24, '', fontsize=10, va='top')
    segs, cols = _phase_segments(ep)

    def update(i):
        lo = max(0, i - trail)
        lc.set_segments(segs[lo:i])
        lc.set_color(cols[lo:i])
        d_line.set_data(dfd[lo:i + 1, 0], dfd[lo:i + 1, 1])
        a_dot.center = att[i, :2]
        d_dot.center = dfd[i, :2]
        txt.set_text(f"t={i * ep['dt']:.2f}s  phase={ep['phases'][min(i, n - 1)]}")
        return lc, d_line, a_dot, d_dot, txt

    anim = animation.FuncAnimation(fig, update, frames=n, blit=False)
    anim.save(str(out_mp4), writer=animation.FFMpegWriter(fps=fps))
    plt.close(fig)
    return out_mp4


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--pick', default='juke_win', choices=['first', 'win', 'juke_win', 'feint_win'])
    ap.add_argument('--defender', default='intercept', choices=['intercept', 'L1', 'L2'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-search', type=int, default=200)
    ap.add_argument('--out-dir', default=str(LOG_DIR / 'viz'))
    ap.add_argument('--no-mp4', action='store_true')
    ap.add_argument('--no-goal-feint', action='store_true')
    ap.add_argument('--no-juke', action='store_true')
    args = ap.parse_args(argv)

    cfg_kwargs = {}
    if args.no_goal_feint:
        cfg_kwargs['goal_feint_enabled'] = False
    if args.no_juke:
        cfg_kwargs['juke_enabled'] = False

    env = make_env(seed=args.seed)
    ep = pick_episode(env, cfg_kwargs, args.defender, args.pick, args.n_search, args.seed)
    stem = f"{args.pick}_{args.defender}_seed{ep['seed']}"
    out_dir = Path(args.out_dir)
    png = plot_episode(ep, out_dir / f'{stem}.png')
    print(f'[video] wrote {png}  metrics={ep["metrics"]}')
    if not args.no_mp4:
        mp4 = animate_episode(ep, out_dir / f'{stem}.mp4')
        print(f'[video] wrote {mp4}')


if __name__ == '__main__':
    main()
```

- [ ] **Step 4: Run tests and produce the demo videos**

Run: `$PY -m pytest sim2d/feint2/tests/test_video.py -q`
Expected: `3 passed`

Run:
```bash
$PY -m sim2d.feint2.video --pick juke_win --seed 0
$PY -m sim2d.feint2.video --pick feint_win --seed 0 --no-juke
$PY -m sim2d.feint2.video --pick first --seed 0 --defender intercept --no-goal-feint
```
Expected: three PNG + MP4 pairs in `logs/feint2/viz/`. Open the PNGs (Read tool) and confirm by eye: yellow shape segment bending toward the fake goal then green commit; purple/red brake–jab–cut cluster near the defender's dashed path with the defender overshooting to the jab side.

- [ ] **Step 5: Commit**

```bash
git add sim2d/feint2/video.py sim2d/feint2/tests/test_video.py
git commit -m "feint2: phase-coloured trajectory PNG and MP4

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 8: Record results in the experiments log

**Files:**
- Modify: `rl_experiments_log.md` (append a section at the end)

**Interfaces:**
- Consumes: numbers printed by Task 6 (`logs/feint2/sanity_results.json`, `logs/feint2/sweeps.json`) and figures from Task 7.

- [ ] **Step 1: Append the section**

Append to `rl_experiments_log.md` (replace every `<...>` with the real number from the JSON files; no placeholders may remain):

```markdown

---

## Feint2: rule-based two-layer feint attacker vs InterceptDefender — 2026-09-23

Spec: `docs/superpowers/specs/2026-09-23-rule-based-two-layer-feint-design.md`
Code: `sim2d/feint2/` (no existing sim2d files modified)
Rules: catch-based (collision 0.5 m), goal-block rule off (`block_radius: 0.0`), timeout 30 s.

### Ladder (200 ep, seed 0)

| row | attacker | defender | att win | feint rate | juke rate | mean min d_ad | pass? |
|---|---|---|---|---|---|---|---|
| 1 | straight | Intercept | <..>% | <..>% | <..>% | <..> | <= 30 % : <yes/no> |
| 2 | goal feint only | Intercept | <..>% | <..>% | <..>% | <..> | > row1 & feint >= 70 % : <yes/no> |
| 3 | juke only | Intercept | <..>% | <..>% | <..>% | <..> | > row1 & juke >= 50 % : <yes/no> |
| 4 | both | Intercept | <..>% | <..>% | <..>% | <..> | > row2 & > row3 : <yes/no> |
| 5a | both | L1 | <..>% | <..>% | <..>% | <..> | n/a |
| 5b | both | L2rule | <..>% | <..>% | <..>% | <..> | n/a |

### Sweeps (100 ep each)

- `y_switch_max` {8, 10, 12, 14}: win = <..>, <..>, <..>, <..>
- `juke_d_max` {3.5, 4.5, 5.5}: win = <..>, <..>, <..>
- `brake_speed` {1.0, 1.5, 2.0, 3.0}: win = <..>, <..>, <..>, <..>  (3.0 = no brake)

### Analysis

<3-6 sentences: did the brake sweep confirm the Ackermann-radius argument;
which layer contributes more against Intercept; anything the defender
exploits; what to tune next.>

### Figures

`logs/feint2/viz/juke_win_intercept_seed<..>.png`, `feint_win_intercept_seed<..>.png`
```

- [ ] **Step 2: Commit**

```bash
git add rl_experiments_log.md
git commit -m "feint2: log sanity ladder and sweep results

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

## Self-review

**Spec coverage.** §2 rules → Task 1 cfg (block off, 30 s) and existing collision. §4.1 interface → Task 4. §4.3–4.4 signals + scheduler → Task 4 `compute_signals`, `step()`. §4.5 goal FSM → Task 4. §4.6 juke → Task 5. §4.7 smoother → Task 4. §4.8 params → `FeintConfig`. §5 defender → Task 2. §6 no edits → all tasks create only under `sim2d/feint2/`; Task 8 appends to a doc only. §7.1 detectors → Task 3. §7.2 ladder → Task 6 (rows 1–3 also asserted in Tasks 2, 4, 5 tests at 60 episodes). §7.3 sweeps → Task 6. §7.4 video → Task 7. §9 order → task order. Isaac port explicitly out of scope.

**Placeholders.** Only Task 8's `<..>` cells, which are instructions to insert measured numbers, not code placeholders.

**Type consistency.** `run_episode` keys (`attacker, defender, phases, goal_A, goal_B, true_goal, dt, seed, info`) are used identically in `detectors.episode_metrics`, `sanity.evaluate`, and `video`. `InterceptDefender(params, dt=env.dt)` call form is the same in Tasks 2, 4, 5, 6, 7. `FeintConfig` field names used in tests (`juke_enabled, goal_feint_enabled, p_no_goal_feint, jitter, commit_thresh, y_switch_max, t_shape_max, max_jukes, heading_rate_max_deg, tau_v, tau_omega, shape_bias_min/max`) all exist in the dataclass. `TwoLayerFeintAttacker.PHASES` matches `PHASE_COLORS` keys.
