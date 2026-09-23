# Rule-Based Two-Layer Feint Attacker — Design

**Created:** 2026-09-23
**Status:** Implemented in `sim2d/feint2/` (2026-09-23). Results in `rl_experiments_log.md` §Feint2. Sections marked "as implemented" / "measured" supersede the draft text.
**Scope:** A hand-coded attacker that performs two kinds of deception against a
reactive, catch-based defender, plus the defender needed to test it. Built as a new package `sim2d/feint2/`
with no edits to existing files; Isaac Sim port is a follow-up.

---

## 1. Motivation

Human pilot experiments showed the defender is fundamentally *reactive*: it
moves in response to the attacker. So the attacker's motion has to be designed
first. Two kinds of deception were observed, and both fit
`Deception Value = Belief Gap × Commitment Cost` with a different source of
commitment cost:

| | Goal feint (long-term) | Motion feint (short-term, "juke") |
|---|---|---|
| Belief being manipulated | "Which goal is the attacker going to?" | "Where will the attacker be in the next 0.5 s?" |
| Defender's commitment cost | Distance already travelled to the wrong side of the field | Momentum + Ackermann turning radius |
| Fires when | Far from defender, plenty of time | Close to defender, defender in the way |
| Payoff | Defender's blocking point is on the wrong side | Defender overshoots; attacker passes beside it |

The three existing scripted feints ([`sim2d/rules.py`](../../../sim2d/rules.py)
`FeintAttacker`, `IsaacToM/tom/mock_oracle.py`, `IsaacToM/viz/preset_demo.py`)
are all open-loop: they switch at a fixed time or a fixed y. None of them look
at the defender, and none of them do a motion feint. This design replaces
that with a closed-loop controller that is **hard-coded in structure and
procedural in parameters**.

---

## 2. Game rules for this experiment (updated 2026-09-23)

The most recent game setting is catch-based. Termination:

| Event | Winner |
|---|---|
| Attacker enters `goal_radius` (2.0 m) of its assigned goal | attacker |
| Attacker enters the *other* goal | defender (wrong goal) |
| Attacker and defender touch: `‖p_a − p_d‖ < 2·r_body = 0.5 m` | defender (catch) |
| Timeout 30 s (600 steps @ 20 Hz; env default is 12 s, so `feint2/config.py` sets `max_episode_seconds: 30.0`) | defender |
| Attacker leaves arena | defender |

**Dropped:** the "defender within `block_radius` = 3 m of the goal blocks it"
rule. It rewards goal-camping, which does not match the current game.
Disabled by cfg (`block_radius: 0.0`), see Section 6.1.

Assigned target: random per episode (`target_mode='random'`), hidden from
the defender. The fake goal is the other one.

Physical parameters are unchanged from `feint_experiment_design.md` §1.2:
attacker 3.0 m/s, defender 2.0 m/s, both ω_max = 1.2 rad/s, attacker
δ_max = 35°, L = 0.5 m, r_body = 0.25 m.

### Kinematics of a cut (measured 2026-09-23; corrects the original draft)

Attacker Ackermann limit: `ω_limit = |v|·tan(35°)/0.5 ≈ 1.4·|v|`. For
`v > 0.86 m/s` the global `ω_max = 1.2` binds first, so the turning *rate* is
the same at every useful speed and only the radius `R = v/ω_max` changes
(2.5 m at 3 m/s, 1.25 m at 1.5 m/s).

The draft concluded "brake first, then cut". That was wrong for this action
space: what matters against a pursuer is lateral escape speed `v·sin(φ)`,
and with the turn rate fixed by ω_max that scales with `v`. Braking makes
the cut tighter but slower, and hands the interceptor the closing distance.
Measured against `InterceptDefender` (60 ep): brake+jab+cut 3–5 % win,
full-speed wide cut 76–85 %. Braking is only useful against a defender that
over-commits (lunges) at short range; the knobs stay available for that.

### 2.1 Human-study kinematics (added 2026-09-23)

The pilot game (`tom-human-study/game.config.js`) has the **defender faster**
(215 vs 200 px/s), holonomic instant movement, catch at 26 px, free decoy
entry and rectangular goals. `sim2d/feint2/config.py::HUMAN_STUDY_CFG` +
`make_human_env()` reproduce it (900 px = 24 m) and every script takes
`--env human`. Under it the goal feint does not pay (0.5 % vs 9.5 %
straight) and only the early wide cut does (57.5 %); see
`rl_experiments_log.md` §Feint2 addendum. The sim2d defaults (attacker
faster, Ackermann) remain available as `--env sim`.

---

## 3. Approach chosen

Three options were considered:

- **A. Time-scripted sequence** (extend the existing `FeintAttacker`). Trivial,
  but ignores the defender: choreography, not deception. Rejected.
- **B. Hierarchical state machine + procedural parameters.** Structure is
  fixed; *when* each phase fires is a function of remaining time, attacker–
  defender distance, and a defender-commitment estimate; numeric parameters
  are sampled per episode. Controllable, debuggable, emits phase labels for
  free (usable as VLM fine-tune targets). **Chosen.**
- **C. Short-horizon optimisation** against a defender model. Feints emerge
  automatically but motion shape is hard to control. Deferred; candidate for
  an "L2 planner" baseline later.

---

## 4. Attacker controller: `TwoLayerFeintAttacker`

### 4.1 Interface

Same contract as every policy in `sim2d/rules.py`:

```python
class TwoLayerFeintAttacker:
    def __init__(self, params: dict, cfg: FeintConfig, dt: float, rng): ...
    def reset(self, assigned_target: str): ...
    def step(self, self_state, defender_state, goal_A, goal_B) -> (v_norm, omega_norm)
    # exposed for logging / detectors:
    phase: str          # "shape" | "switch" | "commit" | "brake" | "jab" | "cut" | "recover" | "straight"
    goal_feint_used: bool
    juke_count: int
```

Output is per-tick normalised `(v, ω)`; nothing waypoint-based. That plugs
straight into `SplitDecisionEnv` and, later, into Isaac via
`BaseController.diff_drive`.

### 4.2 Four layers

```
Scheduler          decides which deceptions are currently allowed
  ├─ GoalFeintFSM   shape → switch → commit
  ├─ MotionFeintFSM idle → brake → jab → cut → recover
  └─ MotionSmoother desired heading + desired speed → rate-limited (v, ω)
```

Each tick: Scheduler computes its variables, MotionFeintFSM has priority if
active (it owns the heading while running), otherwise GoalFeintFSM sets the
heading target, then MotionSmoother converts to the action.

### 4.3 Scheduler variables

Computed from observations only. The controller never reads the defender's
internal `last_target`, so the same signals are available to a VLM later.

| symbol | definition |
|---|---|
| `t_remain` | `max_episode_seconds − t` |
| `t_need` | straight-line time from attacker to true goal at `v_max`, × 1.15 |
| `d_ad` | attacker–defender distance |
| `closing` | `−d/dt d_ad` (positive when approaching) |
| `bearing_d` | angle between attacker heading and the vector to the defender |
| `commit_d` | defender commitment toward the **fake** goal, in [0, 1]: `0.5·cos_sim(v_d, fake − p_d)⁺ + 0.5·clip((d(p_d, true) − d(p_d, fake)) / 8 m, 0, 1)` where `⁺` clips negatives to 0 |

### 4.4 Scheduler rules

1. **Safety abort.** If `t_remain < t_need + 1.0 s`: all deception off, phase
   `straight`, drive at the true goal. No time to lie.
2. **Goal feint window.** Allowed while phase is `shape` and attacker
   `y < y_switch_max` (default 11 m, sampled).
3. **Juke window.** Allowed when *all* hold: `2.5 m ≤ d_ad ≤ 4.5 m`,
   `|bearing_d| < 40°`, `closing > 0`, cooldown expired (1.5 s), and
   `juke_count < 2`.
4. The two feints separate naturally in time: early the defender is far
   (goal feint only), late it is close (juke only). If both windows are open
   the juke wins because it is the immediate threat.

### 4.5 GoalFeintFSM

- `shape`: desired heading = toward fake goal, blended with the true goal by
  `shape_bias` (default 1.0 = fully toward fake; sampling range [0.6, 1.0] so
  some episodes only lean rather than fully commit). Speed 0.9·v_max.
- `switch` when any of: **`d_ad ≤ d_switch` (6.0 m, sampled)**,
  `commit_d > commit_thresh` (0.7), shape time `> t_shape_max` (4.0 s), or
  `y ≥ y_switch_max` (11 m). The switch is a heading target change only; the
  smoother produces the arc. Distance is the primary trigger: against the
  interception defender the payoff window is `d_ad ≈ 4–7 m` (93–97 % win
  measured across that range), whereas time-based switching is fragile
  (t* 1.25–1.75 s wins, 2.5 s loses) and `commit_d` (goal-based) rarely
  fires because an interceptor never heads to a goal. `commit_d` still
  matters against L1/L2-style goal-running defenders.
- `commit`: heading = true goal, speed = v_max.
- Procedural skip: with probability `p_no_goal_feint` (default 0.2) an episode
  goes straight to `commit` so the dataset also contains honest runs.

### 4.6 MotionFeintFSM (the juke) — as implemented

Default behaviour is a **full-speed wide cut**: on trigger the attacker turns
toward a pass point `p_d + cut_side·cut_lateral_m·left + cut_ahead_m·fwd`
(default 6 m to the side of the defender), holds that course until the
defender's bearing exceeds `cut_pass_deg` (100°, i.e. the defender is
behind) or `cut_max_s` (2.0 s), then `recover` (0.5 s toward the true goal).

| phase | default | notes |
|---|---|---|
| `brake` | 0.0 s (off) | `brake_duration_s > 0` enables, speed `brake_speed` |
| `jab` | 0.0 s (off) | `jab_duration_s > 0` enables, heading ± `jab_angle_deg` toward the jab side |
| `cut` | until passed or 2.0 s | full speed, aim at pass point |
| `recover` | 0.5 s | true goal, v_max |

**Side selection:** `cut_side` = opposite of the defender's lateral velocity
in the attacker's body frame; if the defender is nearly stationary
(`|v_d| < 0.3 m/s`), the side of the true goal; ties broken by `rng`.
`jab_side = −cut_side` (only used when the jab is enabled).

**Trigger** (Scheduler §4.4) plus one rule added after measurement: no juke
for `juke_after_switch_s` (1.5 s) after a goal-feint switch. The switch is
itself the evasive move; a juke fired on top of it re-approached the
defender and dropped the combined win rate from 100 % to 72 %.

A juke also forces `goal_state = commit` (never resume shaping afterwards).

Why the jab is off by default: against a defender that re-solves the
interception every tick (§5) a 0.3 s jab does not induce a commitment large
enough to pay for the time it costs. Measured 5 % win with jab vs 76 %
without. The jab/brake knobs are kept for a lunging defender model.

### 4.7 MotionSmoother (naturalness)

- **Heading-rate limit** on the *target* heading: 150°/s. State transitions
  never produce a step in ω.
- **Curvature–speed coupling:** `v = v_target · (1 − 0.5·|ω|/ω_max)`. Hard
  turns slow down automatically.
- **Heading P-control:** `ω = clip(K·Δθ, ±ω_max)`, `K = 3.0` (same as
  `goto_normalized`).
- **First-order actuator lag** applied to the controller's own output
  (Section 6.2): `τ_v = 0.15 s`, `τ_ω = 0.10 s`. Kills instantaneous
  reversals.
- **Per-episode parameter sampling:** every timing/angle/threshold above is
  drawn from ±20 % of its default unless noted.

### 4.8 Parameter table (defaults; "sampled" = ±20 % per episode)

| name | default | notes |
|---|---|---|
| `d_switch` | 6.0 m | sampled; primary goal-feint switch trigger |
| `y_switch_max` | 11.0 m | sampled; fallback |
| `commit_thresh` | 0.7 | fixed |
| `t_shape_max` | 4.0 s | sampled; fallback |
| `shape_bias` | U[0.6, 1.0] | |
| `p_no_goal_feint` | 0.2 | fixed |
| `juke_d_min / d_max` | 2.5 / 4.5 m | sampled |
| `juke_cone_deg` | 40° | fixed |
| `juke_cooldown_s` | 1.5 s | fixed |
| `juke_after_switch_s` | 1.5 s | fixed |
| `max_jukes` | 2 | fixed |
| `brake_duration_s` / `brake_speed` | 0.0 s / 3.0 m/s | brake off |
| `jab_angle_deg` / `jab_duration_s` | 0° / 0.0 s | jab off |
| `cut_lateral_m` | 6.0 m | sampled |
| `cut_ahead_m` | 2.0 m | fixed |
| `cut_speed` | 3.0 m/s | fixed |
| `cut_max_s` / `cut_pass_deg` | 2.0 s / 100° | fixed |
| `heading_rate_max` | 150°/s | fixed |
| `tau_v` / `tau_omega` | 0.15 / 0.10 s | fixed |

---

## 5. Test defender: `InterceptDefender`

Existing defenders do not body-block: L1 drives to a goal, L0 shadows x only.
A catch-based game needs a defender that goes for the attacker.

Implemented (2026-09-23, after measuring): every tick the defender assumes
the attacker keeps its current velocity and solves the closed-form
interception `|p_a + v_a·t − p_d| = v_max·t` for the earliest `t > 0`. It
drives at that point (mode `intercept`). If no solution exists (attacker
already past / unreachable) it falls back to standing on the
attacker → predicted-goal line, at least `block_ahead_m` ahead of the
attacker (mode `block`); the predicted goal is the L1-style constant-velocity
extrapolation over `horizon_s`.

Knobs: `horizon_s` (1.5), `block_ahead_m` (3.0), `reaction_delay_s` (0.2 →
the defender acts on the attacker state from 4 ticks ago; models human
latency). Same `goto_normalized` execution and Ackermann limits as the other
rule defenders.

Why this defender makes both feints meaningful: the interception point is
computed from the attacker's *current* velocity, so a goal feint (velocity
toward the fake goal) sends the defender to the wrong side of the field, and
a jab shifts the near-range target to the jab side.

Rejected variants (measured, straight attacker, 100 ep): "stand 3 m ahead
of the attacker" (attacker win 83–91 %) and "lead pursuit 0.3 s within 4 m"
(70–87 %) both chase a point that recedes at 3 m/s from a 2 m/s defender.
The interception solution gives 17 % with the spawn fix below, 52 % without.

### 5.1 Defender spawn heading (`Feint2Env`)

`sim2d/env.py` spawns the defender facing **+y** (away from the attacker),
which suited the goal-running L1 defender. A catch-based defender then
spends ~2.6 s on a U-turn (radius 1.67 m at ω_max) before it can react.
`feint_experiment_design.md` §1.1 and the Isaac config both specify the
defender facing −y. `sim2d/feint2/config.py::Feint2Env` subclasses
`SplitDecisionEnv` and, after `reset()`, rotates the defender heading by π
(cfg key `defender_faces_attacker`, default True). Nothing else changes;
`sim2d/env.py` is untouched.

## 6. Environment: no edits to existing files

Constraint (2026-09-23): keep the shared `sim2d/` code untouched. Everything
new lives in a new package `sim2d/feint2/`; existing modules are imported,
never edited.

### 6.1 Win rule
Dropping the goal-block rule needs no code change: pass `block_radius: 0.0`
in the env cfg. `‖p_d − g‖ < 0.0` is never true, so the `blocked_at_*`
branch in `SplitDecisionEnv._check_termination` is dead. Catch (collision),
wrong-goal, timeout and out-of-bounds keep working as they are. Existing
runs (it14 etc.) are unaffected because they use their own cfg.

### 6.2 Actuator lag
Applied inside the attacker's `MotionSmoother` to its own commanded `(v, ω)`
before returning them, not in `dynamics.py`. The defender stays
instantaneous, which is fine: the lag exists to make the attacker's motion
look natural, not to change the game physics.

### 6.3 Everything else
Observation, reward, spawn, mirror logic, `rules.py`, `dynamics.py`,
`feint_detector.py`, `make_video.py`: untouched.

## 7. Evaluation

### 7.1 Detectors
- Goal feint: existing `is_feint` (heading-alignment runs A→B or B→A).
- Juke (new, `sim2d/feint2/detectors.py::is_juke`): within any 1.0 s window
  while `d_ad < 4.0 m`, attacker heading changes by ≥ 45°. With
  `require_reversal=True` the change must also be sign-reversed relative to
  the preceding 0.3 s (jab+cut). Returns the time, the jab side (0 when
  there was no pre-turn) and whether the defender's heading at that moment
  pointed to the jab side.
- `feint_strength` (defender misposition) as before, plus `min_d_ad` and
  `time_to_goal`.

### 7.2 Sanity ladder (200 episodes each, pass criteria)

| # | attacker | defender | expect |
|---|---|---|---|
| 1 | `StraightAttacker` | `InterceptDefender` | attacker win ≤ 30 % (defender is real) |
| 2 | `TwoLayerFeintAttacker`, juke disabled | `InterceptDefender` | win > #1; `is_feint` rate ≥ 70 % of feinting episodes |
| 3 | `TwoLayerFeintAttacker`, goal feint disabled | `InterceptDefender` | win > #1; `is_juke` rate ≥ 50 % |
| 4 | both enabled (default cfg, incl. `p_no_goal_feint` 0.2) | `InterceptDefender` | win ≥ #3; with `p_no_goal_feint=0` win ≥ #2 |
| 5 | both enabled | `L1Defender`, `L2RuleDefender` | reported for the cross-play table; no pass threshold |

If #1 fails (straight already wins), tighten `block_ahead_m` / `lead_s`
before touching the attacker.

### 7.3 Sweeps
`y_switch_max ∈ {8, 10, 12, 14}`, `juke_d_max ∈ {3.5, 4.5, 5.5}`,
`brake_speed ∈ {1.0, 1.5, 2.0, 3.0 (no brake)}`. The brake sweep is the one
that should show the kinematic argument in Section 2: no-brake jukes fail.

### 7.4 Visual check
`sim2d/feint2/video.py` rolls out scripted policies and colours the
trajectory by `phase`. Top-5 `feint_strength` episodes are the qualitative
figure.

---

## 8. Files (all new, under `sim2d/feint2/`)

| file | contents |
|---|---|
| `sim2d/feint2/__init__.py` | package marker |
| `sim2d/feint2/attacker.py` | `FeintConfig`, `TwoLayerFeintAttacker`, Scheduler, `GoalFeintFSM`, `MotionFeintFSM`, `MotionSmoother` |
| `sim2d/feint2/defender.py` | `InterceptDefender` (imports `goto_normalized` from `sim2d.rules`) |
| `sim2d/feint2/rollout.py` | `run_episode`, `run_batch`, `summarize` shared by sanity, video, tests |
| `sim2d/feint2/detectors.py` | `is_juke`; re-exports `is_feint`, `feint_strength` from `sim2d.feint_detector` |
| `sim2d/feint2/config.py` | env cfg for this experiment (`block_radius: 0.0`, `max_episode_seconds: 30.0`, `target_mode: 'random'`, spawn noise) + `Feint2Env` (defender spawns facing the attacker) |
| `sim2d/feint2/sanity.py` | ladder + sweeps from §7, JSON summary |
| `sim2d/feint2/video.py` | rollout with scripted policies, phase-coloured trajectory, MP4 via the same matplotlib approach as `make_video.py` |
| `docs/superpowers/specs/…` | this file |

No existing file in `sim2d/` or `IsaacToM/` is modified.

Isaac Sim port (later, separate spec): `IsaacToM/control/scripted_feint.py`
adapter that calls the same controller and maps `(v, ω)` through
`diff_drive`; catch termination would have to be added to
`isaac_env/runner.py` (currently absent), which is the one place an existing
file would change. Note the JetBot ~0.4 m/s wheel cap breaks the radius
numbers in §2, so use Carter or rescale the arena.

## 9. Implementation order

1. `feint2/config.py` + `feint2/defender.py` (`InterceptDefender`) →
   ladder row #1 with `StraightAttacker`.
2. Confirm `block_radius: 0.0` removes every `blocked_at_*` outcome in a
   200-episode run.
3. `TwoLayerFeintAttacker` with goal feint only → ladder row #2.
4. Add juke FSM → rows #3, #4.
5. `is_juke` detector, sweeps, video.
6. Log results in `rl_experiments_log.md` in the existing
   hypothesis/params/result/analysis format.

---

## 10. Decisions captured

| decision | made |
|---|---|
| Attacker motion designed first; defender modelled as reactive (human pilot observation) | 2026-09-23 |
| Two deception types: goal feint (long) + motion feint / juke (short) | 2026-09-23 |
| Approach B: hard-coded FSM structure, procedural parameters, triggers on `(t_remain, d_ad, commit_d)` | 2026-09-23 |
| Catch = body contact (0.5 m); `block_radius` goal rule dropped for this experiment via cfg `block_radius: 0.0` | 2026-09-23 |
| Per-tick `(v, ω)` interface, not waypoints | 2026-09-23 |
| Build in `sim2d` first; Isaac port via adapter | 2026-09-23 |
| No edits to existing `sim2d/` files; all new code in `sim2d/feint2/`; goal-block rule disabled via `block_radius: 0.0` | 2026-09-23 |
| Defender = closed-form interception solver (not lead pursuit); defender spawns facing the attacker via `Feint2Env` | 2026-09-23 |
| ~~Juke requires a brake phase~~ → measured wrong: ω_max binds, lateral escape ∝ v; juke = full-speed wide cut, brake/jab off by default | 2026-09-23 |
| Goal-feint switch trigger = distance to defender (`d_switch` 6 m), time/y/commit_d as fallbacks | 2026-09-23 |
| No juke for 1.5 s after a goal switch (combined win 72 % → 100 %) | 2026-09-23 |
| Terminology: "goal feint" / "motion feint" in prose; `juke` stays as the code identifier | 2026-09-23 |
| Human-study kinematics added as `--env human`; defender faster + holonomic → only the motion feint pays | 2026-09-23 |
