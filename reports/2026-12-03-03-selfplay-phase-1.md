# Self-play RL, Phase 1: arena and baseline numbers

2026-12-03, 03:00 EST · branch `selfplay/mia` · brief: `docs/selfplay_rl_brief.md` (section 15 amendments included)

All run directories below are under `/srv/shared/mkim229/ToM/selfplay/runs/`. All timings were measured on shared GPUs that other users kept at 94–100 % utilisation.

## 1. Summary

- **Beichen's gate (section 15) is triggered for the defender.** Against the scripted attackers the SFT defender wins 10 to 15 points less through its action tokens at temperature 0 than through the expert (default attacker: 0.690 against 0.828). The attacker is within 5 points (0.300 against 0.336 against the L1 defender). Phase 2 has not been started.
- The expert path in the new arena reproduces the reported numbers on the 560 released test_id scenarios: 0.355 / 0.800 / 0.266 against the reported 0.325 (rerun 0.352) / 0.777 / 0.248.
- The malformed gate (below 2 %) passes at temperature 0 and 0.5, fails narrowly for the attacker at 0.7 (1.9–2.1 %), and fails at the brief's 1.0 (39 % attacker, 23–28 % defender). An action-block mask brings 0.7 to 0.15 % but leaves 1.0 at 4.6 %.
- At temperature 0 the same seed gives the same games twice: 600 of 600 games identical down to every token.
- SFT against SFT, the attacker wins 0.258 (temperature 0) to 0.362 (0.5), inside the 5–95 % band. `FIRST_LEARNER` is the attacker.

## 2. What was done

New code only, in `selfplay/`, `configs/selfplay/` and `tests/selfplay/`. Environment `cosmos`; no package was installed. Nothing was trained and no existing file was changed.

| Brief task | What | Where |
| --- | --- | --- |
| 1 Arena | Plays N games in parallel between any two policies; one batched model call per role per decision step; returns trajectories, raw output, parsed fields, token ids and log-probabilities, scripted policies' logged variables, outcome | `selfplay/arena.py` |
| 2 Sampling | Temperature sampling from the full softmax, top-k / top-p / repetition penalty off; optional action-block mask | `selfplay/vla.py` |
| 3 Malformed output | Zero command for the decision step, step flagged | `selfplay/arena.py` (`TokenVLA`) |
| 4 Evaluation sets | `eval_dev` 200 scenarios (seeds 10,000–10,199), `eval_test` 500 (seeds 20,000–20,499), each exactly half left / half right goal | `selfplay/eval/*.json`, `selfplay/scenarios.py`, `configs/selfplay/sim_splits.yaml` |
| 5 Held-out opponents | Defender type = family × (tau, g): 16 of 80 held out (the simulator's own 4 held-out combos, in every family). Attacker kind: `near_only` held out of 5 | `configs/selfplay/opponents.yaml` |
| 6 Baseline matrix | 11 matchups × 500 games on `eval_test`, on the expert path and on the token path at temperature 0, 0.5, 0.7 and 1.0 | `selfplay/baseline.py`, `selfplay/baseline_report.py` |

The evaluation scenarios draw the scripted defender's (tau, g) from all 20 combos (95 of the 500 `eval_test` scenarios have a held-out combo); rho, depth, law and noise settings are those of the simulator's test_id split. A game ends by the simulator's own rules; a model is queried every 2 simulator steps, as in the SFT evaluations.

Commands (repository root, `~/miniconda3/envs/cosmos/bin/python`); code at commit `2f336a7`, except the figure label, which changed afterwards:

```bash
python -m selfplay.scenarios                                                   # writes the two evaluation sets
python -m selfplay.baseline --path scripted --set eval_test
python -m selfplay.baseline --path expert --set eval_test --batch-size 64
python -m selfplay.baseline --path token --temperature 0 --set eval_test      # also 0.5, 0.7, 1.0
python -m selfplay.baseline --path token --temperature 0.7 --mask --set eval_test --matchups sft_att__sft_def sft_att__l1 default__sft_def   # also 1.0
python -m selfplay.baseline --path expert --set test_id_released --matchups sft_att__sft_def sft_att__l1 default__sft_def                  # also token, temperature 0
python -m selfplay.compare_runs <runs>/p1-token-T0-eval_dev-rep1 <runs>/p1-token-T0-eval_dev-rep2
python -m selfplay.baseline_report --out reports/assets/2026-12-03-03-selfplay-phase-1 <runs>/p1-*
```

The GPU jobs ran in tmux through `selfplay/phase1.sh`; logs are in `/srv/shared/mkim229/ToM/selfplay/logs/phase1-{A,B,C,D}.log`.

| Run directory | Content |
| --- | --- |
| `p1-expert-eval_test` | Expert path, 11 matchups |
| `p1-token-T0-eval_test`, `p1-token-T0.5-eval_test`, `p1-token-T0.7-eval_test`, `p1-token-T1-eval_test` | Token path, 11 matchups each |
| `p1-token-T0.7-mask-eval_test`, `p1-token-T1-mask-eval_test` | Token path with the action-block mask, 3 matchups each |
| `p1-expert-test_id_released`, `p1-token-T0-test_id_released` | The 560 released test_id scenarios, 3 matchups each |
| `p1-token-T0-eval_dev-rep1`, `-rep2` | Determinism: the same 3 matchups twice |
| `p1-scripted-eval_test` | Scripted against scripted, 24 matchups, no GPU |

Each run directory holds `config.yaml`, `run.json` (seed 0, git commit), `log.txt`, and per matchup `games/<matchup>.jsonl` (every game) and `games/<matchup>.summary.json`.

Policies: `sft_att` = `cr2_stage1_credited/final` (token path) or `cr2_stage2_credited/final` (expert path); `sft_def` = `cr2l2def_passive_stage1/final` or `cr2l2def_passive_stage2/final`. Expert path settings: temperature 0.6, top-p 0.98, 96 new tokens, as in `feint_cr2.policy`.

## 3. Results

All values are the **attacker's** win rate with a 95 % Wilson interval; the defender's win rate is one minus it. Full tables, including game length: `reports/assets/2026-12-03-03-selfplay-phase-1/baseline_tables.md`.

![Baseline matrix on eval_test](assets/2026-12-03-03-selfplay-phase-1/baseline_eval_test.png)

### 3.1 Reproduction of the reported numbers (560 released test_id scenarios)

| Matchup | Reported | Expert path, new arena | Token path, temperature 0 |
| --- | --- | --- | --- |
| SFT attacker vs scripted L1 defender | 0.325 (rerun 0.352) | 0.355 [0.317, 0.396] | 0.293 [0.257, 0.332] |
| Scripted attacker vs SFT defender (defender's win rate) | 0.777 | 0.800 [0.765, 0.831] | 0.689 [0.650, 0.726] |
| SFT attacker vs SFT defender | 0.248 | 0.266 [0.231, 0.304] | 0.246 [0.213, 0.284] |

Every reported number lies inside the interval of the new arena's expert path. The arena does not differ from the old evaluation in any way these numbers can show.

### 3.2 Baseline matrix on `eval_test` (500 scenarios)

| Attacker | Defender | Expert | Token T 0 | Token T 0.5 | Token T 0.7 | Token T 1.0 |
| --- | --- | --- | --- | --- | --- | --- |
| SFT | SFT | 0.244 [0.208, 0.284] | 0.258 [0.222, 0.298] | 0.362 [0.321, 0.405] | 0.334 [0.294, 0.376] | 0.110 [0.085, 0.140] |
| SFT | L1 | 0.336 [0.296, 0.379] | 0.300 [0.261, 0.342] | 0.332 [0.292, 0.374] | 0.330 [0.290, 0.372] | 0.028 [0.017, 0.046] |
| SFT | L2 passive | 0.306 [0.267, 0.348] | 0.278 [0.241, 0.319] | 0.326 [0.286, 0.368] | 0.294 [0.256, 0.335] | 0.016 [0.008, 0.031] |
| SFT | L2 bait | 0.338 [0.298, 0.381] | 0.336 [0.296, 0.379] | 0.370 [0.329, 0.413] | 0.342 [0.302, 0.385] | 0.032 [0.020, 0.051] |
| SFT | L2 both | 0.350 [0.309, 0.393] | 0.304 [0.265, 0.346] | 0.340 [0.300, 0.383] | 0.332 [0.292, 0.374] | 0.052 [0.036, 0.075] |
| default | SFT | 0.172 [0.141, 0.208] | 0.310 [0.271, 0.352] | 0.252 [0.216, 0.292] | 0.286 [0.248, 0.327] | 0.466 [0.423, 0.510] |
| feint_full | SFT | 0.188 [0.156, 0.225] | 0.336 [0.296, 0.379] | 0.312 [0.273, 0.354] | 0.318 [0.279, 0.360] | 0.440 [0.397, 0.484] |
| far_only | SFT | 0.146 [0.118, 0.180] | 0.246 [0.210, 0.286] | 0.220 [0.186, 0.258] | 0.206 [0.173, 0.244] | 0.488 [0.444, 0.532] |
| near_only (held out) | SFT | 0.140 [0.112, 0.173] | 0.270 [0.233, 0.311] | 0.266 [0.229, 0.306] | 0.288 [0.250, 0.329] | 0.404 [0.362, 0.448] |
| honest_only | SFT | 0.042 [0.028, 0.063] | 0.076 [0.056, 0.103] | 0.088 [0.066, 0.116] | 0.098 [0.075, 0.127] | 0.348 [0.308, 0.391] |
| honest sprint (reference) | SFT | 0.038 [0.024, 0.059] | 0.062 [0.044, 0.087] | 0.094 [0.071, 0.123] | 0.108 [0.084, 0.138] | 0.364 [0.323, 0.407] |

Scripted against scripted on the same scenarios, for scale: default attacker 0.300 against L1 and 0.266 against L2 passive; honest sprint 0.064 against L1.

Readings:

- **Attacker.** The token path at temperature 0 is 0 to 5 points below the expert path, and at 0.5 it is level with it. At temperature 1.0 the attacker almost never wins, because 39 % of its steps are malformed and execute a zero command.
- **Defender.** The token path is clearly weaker than the expert path at every temperature (section 3.3). At temperature 1.0 even the honest sprint beats it in 36 % of games.
- **SFT against SFT.** On the token path the attacker gains from sampling (0.258 at temperature 0, 0.362 at 0.5). Part of that is the defender being weaker on tokens.
- Games are longer on the token path (18.7–20.0 decision steps at temperature 0 against 15.7–16.9 on the expert path). On the token path 11–13 of 500 attacker games end in a timeout; on the expert path none do.

### 3.3 Token path against expert path (Beichen's gate)

Win rate of the SFT model itself, token path at temperature 0 minus expert path, in points:

| Role | Scripted opponent | Expert | Token T 0 | Difference |
| --- | --- | --- | --- | --- |
| Attacker | L1 | 0.336 | 0.300 | −3.6 |
| Attacker | L2 passive | 0.306 | 0.278 | −2.8 |
| Attacker | L2 bait | 0.338 | 0.336 | −0.2 |
| Attacker | L2 both | 0.350 | 0.304 | −4.6 |
| Attacker | L1, released test_id | 0.355 | 0.293 | −6.2 |
| Defender | default | 0.828 | 0.690 | **−13.8** |
| Defender | feint_full | 0.812 | 0.664 | **−14.8** |
| Defender | far_only | 0.854 | 0.754 | −10.0 |
| Defender | near_only | 0.860 | 0.730 | **−13.0** |
| Defender | honest_only | 0.958 | 0.924 | −3.4 |
| Defender | default, released test_id | 0.800 | 0.689 | **−11.1** |

The defender loses its edge against exactly the attackers that feint; against honest attackers the two paths are close. At temperature 0.5 the defender's gap is 8.0 points against the default attacker and 12.4 against feint_full, so sampling does not close it. The cause was not investigated (section 7).

### 3.4 Malformed rate

Share of decision steps whose output did not parse, attacker / defender, over all matchups of the run:

| Setting | Attacker | Defender | Below 2 % |
| --- | --- | --- | --- |
| Token, temperature 0 | 0.02–0.03 % | 0.01–0.06 % | yes |
| Token, temperature 0.5 | 0.13–0.21 % | 0.02–0.13 % | yes |
| Token, temperature 0.7 | 1.94–2.12 % | 0.77–1.08 % | attacker: no, by a hair |
| Token, temperature 1.0 | 39.2–39.9 % | 22.9–28.5 % | no |
| Token, temperature 0.7, action-block mask | 0.15 % | 0.08 % | yes |
| Token, temperature 1.0, action-block mask | 4.6–4.7 % | 2.9–3.1 % | no |
| Expert | 0–0.01 % | 0 % | yes |

The action-block mask allows only action tokens between `<|traj_future_start|>` and the 16th action token, and then only the end marker. The stored log-probabilities are those of the masked distribution, so the trainer can recompute them exactly. With the mask, temperature 0.7 plays like temperature 0.5 (SFT against SFT 0.366 against 0.362). At temperature 1.0 the mask is not enough: the remaining 3–5 % are errors in the reasoning text.

### 3.5 Determinism and timing

- Temperature 0, same seed, twice on `eval_dev`: 600 of 600 games have the same outcome, the same trajectories and the same tokens at all 15,094 decision steps (`p1-token-T0-eval_dev-rep1`, `-rep2`).
- One matchup of 500 games took 2 to 29 minutes on the token path and 10 to 29 minutes on the expert path, depending on how many of my own and other users' jobs shared the GPU. A matchup lasts as long as its longest game: a single game that runs to the 200-step timeout needs 100 model calls per role at about 1.5 to 3.5 s each.
- Peak GPU memory: 12.3 GiB for the token path with both models loaded at batch 128; 15.7 GiB for the expert path at batch 64. No job was pushed out of memory in this phase.

## 4. Tests

- `python -m pytest tests/selfplay -q`: 18 passed. New in this phase: evaluation sets balanced and inside the seed range, scripted games in the arena equal the existing `feint_def.duel` loop game for game, every scripted policy replays exactly, the arena's lazy observation equals the simulator's, batched policies with malformed steps execute a zero command, Wilson interval.
- Existing suite `VLA/tests`: 24 passed in `cosmos` (without the three files that import `lerobot`) and 9 passed for those three files in `lerobot`. The 2 GPU smoke tests in `test_cr2_model_smoke.py` were not run.

## 5. Gate

| Condition | Met | Evidence |
| --- | --- | --- |
| Malformed rate below 2 % for both SFT models | **Depends on the temperature**: yes at 0 and 0.5 and at 0.7 with the mask; no at 0.7 without it (attacker 1.94–2.12 %) and no at the brief's 1.0 | Section 3.4 |
| At temperature 0 the same seed gives the same result twice | Yes | 600 of 600 games identical |
| SFT against SFT attacker win rate between 5 % and 95 % | Yes | 0.258 at temperature 0, 0.362 at 0.5, 0.244 on the expert path |
| Section 15: token path at temperature 0 not more than 10 points below the expert path, either role, against scripted opponents | **No, for the defender** | −10.0 to −14.8 points against the four feinting attacker kinds; attacker −0.2 to −4.6 (−6.2 on released test_id) |

`FIRST_LEARNER` = attacker: SFT against SFT the attacker wins 0.258 (temperature 0) or 0.362 (0.5), the defender the rest, so the attacker has the lower win rate by more than 5 points at every setting. Set in `configs/selfplay/base.yaml`.

Because the section-15 gate is not met, Phase 2 must not start until Beichen decides (section 8, D-1).

## 6. Deviations from the brief

- **Shared GPUs** (section 15 overrides the section-3 GPU rule). Each job checked `nvidia-smi` and started only on a GPU with its expected peak plus 20 % free.
- **Phase 1 was started before Beichen answered the Phase-0 decisions**, on the operator's instruction. Two provisional values are in use: the seed ranges below, and four temperatures instead of one.
- **Seeds.** Evaluation seeds are 10,000–99,999 and training seeds start at 10,000,000, not "below 100,000" and "from 1,000,000", because the SFT data already uses 0–3,999 and 1,000,000–3,000,399 (Phase-0 decision D-f).
- **Temperature.** `rollout_temperature` in the config is still 1.0. The matrix was run at 0, 0.5, 0.7 and 1.0 so that the choice can be made with numbers.
- **Action-block mask.** Not in the brief. Measured as an option only; off by default.
- **Held-out split is 4 to 1, not about 3 to 1.** It reuses the simulator's own 4 held-out (tau, g) combos, which the SFT attacker has never played against, and holds out 1 of 5 attacker kinds. Cheap to redo.
- **The expert path is called in batches.** The reported numbers came from one game at a time. The model call is the same library function with the same settings; the check is section 3.1.
- **The released test_id scenarios (seeds 2,000,000+) were played** to reproduce the reported numbers. They are outside the evaluation seed range and are used for nothing else.
- **`eval_dev` was used only for the determinism check.** All reported win rates are on `eval_test`, so `eval_test` has now been looked at once per setting.
- One extra commit (`2f336a7`) was made before the runs so that every run directory records a clean commit.

## 7. NOT VERIFIED

- Why the defender is weaker on the token path. Not investigated; candidates are less accurate action tokens than expert chunks, or a difference in how the two paths react during a feint.
- The batched expert call against the one-game-at-a-time call, game for game. Both sample, so they cannot be compared exactly; only the agreement with the reported numbers was checked.
- Reproducibility of sampled runs (temperature above 0) from the seed. Only temperature 0 was run twice.
- Whether held-out and training defender combos differ: the breakdown is in each `summary.json` but the held-out groups are 95 games and no test was done.
- The masked distribution's stored log-probabilities against a recomputation by a training forward pass (that check belongs to Phase 3).
- The 2 GPU smoke tests of the existing suite.

## 8. Decisions needed from Beichen

**D-1. The defender's token path is 10–15 points below its expert path (the section-15 gate).**

- (a) Refresh the defender's action tokens before Phase 2: more stage-1 training of `cr2l2def_passive`, then repeat this matrix.
- (b) Go on with the current checkpoint and measure all progress against the token-path baseline (defender 0.690 against the default attacker).
- (c) Diagnose first: compare token chunks and expert chunks on the same observations, about half a day, then choose (a) or (b).

Recommendation: (c), then most likely (a). The gap sits in the games where the attacker feints, which is what the experiment is about, and with (b) the first RL iterations would be spent recovering what the SFT model already knows on the other path.

**D-2. Sampling temperature** (Phase-0 decision D-a, now with game results).

- 0.5 without a mask: malformed at most 0.21 %, attacker level with the expert path.
- 0.7 with the action-block mask: malformed 0.15 %, more exploration in the reasoning text, same win rates as 0.5.
- 0.7 without a mask fails the 2 % gate for the attacker by a hair; 1.0 fails with or without the mask.

Recommendation: 0.5 without a mask for learner and opponents. It needs nothing the brief does not already have.

**D-3. Seed ranges**: confirm evaluation 10,000–99,999 and training from 10,000,000.

**D-4. Held-out split**: accept 4 to 1 (16 of 80 defender types, `near_only` of 5 attacker kinds), or name another split.

The Phase-0 decisions D-b to D-e, D-g and D-h are still open and are needed before Phase 2 or 3.

## 9. What comes next

Nothing runs until D-1 is decided. After that, Phase 2 (rollout records, hindsight labels, agreement check) needs D-2 and D-3 from this report and D-b, D-c, D-d and D-e from the Phase-0 report. The arena already stores token ids and log-probabilities per decision step and the scripted policies' logged belief and mode per simulator step, which is what the labels will read.
