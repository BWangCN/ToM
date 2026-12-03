# Self-play RL post-training of the attacker and defender VLAs: experiment brief

Nov 30, 2026 · @Beichen

Starting from the two SFT checkpoints, post-train the attacker and the defender in turns with RL against frozen opponents, and measure whether each side gets stronger while its stated reasoning stays correct. The brief is written to be executed phase by phase with Claude Code.

Section 0 was filled in by the operator (Mia) on 2026-12-02. Section 15 holds Beichen's amendments of 2026-12-02; where it differs from sections 1 to 14, section 15 wins.

## 0. Fill in before starting

Every path and machine setting lives in this one block. The rest of the brief refers to these names. Claude Code must stop if a value is missing or a path does not exist.

```text
REPO_ROOT          = /home/mkim229/ToM
ATTACKER_SFT_CKPT  = VLA/outputs/cr2_stage1_credited/final          (VLM, acts through its action tokens)
DEFENDER_SFT_CKPT  = VLA/outputs/cr2l2def_passive_stage1/final      (VLM, level-2 defender, acts through its action tokens)
ATTACKER_EXPERT_CKPT = VLA/outputs/cr2_stage2_credited/final        (same VLM + flow-matching expert; evaluation only, section 15)
DEFENDER_EXPERT_CKPT = VLA/outputs/cr2l2def_passive_stage2/final    (same VLM + flow-matching expert; evaluation only, section 15)
SFT_DATA_ATTACKER  = VLA/cr2_data/train_credited                    (validation: VLA/cr2_data/val_all)
SFT_DATA_DEFENDER  = VLA/cr2_data/l2def_passive_train               (validation: VLA/cr2_data/l2def_passive_val)
SIM_ENTRYPOINT     = feint_def.duel:DuelEnv                         (VLA/feint_def/duel.py, on feint_sim 1.6.0 in VLA/sim_code/)
SCRIPTED_POLICIES  = feint_sim.attacker:Attacker, feint_sim.defender:GreedyDefender, feint_def.l2_defender
OUTPUT_ROOT        = /srv/shared/mkim229/ToM/selfplay
GPUS_TRAIN         = whichever of 0, 1, 2 has the free memory (shared GPUs, section 15)
GPUS_ROLLOUT       = whichever of 0, 1, 2 has the free memory (shared GPUs, section 15)
PYTHON_ENV         = cosmos                                         (~/miniconda3/envs/cosmos, PYTHONPATH=VLA)
BRANCH             = selfplay/mia
LOGGER             = tensorboard
```

## 1. How to run this brief with Claude Code

1. Fill in section 0.
2. Export this doc as Markdown and commit it to the repository as `docs/selfplay_rl_brief.md`. Claude Code reads that file, not this page.
3. Run one phase at a time. Paste the prompt below into Claude Code and set `PHASE`.
4. Read the report it writes. Start the next phase only when the gate of the current phase is met.
5. Send each report to Beichen. The decisions in section 14 are his.

```text
BRIEF_PATH = docs/selfplay_rl_brief.md
PHASE      = 0

Read BRIEF_PATH in full before doing anything else.
Execute only Phase PHASE of the brief. Follow section 3, "Rules for Claude Code", exactly.
Use the values in section 0 of the brief. If a value is missing or a path does not exist, stop and tell me which one.
When the phase is complete, or when you hit a stop condition, write the report to
reports/YYYY-MM-DD-HH-selfplay-phase-PHASE.md using the report template in section 13. Then stop and wait.
Do not start a later phase. Do not change anything the brief lists as hands-off.
If you cannot meet a requirement, say so in the report under "Deviations". Never deliver less without saying so.
```

| Phase | Produces | Gate |
| --- | --- | --- |
| 0. Audit | Facts about the repository, the two checkpoints, the simulator and the hardware | Assumptions A1 to A4 hold and a memory plan exists |
| 1. Arena | A match runner, fixed evaluation scenarios, baseline win rates | Malformed outputs under 2 %; SFT against SFT win rate between 5 % and 95 % |
| 2. Records and labels | Rollout records, hindsight labels, the agreement check | Log-probabilities reproduce from the records; labels validated on scripted opponents |
| 3. Trainer | The losses, unit tests, a one-side sanity run | Tests pass; each role improves against a fixed scripted opponent |
| 4. Self-play | A smoke run, then the pilot run in two arms | No stop condition fired |
| 5. Evaluation | Cross-play matrix, reasoning metrics, the final report | Report delivered |

Phases 0 to 2 train nothing. The first model update happens in Phase 3.

## 2. What this experiment is

**The game.** Two robots share an arena with two goals. Only the attacker knows which goal is the true one. The attacker tries to reach it and the defender tries to stop it. The simulator's own rules decide when a game ends and who won; Phase 0 records them.

**The two models.** An attacker VLA and a defender VLA, each already fine-tuned with supervision (SFT). They are two separate sets of weights. At each decision step a model first writes its guess of the opponent's intention, then outputs an action.

**The question.** Does RL against a frozen opponent make each side stronger than its SFT version, and does the written guess stay correct while it does?

**The method in one paragraph.** One role learns while the other is frozen. The learner plays several games from the same starting situation against an opponent drawn from a pool. After each game, rules compute what the opponent actually did and who won. The written guess is trained toward what actually happened. The action is trained toward winning. After a fixed budget the two roles swap.

**Where each statement comes from**

| Statement | Source | Status |
| --- | --- | --- |
| Two SFT checkpoints exist, one per role | Beichen, 2026-11-30 | Known |
| Each model writes a guess of the opponent's intention, then an action | Beichen, 2026-11-30 | Known; the exact format is read in Phase 0 |
| Opponent pool, fixed-budget alternation, GRPO, all VLM weights trained | Design notes, 2026-11-28 | Decided |
| Two credit channels: the guess learns from hindsight labels, the action from the outcome | Design notes, 2026-11-28 | Proposed; the pilot runs it beside a shared-credit control |
| How often a model reasons | Not decided | This brief keeps the cadence used in SFT |

**Assumptions to verify in Phase 0.** The author of this brief has not seen the repository. If an assumption is false, stop and report.

- **A1.** The VLM emits the action as discrete tokens, so the log-probability of an action can be computed.
- **A2.** The simulator can be stepped in closed loop with two policies and is reproducible from a seed.
- **A3.** The written guess can be parsed into a closed set of values by a deterministic rule.
- **A4.** The rule-based attacker and defender policies can run as live opponents.
- **A5.** The hardware can train all weights of one model while holding frozen copies for rollouts.

**Out of scope.** Changing the SFT data or the output format, a baseline without written reasoning, a small-policy baseline, human opponents, and real robots.

## 3. Rules for Claude Code

- **Repository.** Work only inside `REPO_ROOT`, on branch `BRANCH`. Never develop in a temporary or scratch directory. Never push to `main` and never rewrite history.
- **Hands off.** Do not edit the SFT checkpoints, the SFT data, the simulator's dynamics and termination rules, or the existing scripted policies. If one of them has to change, stop and ask.
- **New code.** Put it in a new package `selfplay/`, with configs in `configs/selfplay/` and tests in `tests/selfplay/`. Existing behaviour does not change and the existing test suite stays green.
- **Large files.** Checkpoints, rollouts and logs go under `OUTPUT_ROOT`, never into git.
- **Config.** Every setting in section 11 is read from a YAML file. Each run saves its resolved config, its seed and the git commit hash in its run directory.
- **Seeds.** Evaluation scenarios use seeds below 100,000 and are stored in files. Training scenarios use seeds from 1,000,000 upward. Never train on an evaluation seed.
- **GPU.** Run `nvidia-smi` before every job. If another job is using a GPU you need, do not start, and say so. Long jobs run in tmux with logs under `OUTPUT_ROOT/logs/`.
- **System.** No sudo and no system packages. Use `PYTHON_ENV`. If a new Python package is needed, name it in the report before installing it.
- **Tests.** Each phase adds unit tests. Run them before writing the report and state pass or fail.
- **Numbers.** Every number in a report comes from a logged run and names its run directory. Mark anything you did not check as NOT VERIFIED.
- **Choices.** If a choice is cheap to redo, take the smallest step and list it in the report. If it is expensive to redo, changes a gate, or appears in section 14, stop and ask.
- **No silent deviation.** If you cannot meet a requirement, or you do something different, write it under "Deviations" with the reason. Never deliver less without saying so.
- **Reports.** End every phase with a report at `reports/YYYY-MM-DD-HH-<short-task>.md`, in local time, using the template in section 13. Then stop.
- **Commits.** Commit at the end of each phase with the message `selfplay: phase N, <summary>`. Do not push unless the operator asks.
- **Figures.** Blue `#1f77b4` for the attacker and orange `#ff7f0e` for the defender, with axis labels and units.

## 4. The training loop at a glance

&#91;embedded content: training loop · SFT checkpoints, opponent pool, games, scoring, update\]

The learner and a frozen opponent play G games per scenario, and rules then score each game. Hindsight labels train what the learner wrote about its opponent. The outcome trains what it chose to do.

The same loop as text:

```text
attacker v0 = ATTACKER_SFT_CKPT              defender v0 = DEFENDER_SFT_CKPT
pool[attacker] = {v0, scripted attackers}    pool[defender] = {v0, scripted defenders}

for round in 1..N_ROUNDS:
    for learner in (FIRST_LEARNER, the other role):          # one turn each
        for iteration in 1..N_ITERS:
            opponent = draw from pool[the other role]          # frozen
            games    = S scenarios x G games each              # both sides sample
            scores   = hindsight labels, agreement, outcome    # by rule, after each game
            loss     = choice-span policy gradient
                     + belief-span cross-entropy
                     + KL to the learner's own SFT checkpoint
                     + SFT replay
            update all VLM weights of the learner
        save the learner as the next version in pool[learner's role]
```

**Terms used in the rest of the brief**

| Term | Meaning |
| --- | --- |
| Decision step | One model call: the model reads the current observation, writes its guess, then outputs one action. The cadence is the one used in SFT. |
| Game | From reset to termination, as the simulator defines it. |
| Outcome z | +1 if the learner won the game, -1 if it lost, 0 if the simulator scores it as neither. |
| Scenario | Everything that fixes the start of a game: layout, start poses, goal positions, which goal is true, and a seed. |
| Group | G games of the learner on the same scenario against the same opponent. |
| Iteration | Collect S groups, then update the learner once. |
| Turn | N\_ITERS iterations with one role learning. |
| Round | An attacker turn and a defender turn. |
| Belief span | The tokens of the written guess: statements about the opponent that can be checked after the game. |
| Choice span | The tokens of the model's own declared decision, if it writes one, plus the action tokens. |
| Hindsight label | The value a belief field should have had, computed by rule from the finished game. |
| Agreement c | 1 if the declared decision matches the executed action at that step, else 0. It is 1 everywhere if the model writes no decision. |
| Version vK | The K-th saved copy of a role's weights. v0 is the SFT checkpoint. |

## 5. Phase 0: audit, no training

This phase replaces every assumption in the brief with a fact from the repository. It trains nothing and changes no existing file.

1. **Model input and output.** Find how each checkpoint is loaded, how the prompt is built for each role, which images and history the model sees, and where the attacker's prompt states the true goal. Record the generation settings used when the SFT models were evaluated.
2. **Output format.** Run each checkpoint on 20 validation samples from its SFT data. Save the raw generated text and token ids. Write down the grammar of the output: the fields, their order, their value sets, and how the action is tokenised.
3. **Schema map.** Write `configs/selfplay/schema_map.yaml`. Give every output field one role: `belief`, `decision`, `action` or `other`. For each `belief` field, write its value set and a draft rule that computes its hindsight label from a finished game. Section 7 says what a valid rule is.
4. **Action path.** State whether the action is discrete tokens, how many tokens one step has, how they decode to robot commands, and whether a separate continuous decoder exists. This checks A1.
5. **Simulator.** Find the reset and step interface, the termination rules, who wins on a timeout, whether a game can end as neither a win nor a loss, the control rate, and how many simulator steps one decision step covers. Test determinism: the same seed and the same actions must give the same trajectory.
6. **Scripted policies.** List the rule-based attacker and defender types and their parameters. Run each as a live opponent for 10 games.
7. **Throughput.** Measure batched generation time per decision step at batch sizes 1, 8, 32 and the largest that fits. Measure tokens per step and decision steps per game.
8. **Memory.** Dry-run one training step that updates all VLM weights at the longest sequence length. Keep the master weights in 32-bit floats and use 16-bit autocast for the forward pass. Report peak memory and propose how to use `GPUS_TRAIN` and `GPUS_ROLLOUT`.

Why 32-bit master weights: at a learning rate near 1e-6, one update changes a weight by less than a 16-bit float can represent, so a model stored in 16 bits would not move at all.

Project the wall-clock time of one iteration from the measurements, where B is the rollout batch size:

```text
t_iteration = steps_per_game * ceil(S * G / B) * (t_gen_learner(B) + t_gen_opponent(B)) + t_sim + t_update
```

**The report contains**

- the output grammar, with two raw examples per role;
- the schema map;
- pass or fail for A1 to A5, each with its evidence;
- every measured number, with its run directory;
- the projected time of one smoke iteration and one pilot iteration (section 9);
- a proposed value for every setting marked "measured in Phase 0" in section 11;
- open questions.

**Gate.** A1 to A4 pass and A5 has a workable plan. Otherwise stop. If the output has no checkable `belief` field, or no `decision` field, say so plainly: section 14, decision D6, covers what happens next.

## 6. Phase 1: arena and baseline numbers

This phase builds the tool that plays games between any two policies, and measures where the SFT models stand before any RL.

1. **Arena.** `selfplay/arena.py` plays N games between any attacker and any defender. A policy is a checkpoint or a scripted policy. Games run in parallel: all active games advance one decision step together, with one batched model call per role. For each game the arena returns both trajectories, each model's raw output and parsed fields at every step, and the outcome.
2. **Sampling.** Models sample with temperature `ROLLOUT_TEMPERATURE`. Top-k, top-p and repetition penalty are off. The trainer needs the exact distribution the tokens were drawn from, and truncated sampling would change it.
3. **Malformed output.** If an output cannot be parsed, the robot executes a zero command for that step and the step is flagged `malformed`.
4. **Evaluation sets.** Create `eval_dev` with 200 scenarios and `eval_test` with 500, both balanced between the two goals. Store them in `selfplay/eval/`. Use `eval_dev` during development and `eval_test` only for reported numbers.
5. **Held-out scripted opponents.** Split the scripted opponent types into a training set and a held-out set, about three to one, by parameter setting. Record the split in `configs/selfplay/opponents.yaml`. Held-out types never enter an opponent pool.
6. **Baseline matrix.** On `eval_test`, measure the attacker's win rate for the SFT attacker against the SFT defender, the SFT attacker against each scripted defender type, and each scripted attacker type against the SFT defender.

**Metrics.** Attacker win rate with a 95 % Wilson interval, mean game length in decision steps, and malformed-output rate per role.

**First learner.** `FIRST_LEARNER` is the role with the lower win rate in SFT against SFT. If the two are within 5 points, it is the attacker. State it in the report.

**Gate**

- The malformed rate is below 2 % for both SFT models.
- At temperature 0, the same seed gives the same result twice.
- The attacker's win rate in SFT against SFT lies between 5 % and 95 %. Outside that range one role gets almost no learning signal: stop and report.

## 7. Phase 2: rollout records, hindsight labels, agreement check

This phase makes every game usable for training. It records what the learner generated and computes, by rule, what the correct guesses were.

**Rollout record.** One record per decision step of the learner. It holds:

- the run, scenario, group and game ids, the role, and the opponent's id;
- the step index and the simulator time;
- everything needed to rebuild the exact model input of that step;
- the generated token ids, and the log-probability of each one under the sampling distribution;
- the token span of every field, and the parsed values;
- the executed command and both robots' states;
- the outcome z, filled in when the game ends.

**Reproduction test.** Rebuild the input of 100 random records, run the same checkpoint once on the full sequence, and recompute the log-probabilities. The mean absolute difference from the stored values must be below 0.01 nats per token, and no token may differ by more than 0.1. A larger gap is a bug in the prompt, the image order, the temperature or the cache. If 16-bit arithmetic alone exceeds these limits, report the measured differences; do not loosen the limits silently.

**Hindsight labels.** `selfplay/hindsight.py` takes one finished game and returns, for every decision step and every `belief` field, the correct value or `None`. A valid rule:

- reads only simulator logs: positions, velocities, commands, goals and the outcome. It never reads either model's text;
- uses the simulator's truth when the field is about a hidden fact. Example: the defender's guess of the true goal is labelled with the true goal;
- uses what the opponent did next when the field is about the opponent's coming behaviour. Example: the attacker's guess of which side the defender will cover is labelled with the side the defender moved toward in the next `PREDICT_HORIZON` seconds;
- returns `None` when the game holds no evidence for that field at that step. Such a field is left out of the loss;
- takes its thresholds from the config.

**Validating the labels**

- Against scripted opponents, whose hidden parameters are known, the labels must match the truth on at least 90 % of labelled steps.
- On the SFT data, run the labeller on the recorded games and report, per field, how often it agrees with the SFT annotation. For any field below 70 %, list five disagreeing examples. Beichen decides whether such a field is trained.

**Agreement check.** This applies only if the schema has a `decision` field. A rule classifies the motion executed after each step into the decision's value set, and c is 1 when it equals the declared decision. On the SFT data the rule must agree with the recorded decisions on at least 95 % of steps. Without a `decision` field, c is 1 everywhere and the report says so.

**New arena metrics.** Belief accuracy per field, which is the share of labelled steps where the written value equals the label, and the agreement rate. Rerun the Phase 1 baseline matrix with both.

**Gate.** The reproduction test passes. Label validation against scripted opponents passes. The report shows the agreement with the SFT annotations, and the baseline belief accuracy and agreement rate of both SFT models.

## 8. Phase 3: the trainer

This phase implements the losses, proves them with unit tests, and shows on one role at a time that training against a fixed opponent raises the win rate.

**Credit per step.** For game i of a group and decision step t:

```latex
\begin{aligned}
u_{i,t} &= \begin{cases} c_{i,t} & \text{if } z_i = +1 \\ -1 & \text{if } z_i = -1 \end{cases} \\
b_i &= \frac{1}{G-1} \sum_{j \neq i} z_j \\
A_{i,t} &= u_{i,t} - b_i
\end{aligned}
```

A win counts only at steps where the declared decision and the action agree. A loss always counts. The baseline b is the mean outcome of the other games in the group, and it is 0 when G is 1. A malformed step gets u = -1 whatever the outcome. If z is 0, u is 0.

**Choice-span loss.** For every choice token k of step (i, t), which means the decision tokens and the action tokens:

```latex
\begin{aligned}
\rho_k &= \exp\big( \log \pi_\theta(y_k \mid \mathrm{prefix}_k) - \log \pi_{\mathrm{old}}(y_k \mid \mathrm{prefix}_k) \big) \\
L_{\mathrm{choice}} &= - \operatorname{mean}_k \, \min\big( \rho_k A_{i,t},\ \operatorname{clip}(\rho_k,\, 1-\epsilon,\, 1+\epsilon)\, A_{i,t} \big)
\end{aligned}
```

The old log-probability is the one stored in the record. Both sides use logits divided by `ROLLOUT_TEMPERATURE`. For a malformed step the loss covers every generated token of that step.

**Belief-span loss.** For each step, build the relabelled sequence: the same prompt and fields, with every labelled belief value replaced by its hindsight label y\*. Then:

```latex
L_{\mathrm{belief}} = \operatorname{mean}_{k \in \text{label tokens}} \big( -\log \pi_\theta(y^{*}_k \mid \text{relabelled prefix}_k) \big)
```

Belief tokens receive no credit from the outcome. Choice tokens receive no label loss. That separation is the point of the split-credit arm.

**KL term.** The reference is the learner's own SFT checkpoint, frozen:

```latex
L_{\mathrm{KL}} = \operatorname{mean}_{k \in \text{generated tokens}} \mathrm{KL}\big( \pi_\theta(\cdot \mid \mathrm{prefix}_k) \,\|\, \pi_{\mathrm{ref}}(\cdot \mid \mathrm{prefix}_k) \big)
```

**SFT replay.** L\_sft is the ordinary supervised loss on a minibatch drawn from the learner's SFT data.

**Total loss**

```latex
L = L_{\mathrm{choice}} + \lambda_b L_{\mathrm{belief}} + \beta L_{\mathrm{KL}} + \lambda_{\mathrm{sft}} L_{\mathrm{sft}}
```

In the config, λ\_b is `belief_weight`, β is `kl_weight`, λ\_sft is `sft_weight` and ε is `clip_eps`.

**Shared-credit arm, the control.** `credit_mode: shared` replaces the first two terms. Each game gets one number:

```latex
\begin{aligned}
r_i &= z_i + w_{\mathrm{acc}}\, \mathrm{acc}_i + w_{\mathrm{agr}}\, \mathrm{agr}_i \\
A_i &= r_i - \frac{1}{G-1} \sum_{j \neq i} r_j
\end{aligned}
```

Here acc is the game's belief accuracy and agr its agreement rate. Every generated token of the game, belief, decision and action alike, uses A\_i in the clipped loss. There is no belief cross-entropy. The KL term and SFT replay stay the same.

**Updating all weights**

- Trainable: every VLM weight, which means the vision encoder, the projector, the language model and the action-token embeddings. Frozen: the continuous action decoder, if there is one, and every opponent.
- Master weights in 32-bit floats, with 16-bit autocast in the forward pass.
- AdamW without weight decay, learning rate `LR`, linear warm-up over `WARMUP_ITERS` iterations, gradient clipping at `GRAD_CLIP`.
- One pass over each iteration's records in minibatches. Accumulate gradients if memory requires it.
- A step needs a second forward pass only when its relabelled sequence differs from the generated one.

**Unit tests**

1. Mask test. With only L\_choice active, the gradient at the logits of belief positions is exactly zero. With only L\_belief active, it is exactly zero at choice positions.
2. Credit test. A hand-computed group of four games reproduces u, b and A. It includes a won game with one disagreeing step and one malformed step.
3. KL test. At initialisation L\_KL is below 1e-4.
4. Ratio test. At initialisation every ρ is within 0.05 of 1.
5. Arm test. With `credit_mode: shared`, every generated token of a game carries the same advantage.
6. Frozen test. After one update, the decoder's weights and the opponent's weights are unchanged bit for bit.

**Sanity run, one role, no self-play.** For each role, pick the scripted opponent type from the training set against which the SFT model's win rate is closest to 50 %. Train the role against that one opponent for `SANITY_ITERS` iterations in the split-credit arm. Evaluate on `eval_dev` against the same opponent.

**Gate**

- All unit tests pass.
- Each role's win rate against its sanity opponent rises by at least 10 points over its SFT version, and the two Wilson intervals do not overlap.
- Belief accuracy falls by no more than 5 points, the malformed rate stays below 2 %, and the role's SFT validation loss rises by no more than 10 %.
- If the win rate does not rise, stop and report. Self-play does not start on a trainer that cannot beat a fixed opponent.

## 9. Phase 4: self-play

**Opponent pool.** Each role has a pool: its saved versions v0, v1 and so on, plus the scripted policies of that role from the training set.

- In each iteration, 20 % of the groups play a scripted opponent, drawn uniformly from the training types.
- The other 80 % play one neural opponent, the same for the whole iteration: the latest version with probability 0.625, otherwise an older version drawn uniformly. One neural opponent per iteration keeps model loading and memory small.
- While only v0 exists, the latest version is v0.
- Keep at most `POOL_MAX_VERSIONS` versions per role on disk. Always keep v0 and the latest; drop the oldest of the rest.
- A frozen opponent samples with `OPPONENT_TEMPERATURE` and never receives gradients.

**Schedule**

- `FIRST_LEARNER` learns first.
- A turn is `N_ITERS` iterations. At the end of a turn, save the learner as the next version of its role. Then evaluate it on `eval_dev` against the other role's v0 and latest version.
- A round is two turns. Run `N_ROUNDS` rounds.

**Budgets**

| Run | S | G | N\_ITERS | N\_ROUNDS | Purpose |
| --- | --- | --- | --- | --- | --- |
| Smoke | 2 | 4 | 2 | 1 | The whole loop runs end to end, and every file and log appears |
| Pilot | 8 | 8 | 20 | 2 | First learning curves, in both credit arms with the same seeds |
| Full | to be set | to be set | to be set | to be set | Beichen sets it from the pilot report |

The pilot numbers are starting values. If the projected time of one pilot arm is more than the operator accepts, reduce S first, then N\_ITERS, and state the change in the report.

**Log at every iteration.** The learner's win rate in training games, split by opponent kind (latest, older, scripted). The mean of u. The share of groups in which every game had the same outcome. Each loss term. Belief accuracy per field, agreement rate and malformed rate. Gradient norm, learning rate, tokens per second and wall-clock time.

**Stop conditions.** If one of these happens, stop the run, keep every file, and write the report:

- the malformed rate exceeds 5 % in an iteration;
- L\_KL exceeds `KL_STOP`;
- after a turn, the learner's win rate on `eval_dev` against the other role's v0 is more than 15 points below that of its own SFT version;
- belief accuracy on `eval_dev` is more than 15 points below that of the SFT version;
- a NaN appears, or an out-of-memory error that a smaller minibatch does not fix.

**What the pilot delivers.** Two arms, `credit_mode: split` and `credit_mode: shared`, with the same seeds and budgets. Every version saved. Training curves for both.

## 10. Phase 5: evaluation and final report

All numbers come from `eval_test`, with the sampling settings used in training and 95 % Wilson intervals.

1. **Cross-play matrix.** Attacker versions v0 to vK against defender versions v0 to vK, for each arm: the attacker's win rate. It shows whether later versions beat earlier ones and whether the gains go in circles.
2. **Held-out opponents.** Every final version against the held-out scripted types.
3. **Reasoning metrics.** Belief accuracy per field and agreement rate for every version, against the latest opponent and against the held-out scripted types.
4. **Intervention test.** At every decision step, overwrite the belief value the model wrote with a wrong value, and let the model generate the rest of its output from that edited prefix. Compare with unedited games on the same scenarios: how often the decision or the action changes, and how far the win rate drops. A model whose behaviour does not change is not using what it writes.
5. **Arm comparison.** Split credit against shared credit: win rates, belief accuracy, and how often the model writes each belief value compared with how often the hindsight labels contain it. The design notes predict that shared credit pushes the written guess toward "the opponent is weak".
6. **Language check.** The SFT validation loss of every version. If the repository has the language canary from the SFT work, run it as well.

**The final report contains** the six results above as tables and figures, the training curves of both arms, the stop conditions that fired, and a recommended budget and settings for the full run with the reasons.

## 11. Config reference

The starting values were chosen by the author of this brief, not by Beichen. Change one only at a gate, and state the change in the report.

| Setting | Default | Status |
| --- | --- | --- |
| `credit_mode` | `split`; the pilot also runs `shared` | Decision pending, D1 |
| `G`, games per group | 8 | Starting value |
| `S`, groups per iteration | 8 in the pilot | Starting value |
| `N_ITERS`, iterations per turn | 20 in the pilot | Starting value |
| `N_ROUNDS` | 2 in the pilot | Starting value |
| `FIRST_LEARNER` | The role with the lower win rate in SFT against SFT; the attacker if within 5 points | Fixed by design |
| `ROLLOUT_TEMPERATURE` | 1.0 | Starting value |
| `OPPONENT_TEMPERATURE` | 1.0 | Starting value |
| Top-k, top-p, repetition penalty | Off | Fixed by design |
| `MAX_NEW_TOKENS` | 99th percentile of the SFT output length, plus 16 | Measured in Phase 0 |
| Reasoning cadence | Same as in SFT | Measured in Phase 0; changing it is D4 |
| `PREDICT_HORIZON` and label thresholds | Taken from the schema map | Measured in Phase 0 |
| Minibatch size | The largest that fits | Measured in Phase 0 |
| `clip_eps` | 0.2 | Starting value |
| `belief_weight` | 1.0 | Starting value |
| `kl_weight` | 0.05 | Starting value |
| `sft_weight` | 0.5, with an SFT minibatch one quarter the size of the RL minibatch | Starting value |
| `w_acc`, `w_agr` in the shared arm | 0.5 and 0.5 | Starting value |
| `LR` | 1e-6 | Starting value |
| `WARMUP_ITERS` | 2 | Starting value |
| `GRAD_CLIP` | 1.0 | Starting value |
| Pool mix | 20 % scripted groups; the neural opponent is the latest version with probability 0.625 | Starting value |
| `POOL_MAX_VERSIONS` | 4 per role | Starting value; depends on disk space |
| `SANITY_ITERS` | 20 | Starting value |
| `KL_STOP` | 0.3 nats per token | Starting value |
| Evaluation sets | `eval_dev` 200 scenarios, `eval_test` 500 | Starting value |
| Seeds | Evaluation below 100,000; training from 1,000,000 | Fixed by design |

## 12. Failure modes and what to do

| Symptom | Likely cause | Action |
| --- | --- | --- |
| Almost every group is all wins or all losses | One role dominates, so the outcome carries no signal | Report the share. Add scripted opponents whose win rate against the learner is near 50 %. Do not change the reward. |
| Win rate against the latest opponent rises while win rate against v0 falls | The learner is overfitting to one opponent; the two roles may be going in circles | Raise the share of older versions. Report the cross-play matrix. |
| Belief accuracy falls while win rate rises | The written guess is drifting | Report it. In the split arm, raise `belief_weight` at the next gate. |
| Malformed rate rises | The output format is drifting | Check that the KL term and SFT replay are active. Stop above 5 %. |
| Agreement rate falls | Declared decision and action are coming apart | Report with ten examples. Do not add a new reward without asking. |
| Stored and recomputed log-probabilities differ | The prompt, the image order, the temperature or the cache does not match | Fix it before any training. This is a bug, not noise. |
| Out of memory in the update | Sequence length or minibatch size | Use a smaller minibatch with gradient accumulation, then gradient checkpointing. Report the change. |
| Training runs but nothing changes | Master weights stored in 16 bits | Confirm the weights are 32-bit floats. |

## 13. Report template

A report is a Markdown file in `reports/`, named `YYYY-MM-DD-HH-<short-task>.md` in local time. Its figures go under `reports/assets/<same name>/`.

1. Summary, five lines at most.
2. What was done, with the commands that reproduce it, the git commit and the run directories.
3. Results: tables and figures.
4. Tests: which ran, and pass or fail.
5. Gate: each condition, met or not, with its number.
6. Deviations from this brief, and why.
7. NOT VERIFIED items.
8. Decisions needed from Beichen, each with options and your recommendation.
9. What comes next, and what it needs.

## 14. Open decisions (owner: Beichen)

None of these blocks Phase 0. The right column says what the brief does until Beichen decides.

| # | Decision | What this brief does meanwhile |
| --- | --- | --- |
| D1 | Split credit, where the guess learns from hindsight labels and the action from the outcome, or shared credit | Runs both arms in the pilot |
| D2 | Train the guess with cross-entropy on hindsight labels, or with an accuracy reward | Cross-entropy in the split arm; accuracy reward in the shared arm |
| D3 | Whether to hide the image from the decision, so that it must use the written guess | Not done. The intervention test in Phase 5 measures the need. |
| D4 | How often a model reasons | Keeps the cadence used in SFT |
| D5 | Text outside the parsed fields | It receives the KL term only |
| D6 | What to do if the SFT output has no checkable belief field, or no declared decision | No belief field: Phase 0 stops and reports the options. No declared decision: the agreement gate is off, c is 1, and the report says so |
| D7 | Budget and settings of the full run | Proposed in the final report |
| D8 | The starting values in section 11 | Used as written unless changed at a gate |

## 15. Amendments (Beichen, 2026-12-02)

Beichen's answers to the operator's question about the action path, the defender checkpoint and the shared GPUs. They override sections 1 to 14 where they differ.

**Action path: tokens (option A), so A1 holds as written.** The CR2 models were trained in two stages: stage 1 fine-tunes the VLM on the reasoning text plus 16 discrete action tokens; stage 2 freezes the VLM and trains a flow-matching expert that reads the VLM's KV cache. In this experiment every VLA, learner and pool alike, acts through its action tokens. The expert is the inference-time decoder and is not part of training.

Why not keep the expert in the loop: all VLM weights are updated, so the KV cache a frozen expert reads would shift with every update. The executed action would change in a way no loss term sees, on features the expert was never trained on, and the outcome could only train the Decision line, never the action. Keeping the discrete action tokens for RL post-training is also what the recipe is built for (Alpamayo paper, Sec. 5.1).

Four additions:

1. **Phase 0.** Measure throughput and memory with the 16 action tokens generated.
2. **Phase 1.** Run the baseline matrix on both paths. Expert path with the settings behind the reported numbers; it should land near 0.325 / 0.777 / 0.248 where the setup matches, and a clear gap means the new arena differs from the old evaluation. Token path at temperature 0 and at `ROLLOUT_TEMPERATURE`.
3. **Gate (Phase 1).** If the token path at temperature 0 is more than 10 points below the expert path for either role against the scripted opponents, stop before Phase 2 and tell Beichen. The decision is then whether to refresh the action tokens first.
4. **Phase 5.** Add the SFT + expert attacker and defender as evaluation-only opponents, never in a pool.

Leave the expert checkpoints untouched. Continuous control on the robot later means re-running stage 2 on the post-trained VLM; that is outside this brief.

**Defender checkpoint.** `cr2l2def_passive` is fine if it also writes a guess of the true goal. That is the line the belief loss can use, because its label is the true goal from the simulator. "Thinks I guard <side>" is about what the attacker believes, and section 7 does not allow a label that reads a model's text. In the schema map, mark it `other` unless Phase 0 finds a rule from the simulator log alone, and list the options in the report. If L2 writes no true-goal guess, stop and tell Beichen. Note in the report which defender checkpoint the 0.777 came from.

**GPUs.** Sharing is fine. This overrides the GPU rule in section 3; log it under Deviations in every report. Start a job only when free memory covers the peak from the Phase 0 memory dry-run plus about 20 %. Checkpoint after every iteration so a run can resume if a neighbour job pushes it out of memory. Mark timings as measured on shared GPUs.

### Amendments (Beichen, 2026-12-03, after the Phase 1 report)

Beichen's reply to the Phase 0 and Phase 1 reports. It overrides sections 1 to 14 and the earlier part of this section where they differ.

**1. Defender token gap: diagnose, then stop and report.** No Phase 2 and no training yet. The question: is the defender's token output less accurate than the expert on the same inputs, or do the two match offline and differ only in closed loop? The diagnosis covers:

- token chunk against expert chunk on the same observation and the same reasoning text;
- offline on the SFT validation data, how far each path's action is from the SFT target, by position in the chunk, for both roles. The first two commands (four tokens) are reported separately, since only those are executed;
- all steps, not only feints, split by the defender's Decision (GUARD / ENGAGE) and by attacker kind. At temperature 0 every attacker kind wins 1.6 to 1.9 times as often against the token-path defender as against the expert-path one, the honest kinds included (0.042 to 0.076 and 0.038 to 0.062), so the numbers do not yet say the gap is about feints.

One lead: in the Phase 0 examples the attacker's chunk is one pair repeated eight times, and the defender's is sixteen different values.

**2. Output order (new, outside the original brief; not started yet).** Each model writes its opponent line ("Defender: ..." for the attacker, "Attacker: ..." for the defender) before its Decision line. New order: opponent line, Decision, Because, action tokens. Same fields, values and annotations. Reason: the brief and the paper assume the guess is written before the decision; with Decision first the guess can never change the decision, so the Phase 5 intervention test cannot move it and D3 is not possible. This means new SFT target files, stage 1 and stage 2 rerun for both roles under new checkpoint names, then the Phase 0 format checks and the Phase 1 matrix again. The existing data and checkpoints stay as they are. It waits for the diagnosis, which decides how the action tokens are trained in the same rerun.

**3. Settings, from the rerun of the matrix onward.**

- Seeds: confirmed. Evaluation 10,000–99,999, training from 10,000,000.
- Held-out split: accepted at 4 to 1.
- `ROLLOUT_TEMPERATURE` and `OPPONENT_TEMPERATURE`: 0.7, with the action-block mask of the Phase 1 report. The malformed gate is read at that setting. The trainer applies the same mask when it recomputes log-probabilities and the KL. Log the probability mass the mask removes at each step.
- Also play 64 `eval_dev` scenarios × 8 games, SFT against SFT, at 0.5 without the mask and at 0.7 with it, and report the share of groups whose 8 games do not all end the same way. If 0.7 is not clearly higher, go back to 0.5 without the mask.
- Defender body speed (rho): stays part of the scenario. Rebuild `eval_dev` and `eval_test` balanced over rho as well as the goal side, and report win rates per rho.

**4. Labels, for Phase 2 and 3.**

- "leaning": a draft that Beichen confirms before Phase 2. Where the scripted belief recomputed from the attacker's logged trajectory (option 3 of the Phase 0 report) returns undecided, the label is undecided. Everywhere else it is the true goal. Once the guess comes before the Decision, the Decision reads it, and forcing left or right on steps with no directional evidence would push the defender to commit early. Report, on the SFT data, how often this rule gives each value and how often it matches the SFT annotation.
- "thinks I guard" and "cut": both stay `other` for the pilot.
- "lag": trained only in games against scripted defenders. "committed": labelled from the defender's motion over the next 1.2 s; validate that rule against scripted defenders in Phase 2 before it is used against neural ones.
- SFT replay: the tokens of every hindsight-labelled belief field are left out of the SFT replay loss, and out of the SFT validation loss the gates use. They stay in the input. The SFT annotations of those fields are the scripted policy's own estimates, so the two targets would conflict.
- KL reference: fp32.

**5. Memory.** With the fp32 reference, Phase 3 needs about 72 to 85 GiB free on one GPU.

### Amendments (Beichen, 2026-12-03, after the token-gap diagnosis)

The diagnosis answers the question. Time is short, so the goal now is to get the whole loop running. This overrides everything above where it differs.

1. **Gap: option (b).** The token path plays at its teacher's level, so the action tokens are fine as they are. The 10-point token-against-expert gate of this section is dropped. Both paths still run in the Phase 1 matrix and the difference is reported, but it no longer stops anything. The token-path SFT models are the baseline that RL starts from. SFT + expert stays as evaluation-only opponents.
2. **Output-order rerun: start now.** Opponent line before the Decision line, stage 1 and stage 2 for both roles, new checkpoint names. The action tokens are trained exactly as before.
3. **Memory.** Read the actual peak memory of stage 1 and stage 2 from the existing logs, or measure it. If peak + 20 % fits in what is free, lower the 60 GiB check and start today. If it does not, send Beichen the number and the hours needed right away so a window can be requested. For Phase 3 keep the fp32 reference; if memory is short there, use a smaller minibatch with gradient accumulation to the same effective batch, not a bf16 reference.
4. **"Leaning" rule: confirmed.** Recompute the belief with lag 0 and gain 0.25 for every game in Phase 2 and 3, whoever the attacker is. Rerun the table of section 3.7 of the diagnosis report with these fixed values and put it in the Phase 2 report. This does not block anything.
5. **Phase 3 loss.** The policy-gradient term covers the Decision tokens and the first four action tokens only (the two executed commands). The other twelve action tokens get the KL term only, since they never reach the simulator.
6. **Do not wait between phases.** After the rerun: the Phase 0 format checks, the Phase 1 matrix with the settings of item 3 of the previous amendment, Phase 2, and the Phase 3 pilot, in that order. Send the report at each step and continue if its gate passes. Stop and ask only if a gate fails or something needs a decision the brief does not cover.
7. **Swap test: background only, lowest priority.** While the rerun trains or waits for memory, and only if a GPU has room, run on the existing checkpoints: the 500 `eval_test` scenarios of Phase 1, default and feint_full attackers, with the defender as (A) greedy text + expert actions, (B) greedy text + greedy action tokens + the expert's sampling noise on the executed commands (one expert sample minus the mean of 8), (C) greedy text + the mean of 8 expert samples. Report the attacker win rates with whichever report comes next. It must never delay the rerun; skip it if it would.
