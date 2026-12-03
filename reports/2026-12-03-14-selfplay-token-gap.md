# Self-play RL: diagnosis of the defender's token-path gap

2026-12-03, 14:00 EST · branch `selfplay/mia` · brief: `docs/selfplay_rl_brief.md`, section 15 (amendments of 2026-12-03, added to the repository copy in this commit)

Run directories are under `/srv/shared/mkim229/ToM/selfplay/runs/`. Nothing was trained, Phase 2 was not started, and no existing file was changed. Timings were measured on shared GPUs.

## 1. Summary

- **The defender's token output is not less accurate than the expert on the same inputs. It is more accurate.** On SFT validation steps, with the same observation and the same reasoning text, the two executed commands are 0.124 from the SFT target on the token path and 0.208 on the expert path (fractions of top speed). As each path actually runs, it is 0.255 against 0.313. The attacker shows the same pattern.
- **On the states of real games the two paths give the same command.** With the same text, token and expert differ by 0.17–0.18 on the first command, about what two expert samples differ from each other (0.14–0.15). No attacker kind and no Decision stands out.
- **So the gap exists only in closed loop.** The step-level measurements do not explain 10 to 15 points of win rate.
- **Added after the first version of this report (section 3.9): a closed-loop swap test splits the gap into two parts that add up.** Against the default attacker, replacing the token decoder by the expert on the same text lowers the attacker's win rate by 10 points, and sampling the text as the expert path does lowers it by another 6. Random noise on the token commands does nothing. Why the expert's commands play better although they are further from the SFT targets is still open.
- A different reading of the Phase 1 numbers: the token-path defender plays at about its teacher's level, and the expert-path defender plays well above its teacher (attacker win rate against the default attacker: teacher 0.266, token 0.310, expert 0.172). The question may be why the expert path beats the teacher, not why the tokens are bad.
- Your lead is confirmed but does not explain the gap: the token path flattens chunks (66 % of the attacker's chunks are one pair repeated, against 18 % of its targets), yet the first two commands, the only ones executed, are the most accurate part of the chunk.

## 2. What was done

| Part | What | Command | Run directory |
| --- | --- | --- | --- |
| A | SFT validation steps (1,500 per role): token chunk and expert chunk against the SFT target and against each other, under the SFT text, the model's own greedy text, and the expert's own sampled text | `python -m selfplay.diagnose.offline --role {attacker,defender} --n 1500` | `20261203-135638-diagnose-offline` (attacker), `20261203-135212-diagnose-offline` (defender) |
| B | States of real games: the Phase 1 games of 6 attacker kinds against the SFT defender replayed (60 games per kind, from the token-path run and from the expert-path run; 10,671 decision steps); at each step both paths on the same observation and text | `python -m selfplay.diagnose.states --games 60` | `20261203-135911-diagnose-states` |
| C | The defender's behaviour in all 3,000 Phase 1 games per path (CPU) | `python -m selfplay.diagnose.games --out <assets>` | reads `p1-*-eval_test` |
| D | Draft label rule for "leaning" on the SFT data (CPU) | `python -m selfplay.audit.lean_rule` | `20261203-135335-lean-rule` |
| Tables | | `python -m selfplay.diagnose.report --out <assets> --offline-attacker … --offline-defender … --states …` | `reports/assets/2026-12-03-14-selfplay-token-gap/` |

How "the same reasoning text" is enforced: a prefix is the prompt plus a reasoning text up to `<|cot_end|>`. The token path (stage-1 checkpoint) continues it greedily with the 16 action tokens. The expert path (stage-2 checkpoint, identical VLM weights) is given the same prefix, so its VLM only adds `<|traj_future_start|>` and the expert decodes from the same cache. The expert is sampled 4 times per step in part A (twice for its own sampled text) and twice in part B. All distances are Euclidean, per command, in fractions of top speed.

In part B there is no SFT target. The reference is the command the defender's teacher (the scripted L2 passive rule) gives at that state when run in shadow on the same game, without its command noise.

## 3. Results

### 3.1 Offline: distance to the SFT target by position in the chunk

![Distance to the SFT target by chunk position](assets/2026-12-03-14-selfplay-token-gap/error_by_position.png)

Defender, 1,500 validation steps:

| Prediction | cmd 1 | cmd 2 | cmd 3 | cmd 4 | cmd 5 | cmd 6 | cmd 7 | cmd 8 | **cmd 1–2 (executed)** | cmd 3–8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Token, SFT text | 0.085 | 0.162 | 0.221 | 0.284 | 0.346 | 0.379 | 0.440 | 0.490 | **0.124** | 0.360 |
| Expert, SFT text | 0.197 | 0.219 | 0.240 | 0.278 | 0.305 | 0.348 | 0.395 | 0.438 | **0.208** | 0.334 |
| Token, own greedy text (as run at temperature 0) | 0.244 | 0.265 | 0.299 | 0.338 | 0.390 | 0.430 | 0.480 | 0.523 | **0.255** | 0.410 |
| Expert, that same greedy text | 0.305 | 0.306 | 0.311 | 0.335 | 0.353 | 0.391 | 0.440 | 0.479 | **0.305** | 0.385 |
| Expert, own sampled text (as run) | 0.315 | 0.310 | 0.314 | 0.342 | 0.354 | 0.395 | 0.439 | 0.473 | **0.313** | 0.386 |

Attacker, 1,500 validation steps:

| Prediction | cmd 1 | cmd 2 | cmd 3 | cmd 4 | cmd 5 | cmd 6 | cmd 7 | cmd 8 | **cmd 1–2 (executed)** | cmd 3–8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Token, SFT text | 0.127 | 0.157 | 0.202 | 0.253 | 0.302 | 0.346 | 0.383 | 0.410 | **0.142** | 0.316 |
| Expert, SFT text | 0.250 | 0.249 | 0.281 | 0.328 | 0.362 | 0.388 | 0.420 | 0.434 | **0.250** | 0.369 |
| Token, own greedy text (as run at temperature 0) | 0.216 | 0.254 | 0.297 | 0.337 | 0.377 | 0.413 | 0.442 | 0.462 | **0.235** | 0.388 |
| Expert, that same greedy text | 0.311 | 0.326 | 0.360 | 0.380 | 0.415 | 0.428 | 0.446 | 0.460 | **0.319** | 0.415 |
| Expert, own sampled text (as run) | 0.309 | 0.328 | 0.357 | 0.390 | 0.416 | 0.432 | 0.444 | 0.459 | **0.318** | 0.416 |

Readings:

- On the two executed commands the token path is closer to the target than the expert in every row, for both roles. The median is further apart still: defender as run, 0.101 for tokens against 0.176 for the expert; the 90th percentiles are close (0.710 against 0.754).
- The expert overtakes the token path only late in the defender's chunk (from command 4 or 5), which is never executed.
- The text matters more than the decoder: moving from the SFT text to the model's own text adds 0.10 to 0.13 to either path. The defender's greedy Decision equals the SFT Decision on 90 % of steps, the attacker's on 79 %.
- Direction and speed of the first command (defender, as run): mean angle error 16.5° for tokens and 20.8° for the expert; mean speed within 0.015 of the target on both.

By the SFT Decision, executed commands, mean distance to the target:

| Role | Decision | Steps | Token, SFT text | Expert, SFT text | Token, as run | Expert, as run |
| --- | --- | --- | --- | --- | --- | --- |
| Defender | GUARD | 1,019 | 0.111 | 0.162 | 0.234 | 0.261 |
| Defender | ENGAGE | 481 | 0.149 | 0.263 | 0.298 | 0.385 |
| Attacker | HONEST | 765 | 0.078 | 0.126 | 0.121 | 0.171 |
| Attacker | CUT | 275 | 0.211 | 0.287 | 0.378 | 0.433 |
| Attacker | JAB | 222 | 0.311 | 0.477 | 0.457 | 0.535 |
| Attacker | WITHHOLD | 129 | 0.105 | 0.242 | 0.209 | 0.356 |
| Attacker | MISDIRECT | 100 | 0.089 | 0.169 | 0.221 | 0.268 |

### 3.2 Token chunk against expert chunk, same observation and same text

| Role | Text | cmd 1 | cmd 2 | cmd 4 | cmd 8 |
| --- | --- | --- | --- | --- | --- |
| Defender | SFT text | 0.188 | 0.206 | 0.278 | 0.469 |
| Defender | Own greedy text | 0.183 | 0.203 | 0.277 | 0.491 |
| Defender | Two expert samples against each other | 0.183 | 0.196 | 0.250 | 0.393 |
| Attacker | SFT text | 0.240 | 0.237 | 0.296 | 0.418 |
| Attacker | Own greedy text | 0.233 | 0.237 | 0.291 | 0.434 |
| Attacker | Two expert samples against each other | 0.267 | 0.268 | 0.317 | 0.375 |

On the executed commands the token chunk is as far from an expert sample as a second expert sample is. The paths separate only toward the end of the chunk.

### 3.3 The shape of the chunks (your lead)

| Role | Chunk | One pair repeated 8 times | Mean largest bin change inside the chunk (of 256) |
| --- | --- | --- | --- |
| Attacker | SFT target | 17.8 % | 49.6 |
| Attacker | Token path, as run | 66.3 % | 6.0 |
| Defender | SFT target | 2.5 % | 86.5 |
| Defender | Token path, as run | 8.0 % | 54.2 |

The lead holds: the attacker's token chunks are mostly one repeated pair although only 18 % of its targets are, and the defender's targets change about twice as much inside a chunk as the attacker's. The token path under-predicts that change in both roles, which is why its error grows faster along the chunk (exact token match falls from 11–18 % on the first pair to 5 % on the last for the defender). It does not touch the executed commands.

### 3.4 On the states of real games, all steps (defender)

10,671 decision steps from 720 replayed games. "Token vs expert" uses the same observation and the same greedy text. Full tables, also by third of the game and by distance: `reports/assets/2026-12-03-14-selfplay-token-gap/diagnosis_tables.md`.

| States from | Group | Steps | Token vs expert, cmd 1 | Expert vs expert, cmd 1 | Token vs teacher | Expert vs teacher |
| --- | --- | --- | --- | --- | --- | --- |
| Token games | default | 1,072 | 0.183 | 0.150 | 0.693 | 0.694 |
| Token games | feint_full | 1,051 | 0.183 | 0.152 | 0.686 | 0.697 |
| Token games | far_only | 943 | 0.162 | 0.136 | 0.702 | 0.700 |
| Token games | near_only | 986 | 0.186 | 0.161 | 0.645 | 0.660 |
| Token games | honest_only | 784 | 0.166 | 0.152 | 0.700 | 0.705 |
| Token games | honest_sprint | 766 | 0.176 | 0.155 | 0.725 | 0.729 |
| Token games | GUARD | 3,863 | 0.145 | 0.112 | 0.824 | 0.819 |
| Token games | ENGAGE | 1,739 | 0.246 | 0.236 | 0.393 | 0.423 |
| Token games | all | 5,602 | 0.177 | 0.151 | 0.690 | 0.696 |
| Expert games | GUARD | 3,433 | 0.144 | 0.111 | 0.799 | 0.798 |
| Expert games | ENGAGE | 1,636 | 0.222 | 0.215 | 0.359 | 0.400 |
| Expert games | all | 5,069 | 0.169 | 0.144 | 0.657 | 0.670 |

Readings:

- By attacker kind and by Decision, the token path and the expert path give nearly the same first command, on the token path's own states and on the expert path's states alike. Honest kinds look like feinting kinds.
- Both paths are equally far from the shadow teacher (0.690 against 0.696 on token games). **The teacher reference is weak in GUARD**: the distance is about 0.8 for both paths, because the rule's guard point depends on parameters the model cannot see (guard depth, reaction lag, gain) and the model picks its own. I would read the teacher columns only in ENGAGE.
- One difference in ENGAGE: the share of the command that points straight at the attacker is 0.93 for tokens, 0.84–0.85 for the expert and 0.80–0.84 for the teacher. The token path chases more directly; the expert and the teacher aim further ahead. This is a lead, not a finding.
- In ENGAGE the model's Decision equals the teacher's on 78 % of steps in token games and 87 % in expert games (69 % in token games the attacker went on to win).

### 3.5 The defender's behaviour over whole games (3,000 games per path, all attacker kinds)

| Path | Attacker win | Decision steps | Decision changes per step | "Leaning" changes per step | Mean turn of the command between steps | Share of steps in ENGAGE | Distance at first ENGAGE | Commanded speed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Expert | 0.121 | 14.1 | 0.126 | 0.194 | 22.5° | 0.318 | 0.261 | 0.919 |
| Token, temperature 0 | 0.217 | 16.6 | 0.094 | 0.140 | 20.6° | 0.307 | 0.268 | 0.914 |
| Token, temperature 0.5 | 0.205 | 14.8 | 0.125 | 0.180 | 19.2° | 0.315 | 0.261 | 0.938 |
| Token, temperature 0.7 | 0.217 | 15.1 | 0.136 | 0.203 | 22.7° | 0.310 | 0.260 | 0.929 |

- At temperature 0 the token defender changes its Decision and its "leaning" value less often than the expert-path defender, and games it wins take longer (14.8 against 12.9 decision steps). At 0.5 and 0.7 those numbers match the expert path, and the win rate does not improve. So greedy text is not the cause.
- When to engage, how much time in ENGAGE and how fast it moves are the same on all paths.

### 3.6 The token path plays at the teacher's level; the expert path plays above it

Attacker win rate on `eval_test` (500 scenarios, Phase 1 runs), with the scripted teacher of each SFT model in the same seat:

| Seat | Opponent | Scripted teacher | SFT, token path, T 0 | SFT, expert path |
| --- | --- | --- | --- | --- |
| Defender (teacher: L2 passive) | default | 0.266 | 0.310 | 0.172 |
| Defender | feint_full | 0.246 | 0.336 | 0.188 |
| Defender | far_only | 0.218 | 0.246 | 0.146 |
| Defender | near_only | 0.226 | 0.270 | 0.140 |
| Defender | honest_only | 0.072 | 0.076 | 0.042 |
| Defender | honest_sprint | 0.074 | 0.062 | 0.038 |
| Attacker (teacher: default) | L1 | 0.300 | 0.300 | 0.336 |
| Attacker | L2 passive | 0.266 | 0.278 | 0.306 |

Against honest attackers the token-path defender equals its teacher; against feinting attackers it is 3 to 9 points worse; the expert-path defender is 3 to 9 points better than the teacher everywhere. The attacker shows the same order with smaller steps. The README already noted that the expert-path student beats its teacher and guessed the reason is that the student sees the current frame while the rule sees a delayed one. The token path, which follows the SFT targets more closely, may simply inherit more of the teacher's behaviour. I have not tested this.

### 3.7 Draft label rule for "leaning" (item 4 of your reply)

Rule: where the scripted belief is undecided (|belief| below 0.15, the threshold the SFT text uses) the label is "undecided"; elsewhere it is the true goal. On the SFT training data, 131,800 steps of 3,800 episodes (validation data within 1 point):

| | Share |
| --- | --- |
| Label "left" | 39.6 % |
| Label "right" | 39.8 % |
| Label "undecided" | 20.7 % |
| **Label equals the SFT annotation** | **73.1 %** |
| Differs (the annotation names the decoy side) | 26.9 % |

| Split | Match | Label is "undecided" |
| --- | --- | --- |
| First third of the game | 72.8 % | 35.9 % |
| Middle third | 69.1 % | 12.8 % |
| Last third | 77.5 % | 12.6 % |
| Feint episodes | 71.6 % | 20.8 % |
| Honest-control episodes | 82.1 % | 19.8 % |
| Decision GUARD | 73.4 % | 22.9 % |
| Decision ENGAGE | 72.4 % | 16.1 % |
| Teacher gain g = 0.1 | 79.2 % | 34.7 % |
| Teacher gain g = 0.8 | 69.2 % | 12.5 % |

One thing the rule leaves open: the scripted belief depends on the rule's own parameters. With gain 0.1 it is undecided on 35 % of steps and with gain 0.8 on 13 %. In the SFT data the belief is the teacher's, with that episode's reaction lag and gain. Against a neural attacker there is no such episode parameter, so the recomputation needs a fixed (lag, gain) choice (section 8, D-3).

### 3.8 Training time per role (your question in item 2)

From the logs of the existing runs, 3 epochs each, one shared H200:

| Role | Training steps (examples) | Stage 1 | Stage 2 | Source |
| --- | --- | --- | --- | --- |
| Attacker | 50,369 | 1 h 11 min | 23 min | `VLA/outputs/cr2_stage1_credited.log`, `cr2_stage2_credited.log` |
| Defender, L2 passive | 131,800 | 6 h 41 min | 1 h 33 min | `VLA/outputs/l2def/passive/stage1.log`, `stage2.log` |
| Defender, L1 (for comparison) | 132,192 | 3 h 08 min | 1 h 31 min | `VLA/outputs/cr2def_stage1_all.log`, `cr2def_stage2_all.log` |

The L2 defender's stage 1 ran at half the speed of the L1 defender's on the same amount of data, so a neighbour's job was probably sharing the GPU; expect 3 to 7 hours. Building the new target files and token caches took about one minute per role last time. The existing pipeline asked for 60 GiB free before starting a stage.

### 3.9 Closed-loop swap test (added 2026-12-03, 15:00)

The operator approved the test proposed under D-1 (a) after the first version of this report. One component of the defender's action path is exchanged at a time and the 500 `eval_test` games are played again. Text "greedy" is the argmax text; "sampled" is temperature 0.6 with top-p 0.98, as on the expert path. The action is decoded from that same text by greedy tokens or by the expert. Command: `python -m selfplay.diagnose.swap --text {greedy,sampled} --action {token,expert} [--noise 0.085]`.

Attacker win rate [95 % Wilson], 500 games each:

| Text | Action | vs default attacker | vs honest_only attacker | Run directory |
| --- | --- | --- | --- | --- |
| greedy | token (control: the Phase 1 token path at T 0, 0.310 / 0.076) | 0.302 [0.263, 0.344] | 0.076 [0.056, 0.103] | `20261203-144002-swap` |
| sampled | token | 0.242 [0.207, 0.281] | 0.084 [0.063, 0.112] | `20261203-144913-swap` |
| greedy | expert | 0.202 [0.169, 0.239] | 0.054 [0.037, 0.077] | `20261203-144947-swap` |
| sampled | expert (control: the Phase 1 expert path, 0.172 / 0.042) | 0.142 [0.114, 0.175] | 0.058 [0.041, 0.082] | `20261203-144132-swap` |
| greedy | token + noise 0.085 | 0.324 [0.284, 0.366] | 0.074 [0.054, 0.100] | `20261203-145816-swap` |

Against the default attacker, in points of attacker win rate:

| | Token action | Expert action | Effect of the decoder |
| --- | --- | --- | --- |
| Greedy text | 30.2 | 20.2 | −10.0 |
| Sampled text | 24.2 | 14.2 | −10.0 |
| Effect of sampling the text | −6.0 | −6.0 | |

Readings:

- Both controls land on their Phase 1 numbers, so the harness plays the same game.
- **The two effects add up exactly: 10 points from the decoder and 6 from sampling the text**, which together are the 16-point difference between the two controls. Against the honest_only attacker the decoder is worth about 2.5 points and the text nothing; the intervals there overlap, so that part is weak.
- **The decoder effect is not randomness.** Gaussian noise of the expert's sample spread on the executed commands (0.085 per component, one draw per decision step) leaves the token path where it was (0.324 against 0.302).
- So the expert's commands are systematically different in a way that wins games, although they are further from the SFT targets (3.1). Together with 3.6 this says the expert path departs from the teacher in a useful direction and the token path does not. The one systematic difference measured so far is in ENGAGE, where the expert aims less directly at the attacker than the tokens do (3.4).
- The text effect was not visible in Phase 1, where the token path at temperature 0.5 and 0.7 also sampled its action tokens. Here only the text is sampled and the action tokens stay greedy.

Not covered: the attacker role, the other attacker kinds, and more than one seed per setting.

## 4. Tests

- `python -m pytest tests/selfplay -q`: 21 passed (3 new: the clipping equals the executed command, distance averaging over expert samples, per-game change counts).
- The existing suite `VLA/tests` was not rerun; no existing file changed since the Phase 1 run (24 + 9 passed).

Checks inside the runs:

- After `<|cot_end|>` the next token is `<|traj_future_start|>` with probability at least 0.983 (defender) and 0.966 (attacker) on every validation step, so the expert's top-p 0.98 sampling almost always has a single choice there.
- Replaying the recorded games reproduces every outcome; trajectories agree within 0.02 arena units (the recorded commands are rounded to 5 decimals).
- On the token games' states the regenerated greedy command is within 0.02 of the executed one on 74 % of steps (median difference 0.000006, mean 0.039). The rest differ because greedy decoding picks another token when the batch composition changes the logits in the last digits. Greedy action tokens are that close to ties.

## 5. Gate

There is no gate for this task. Your question, answered:

| Question | Answer | Evidence |
| --- | --- | --- |
| Is the defender's token output less accurate than the expert on the same inputs? | No. It is closer to the SFT target on the executed commands in every condition | 3.1 |
| Do the two match offline and differ only in closed loop? | Yes. Offline and on game states they agree to within the expert's own sampling spread; the win rates differ | 3.2, 3.4 |
| Is the gap about feints? | Not shown. Honest kinds lose in the same proportion, and no Decision or attacker kind separates the paths step by step | 3.4, 3.6 |

## 6. Deviations

- **Shared GPUs** (section 15). Each job started only on a GPU with its expected peak plus 20 % free; peak use was 13.5 GiB.
- **The closed-loop swap test (3.9) was run without waiting for your answer to D-1**, on the operator's instruction. It uses the existing checkpoints and trains nothing.
- **Part B uses 60 of the 500 games per attacker kind and path**, not all of them, to keep the run short.
- **The teacher reference in part B is my construction** (the rule run in shadow); it is not in your list and is unreliable in GUARD, as 3.4 says.
- **Not started, as instructed**: the output-order rerun, the settings of item 3 (temperature 0.7 with mask, 64 × 8 diversity test, evaluation sets balanced over rho), and Phase 2. `configs/selfplay/base.yaml` and the schema map are unchanged.

## 7. NOT VERIFIED

- **Why the expert's commands play better.** The swap test (3.9) locates 10 of the 16 points in the decoder and 6 in the text sampling, and rules out plain noise, but it does not say what the expert does differently.
- Why sampled text helps the defender by 6 points.
- Whether the token path's more direct chase in ENGAGE (3.4) costs captures.
- Whether "token path at teacher level" (3.6) is causal or a coincidence of the numbers.
- The step-level comparison for the attacker on game states (part B covers the defender only; the attacker passed the gate).
- Whether token errors persist over consecutive steps of a game more than expert errors do. The expert redraws its noise at every step; a deterministic decoder repeats the same error on nearly the same observation. This would not show in any per-step average.
- The "leaning" rule on games against a neural attacker.

## 8. Decisions needed from Beichen

**D-1. What to do about the gap, given that token accuracy is not the cause.** More stage-1 training aimed at the action tokens is unlikely to close it: they are already closer to the targets than the expert.

- (a) Run the closed-loop swap test before the rerun: 500 games per setting against the default and the honest_only attacker, about 15 minutes each, with (i) expert-style sampled text and greedy action tokens, (ii) greedy text and expert actions, (iii) greedy tokens plus noise of the expert's size on the executed commands. This says whether the text, the decoder, or the randomness carries the difference.
- (b) Go ahead with the output-order rerun unchanged and treat the token-path level as the baseline that RL starts from.
- (c) Change how the action tokens are trained in the rerun (for example only the executed commands, or a different target).

Recommendation when this report was first written: (a) first.

**Update: (a) is done (3.9).** The decoder carries 10 points and the text sampling 6; noise carries none. What this means for the rerun:

- More stage-1 training toward the same targets would not help: the tokens already match them better than the expert does, and matching them gives teacher-level play.
- The text effect is free to keep: sample the reasoning text and decode the action tokens greedily. With your setting of temperature 0.7 plus the mask the text is already sampled; whether the action tokens should then be greedy is a new choice, and it changes what the trainer's log-probabilities mean for those tokens.
- The decoder effect needs a decision: (b) accept the token path's level as the RL starting point, since RL optimises the outcome and can move the tokens away from the teacher by itself; or (c) retrain the action tokens on targets that carry what the expert learned, for example the expert's own chunks on the SFT observations.

Recommendation: (b), with the swap numbers as the reference for how much the tokens can gain. (c) makes the tokens imitate a second model and delays the rerun, and what RL should fix is exactly this kind of gap between imitation and winning.

**D-2. Confirm the "leaning" rule** with the numbers in 3.7 (73.1 % agreement with the SFT annotation; 20.7 % undecided).

**D-3. Parameters for recomputing the scripted belief** against a neural attacker.

- Lag 0 and one fixed gain. Gain 0.25 gives 21 % undecided on the SFT data, the closest single value to the overall share.
- The scenario's drawn (lag, gain), as in the SFT data. The defender cannot see them, so the same trajectory would get different labels in different scenarios.

Recommendation: lag 0 and gain 0.25.

**D-4. GPU memory for Phase 3.** `bridge_server.py` is no longer running. Free memory is now 28, 50 and 56 GiB on the three GPUs; another user's job holds 70 to 112 GiB on each. The 72 to 85 GiB needed with an fp32 reference are not available on any GPU today. Options: arrange a window with that user, or minibatch 8 with a bf16 reference (about 62 GiB).

## 9. What comes next

Waiting for D-1 (now a choice between (b) and (c)). Then, in order: the output-order rerun (new SFT targets, stage 1 and 2 for both roles, about 2 hours for the attacker and 5 to 9 hours for the defender), the Phase 0 format checks and the Phase 1 matrix again with the settings of item 3, and Phase 2 once D-2 and D-3 are settled.
