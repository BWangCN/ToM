# selfplay: where things stand and where to read

Self-play RL post-training of the attacker and defender VLAs (Cosmos-Reason2, acting through their action tokens).
This file is a map. It decides nothing: the plan and Beichen's decisions are in `docs/selfplay_rl_brief.md`, and the
evidence is in the reports. Where this file and a report disagree, the report is right.

Last updated 2026-12-17, on branch `selfplay/mia`.

## Status

| Phase (brief section) | State |
| --- | --- |
| 0 audit (5) | Done. |
| 1 arena and baseline (6) | Done, gates pass after the output-order rerun. |
| 2 labels and records (7) | Passed, with three caveats (see report 4 below). |
| 3 trainer and sanity run (8) | With the brief's settings the gate failed for both roles. With three changed settings the attacker meets the gate and the defender improves but does not meet it. **The changed settings are not approved by Beichen yet.** |
| 4 self-play (9) | One sanity run (`sp1`: split credit, one seed, 2 rounds of 20 iterations per turn) is done. Both roles improved on the test set. The shared-credit arm of the pilot has not been run. A stop condition fired in turn 2 and the run did not stop (report 8, section 10). |
| 5 evaluation (10) | Cross-play matrix, held-out opponents and reasoning metrics are done for `sp1`. The intervention test and the arm comparison are not. |

Nothing is running. The next step waits for Beichen's answers to section 8 of report 8, and to the six decisions in section 8 of report 6, which have no written answer yet.

## Reading order

1. `docs/selfplay_rl_brief.md`. Section 15 holds three blocks of amendments that override sections 1 to 14.
2. The reports in `reports/`, in date order. All use the template of brief section 13. Later reports override earlier
   ones; the last column says what still holds.

| # | Report | What it found | Still holds? |
| --- | --- | --- | --- |
| 1 | `2026-12-02-18-selfplay-phase-0.md` | Audit. Temperature 1.0 breaks the output format; the defender writes no true-goal guess; Decision was written before the belief line. | The order was fixed by the rerun (report 4). Temperature settled at 0.5 (report 4). |
| 2 | `2026-12-03-03-selfplay-phase-1.md` | Arena and baseline matrix. The defender played 10 to 15 points worse through tokens than through the expert, which triggered a gate. | That gate was dropped (brief section 15, third block). Numbers replaced by report 4. |
| 3 | `2026-12-03-14-selfplay-token-gap.md` | The token output is not less accurate than the expert; the gap exists only in closed loop. | Yes. |
| 4 | `2026-12-03-23-selfplay-phase-1-2-rerun.md` | New SFT checkpoints with the opponent line before the Decision line. Phase 1 gates pass. Rollout at temperature 0.5 without the mask. Phase 2 passes with caveats: motion rules for model defenders are off, `lag` is at chance. | Yes. These are the baseline checkpoints and settings. |
| 5 | `2026-12-04-02-selfplay-phase-3-sanity.md` | Sanity runs with the brief's settings: both roles got worse. | The numbers hold. The cause is in report 6. |
| 6 | `2026-12-15-15-selfplay-phase-3-step-limit.md` | Cause: too many optimizer steps per iteration. With a limit of 8 steps and 256 games per iteration both roles improve over 60 iterations. | Yes. Its section 8 holds six decisions that are still open in writing. |
| 7 | `2026-12-17-14-selfplay-sp1-turn-1-attacker.md` to `…-turn-4-defender.md` | One report per turn of the self-play run `sp1`, on the dev set. Written after the run. | The numbers hold. Report 8 has the test set; where they differ on a turn (turn 3 looked flat on the dev set), report 8 is right. |
| 8 | `2026-12-17-16-selfplay-sp1-self-play.md` | The whole run on 500 test games: later versions of both roles beat earlier ones against every opponent version, and the gains hold against held-out scripted opponents. | Current. Section 7 lists what is not verified, section 8 the open decisions, section 10 the malformed stop. |

Each report has a folder of tables and figures under `reports/assets/<report name>/`.

## Where the code differs from the brief

The brief was not edited for these. They are off by default in the trainer and are switched on by
`configs/selfplay/steps8.yaml`. Report 6 gives the evidence, and its section 8 asks Beichen to accept or reject each.

| Setting | Brief | Tested |
| --- | --- | --- |
| `train.max_optimizer_steps` | no limit; batch of 16 records, so 50 to 200 steps per iteration | at most 8 steps per iteration; the records of an iteration are spread over them |
| games per iteration (`--S`, `--G`) | 8 scenarios × 8 games | 32 scenarios × 8 games |
| `train.belief_skip_fields` | every labelled field is trained | `[lag]` is left out of the attacker's belief loss and still reported |

`train.shuffle_outcomes` exists only for the control run of report 6 (game outcomes shuffled before the credit is computed).

Two things follow from earlier reports and matter for self-play:

- Against a model defender the attacker gets no belief labels, because the motion rules failed validation in Phase 2.
  In self-play its belief loss acts only in the groups that play a scripted defender (decision 6 of report 6).
- Every result of report 6 is from one seed per run.

## Layout

| Path | What it is |
| --- | --- |
| `config.py`, `gpu.py`, `stats.py`, `scenarios.py` | Config loading and run directories, the shared-GPU rule, Wilson intervals, scenario sets. |
| `vla.py`, `grammar.py` | A VLA acting through its tokens; the output grammar as a parser. |
| `arena.py` | N games in parallel between any attacker and any defender (model or scripted). |
| `hindsight.py`, `agreement.py`, `records.py` | Belief labels from simulator logs, the Decision-against-motion rule, rollout records. |
| `losses.py`, `trainer.py`, `train.py` | Loss terms as pure functions, one training iteration, and the Phase 3 entry point (one role against one fixed opponent). |
| `rounds.py` | Phase 4 entry point: turns and rounds, opponent pool, one process per turn, `--resume`. |
| `baseline.py`, `baseline_report.py`, `compare_runs.py`, `diversity.py` | Phase 1 matrix, its tables, the determinism check, the outcome-diversity test. |
| `sft_order.py`, `sft_rerun.sh`, `rerun_pipeline.sh`, `phase1.sh` | The output-order rerun of the SFT models and the job lanes used for it. |
| `audit/` | One script per check of Phases 0, 2 and 3. `audit/checkpoint_test.py` compares the SFT model with a trained checkpoint on `eval_test_v2`. `audit/pool_test.py` plays all versions of a self-play run on the test set, and `audit/pool_report.py` makes the tables and the figure from it. |
| `status.py` | The status page of a self-play run (`reports/selfplay-sp1-status.md`), from the run's metrics. |
| `diagnose/` | The token-against-expert diagnosis of report 3. |
| `eval/` | The scenario sets. Use `eval_dev_v2.json` and `eval_test_v2.json`; the files without `_v2` are the earlier sets, not balanced over rho. |
| `../configs/selfplay/` | `base.yaml`, then `rerun.yaml` on top (baseline settings since report 4), then `steps8.yaml` (settings of report 6). `opponents.yaml` lists the scripted policies, `schema_map.yaml` the belief fields and their label rules. |
| `../tests/selfplay/` | Unit tests that need no GPU. |

Every module starts with a docstring that says what it does and how to run it. New code only: nothing under `VLA/`
was changed.

## Commands

Python is `~/miniconda3/envs/cosmos/bin/python`, run from the repository root.

```bash
# unit tests, CPU only (41 pass at this commit)
python -m pytest tests/selfplay -q

# Phase 3, the runs of report 6 (one GPU, about 95 GiB reserved, 14 to 17 minutes per iteration)
python -m selfplay.train --config configs/selfplay/steps8.yaml --role attacker --opponent scripted:l2_bait \
    --name <run> --arm split --S 32 --G 8 --iters 60 --eval-every 5
python -m selfplay.train --config configs/selfplay/steps8.yaml --role defender --opponent scripted:feint_full \
    --name <run> --arm split --S 32 --G 8 --iters 60 --eval-every 5

# SFT model against a trained checkpoint on the 500 test games
python -m selfplay.audit.checkpoint_test --gpu 0 --out <json> --job attacker:l2_bait:<run name>

# Phase 4, the run sp1 of report 8 (about 28 hours on one GPU), then all its versions on the test set (2 hours)
python -m selfplay.rounds --config configs/selfplay/steps8.yaml --name sp1 --rounds 2 --iters 20 --first attacker \
    --S 32 --G 8 --eval-every 5 --seed 0
python -m selfplay.audit.pool_test --gpu <index> --run sp1 --out <jsonl>
```

See each module's docstring for the remaining options. The GPUs are shared: `gpu.py` takes a GPU only when its free
memory covers the job's peak plus a margin, and long runs should be started detached so they outlive the shell.

## What is not in the repository

Checkpoints, datasets and run outputs are on the lab server under `/srv/shared/mkim229/ToM/selfplay/`:

| Path | Content |
| --- | --- |
| `ckpt/cr2bf_att_stage1/final`, `ckpt/cr2bf_l2def_stage1/final` | The SFT models that RL starts from (v0 of each pool). `stage2` holds the flow-matching experts, used for evaluation only. |
| `sft_bf/` | The SFT data in the new output order. |
| `runs/test-att-s32-lr1e6/`, `runs/test-def-s32-lr1e6/` | The 60-iteration runs of report 6: `metrics.jsonl`, `log.txt`, `last.pt` (iteration 60, 32-bit), `final_bf16.pt`, `final_it30_bf16.pt`. The defender's folder also has `eval_test_v2.json`. |
| `runs/test-att-shuffle/`, `runs/test-att-s32-lr3e6/`, `runs/test-att-steps8-lag/`, `runs/test-att-steps8-nolag/` | The other test runs of report 6. Config, log and metrics only; their weights were deleted on 2026-12-15. |
| `runs/sp1/` | The self-play run of report 8: `metrics.jsonl`, `log.txt`, `pool/` (v0, v1, v2 of both roles, 16-bit), the two learner checkpoints, and `test/pool_test.jsonl` (the test-set evaluation). `runs/sp1_sup/` holds the supervisor script it ran under. |
| `runs/` (other folders) | The runs named in each report. |

A learner checkpoint is 25 GiB, so check the free space before a training run.
