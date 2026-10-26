#!/usr/bin/env bash
# bash VLA/feint_pi05/train.sh <job> <repo_id> <gpu> [steps] [extra lerobot-train flags...]
# e.g. bash VLA/feint_pi05/train.sh pi05_credited feint/pi05_train_credited 0 20000
set -euo pipefail
cd "$(dirname "$0")/../.."
JOB=$1; REPO=$2; GPU=$3; STEPS=${4:-20000}
shift $(( $# < 4 ? $# : 4 ))
BIN=~/miniconda3/envs/lerobot/bin
export CUDA_VISIBLE_DEVICES=$GPU
$BIN/lerobot-train \
  --dataset.repo_id=$REPO --dataset.root=VLA/lerobot_data/$REPO \
  --dataset.video_backend=pyav \
  --policy.type=pi05 --policy.pretrained_path=VLA/checkpoints/pi05_base_a538eb27 \
  --policy.normalization_mapping='{"ACTION":"MEAN_STD","STATE":"MEAN_STD","VISUAL":"IDENTITY"}' \
  --policy.chunk_size=10 --policy.n_action_steps=10 --policy.empty_cameras=2 \
  --policy.freeze_vision_encoder=false --policy.train_expert_only=false \
  --policy.gradient_checkpointing=true --policy.dtype=bfloat16 --policy.device=cuda \
  --policy.push_to_hub=false \
  --batch_size=32 --steps=$STEPS --save_freq=2000 --num_workers=8 --seed=1000 \
  --eval_freq=-1 --wandb.enable=false \
  --output_dir=VLA/outputs/$JOB --job_name=$JOB "$@"
