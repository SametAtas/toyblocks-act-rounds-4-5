#!/usr/bin/env bash
# Train one round 5 model with the act_v3 settings (checkpoints/act_v3/train_config.json) on one GPU. Local only.
# Usage: train_r5.sh <gpu> <job name> <dataset name> <smoke|real> [extra lerobot-train flags]
cd "$(dirname "$0")/../physical-ai26-course-project" || exit 1
gpu="$1"; job="$2"; ds="$3"; mode="$4"; shift 4; extra=("$@")
[ "$mode" = smoke ] && { job="smoke_$job"; extra+=(--steps=20 --save_freq=20); }
log="logs/train_$job.txt"
if [ -e "$log" ] || [ -e "outputs/train/$job" ] || pgrep -f "job_name=$job( |$)" >/dev/null; then echo "$job already started"; exit 1; fi
source .venv/bin/activate; export HF_HUB_OFFLINE=1
{ ../new_round/run_on_gpu.sh "$gpu" lerobot-train --config_path=checkpoints/act_v3/train_config.json \
    --dataset.repo_id="Group2-ToyBlocksCollection/$ds" --dataset.root="datasets/Group2-ToyBlocksCollection/$ds" \
    --output_dir="outputs/train/$job" --job_name="$job" --policy.push_to_hub=false "${extra[@]}"
  echo "exit $?"; } > "$log" 2>&1
