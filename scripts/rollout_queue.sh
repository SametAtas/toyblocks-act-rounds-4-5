#!/usr/bin/env bash
# Usage: rollout_queue.sh <gpu> <name:eval_file:checkpoint:seed[:action_horizon]>...   Runs 17-episode rollouts one after another.
# Same command as SERVER_RUNBOOK.md step 4, wrapped in run_on_gpu.sh. Never overwrites an existing log.
cd "$(dirname "$0")/../physical-ai26-course-project" || exit 1
here="$(cd ../new_round && pwd)"; gpu="$1"; shift
source scripts/sim_env.sh
for job in "$@"; do
  IFS=: read -r name ev ck seed hz <<<"$job"; log="logs/roll_${name}_s${seed}.txt"
  if [ -e "$log" ]; then echo "$(date '+%F %T') SKIP $log exists"; continue; fi
  echo "$(date '+%F %T') START gpu$gpu $log"
  "$here/run_on_gpu.sh" "$gpu" python scripts/rollout.py --policy_type=lerobot-act --device=cuda --enable_cameras --headless --eval_rounds=17 \
    --task="$ev" --policy_checkpoint_path="$ck" --seed="$seed" ${hz:+--policy_action_horizon="$hz"} > "$log" 2>&1
  echo "$(date '+%F %T') END exit=$? $log :: $(grep -oE 'Final success rate.*' "$log")"
done
echo "$(date '+%F %T') QUEUE DONE gpu$gpu"
