#!/usr/bin/env bash
# Collect one part of toyblocks_v4 on GPU 1 (one env, local only). Usage: collect_v4.sh <part number> <attempts>
cd "$(dirname "$0")/../physical-ai26-course-project" || exit 1
k="$1"; n="$2"; name="toyblocks_v4_part$k"; log="logs/datagen_v4_part$k.txt"
[ -e "$log" ] || [ -e "datasets/Group2-ToyBlocksCollection/$name" ] && { echo "part $k already exists"; exit 1; }
source scripts/sim_env.sh; export PYTHONUNBUFFERED=1
{ echo "start $(date '+%F %T') seed $((1000+k)) attempts $n"
  ../new_round/run_on_gpu.sh 1 python ../new_round/generate_v4.py --task Group2-ToyBlocksCollection-v4 --num_demos "$n" --num_envs 1 --seed $((1000+k)) \
    --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
    --dataset_file "./datasets/tmp_v4_part$k.hdf5" --lerobot_dataset_repo_id "Group2-ToyBlocksCollection/$name"
  echo "exit $? $(date '+%F %T')"; } > "$log" 2>&1
