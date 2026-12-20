#!/usr/bin/env bash
# Stop the v4 collection cleanly (SIGINT, as Ctrl+C) at <target> successes or at <deadline HH:MM date string>.
cd "$(dirname "$0")/../physical-ai26-course-project" || exit 1
target="$1"; end=$(date -d "$2" +%s)
pids(){ for p in $(pgrep -u "$USER" -f "^python ../new_round/generate_v4.py .*toyblocks_v4_part"); do echo $p; done; }
while [ -n "$(pids)" ]; do
  n=$(cat logs/datagen_v4_part*.txt | grep -acE 'Data Usage\].*success')
  if [ "$n" -ge "$target" ] || [ "$(date +%s)" -ge "$end" ]; then echo "$(date '+%F %T') $n successes, sending SIGINT to: $(pids | paste -sd' ')"; kill -INT $(pids); break; fi
  sleep 20
done
for i in $(seq 1 90); do [ -z "$(pids)" ] && break; sleep 10; done
echo "$(date '+%F %T') still running: $(pids | wc -l)"
