#!/usr/bin/env bash
# Collection counts read from logs/datagen_v4_part*.txt
cd "$(dirname "$0")/../physical-ai26-course-project" || exit 1
s=0; f=0; for l in logs/datagen_v4_part*.txt; do a=$(grep -acE 'Data Usage\].*success' $l); b=$(grep -acE 'Data Usage\].*fail' $l); s=$((s+a)); f=$((f+b)); echo "$(basename $l) ok $a fail $b $(grep -aE '^exit' $l) $(grep -aE 'Traceback|\[ERROR' $l | head -1)"; done; echo "TOTAL successes $s of $((s+f)) attempts"
