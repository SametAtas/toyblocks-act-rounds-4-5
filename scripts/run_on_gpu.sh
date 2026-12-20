#!/usr/bin/env bash
# Run a command so that it can only see ONE physical GPU (it appears as cuda:0).
# Isaac Sim opens every GPU it can see, so a device flag alone is not enough to leave GPU 0 alone.
# Usage: run_on_gpu.sh <1|2|3> <command...>      (bubblewrap, no sudo; changes nothing on the host)
set -euo pipefail
g="$1"; shift
case "$g" in 1|2|3) ;; *) echo "only GPU 1, 2 or 3 allowed" >&2; exit 2;; esac
unset CUDA_VISIBLE_DEVICES
# Shared server: without a cap one simulator uses about 18 CPU cores; with 4 threads about 3, at the same speed.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
exec nice -n 10 bwrap --dev-bind / / --dev /dev --bind /dev/shm /dev/shm \
  --dev-bind "/dev/nvidia$g" "/dev/nvidia$g" --dev-bind /dev/nvidiactl /dev/nvidiactl \
  --dev-bind /dev/nvidia-modeset /dev/nvidia-modeset --dev-bind /dev/nvidia-uvm /dev/nvidia-uvm \
  --dev-bind /dev/nvidia-uvm-tools /dev/nvidia-uvm-tools --die-with-parent -- "$@"
