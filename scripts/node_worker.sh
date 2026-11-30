#!/bin/bash
# Runs inside a Slurm job: worker k (XPU k) benchmarks models k, k+N, k+2N, ... sequentially.
# Usage: node_worker.sh <num_xpus> <model> [<model> ...]
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
N="$1"; shift
MODELS=("$@")
mkdir -p "${REPO_ROOT}/logs"

worker() {
    local xpu="$1"
    for ((i = xpu; i < ${#MODELS[@]}; i += N)); do
        local m="${MODELS[$i]}"
        local launcher
        launcher=$(ls "${REPO_ROOT}/models/${m}"/run_*.sh | head -1)
        echo "[xpu${xpu}] start ${m}"
        # Inside the job only the pinned device is visible, so the model sees it as xpu:0.
        ZE_AFFINITY_MASK="${xpu}" DEVICE="xpu:0" bash "${launcher}" > "${REPO_ROOT}/logs/${m}.log" 2>&1
        echo "[xpu${xpu}] ${m} exit=$?"
    done
}

for ((x = 0; x < N; x++)); do worker "$x" & done
wait
