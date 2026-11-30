#!/bin/bash
# Submit ONE Slurm job that runs the model benchmarks across all XPUs of a node:
# one worker per XPU (pinned with ZE_AFFINITY_MASK), models are distributed round-robin.
#
# Usage:  bash scripts/submit_slurm.sh
#         PARTITION=b70x2 NUM_XPUS=2 MODELS="pingala shrutam2" MAX_SAMPLES=50 bash scripts/submit_slurm.sh
# Variables such as MAX_SAMPLES, DATASETS, BATCH_SIZE are forwarded to the model launchers.
# HF_TOKEN must be exported in your shell (passed through, never stored).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PARTITION="${PARTITION:-b70x2}"
NUM_XPUS="${NUM_XPUS:-2}"
TIME_LIMIT="${TIME_LIMIT:-12:00:00}"
MODELS="${MODELS:-indic_conformer indic_transcribe_core shrutam2 koyal pingala sravaani}"
mkdir -p "${REPO_ROOT}/logs"

sbatch --partition "${PARTITION}" --nodes 1 --ntasks 1 --cpus-per-task 32 --time "${TIME_LIMIT}" \
    --job-name "indic-asr" --output "${REPO_ROOT}/logs/indic-asr-%j.log" --export=ALL \
    --wrap "bash ${REPO_ROOT}/scripts/node_worker.sh ${NUM_XPUS} ${MODELS}"
