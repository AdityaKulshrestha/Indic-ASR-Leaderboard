#!/bin/bash
# Benchmark the NeMo ai4bharat/IndicConformer checkpoint on every dataset/language in the Indic ASR leaderboard.

# Usage:  bash models/indic_conformer/run_indic_conformer.sh
#   Override: DATASETS="ringg_asr" MAX_SAMPLES=50 DEVICE=cuda:1 bash models/indic_conformer/run_indic_conformer.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# Per-model environment (isolated deps); PyTorch backend auto-detected (override TORCH_BACKEND).
VENV="${VENV:-${SCRIPT_DIR}/.venv}"
if [[ ! -x "${VENV}/bin/python" ]]; then
    uv venv "${VENV}" --python "${PYTHON_VERSION:-3.11}"
    uv pip install --python "${VENV}/bin/python" --torch-backend="${TORCH_BACKEND:-auto}" -r "${SCRIPT_DIR}/requirements.txt"
fi
PY="${VENV}/bin/python"

MODEL_ID="${MODEL_ID:-ai4bharat/IndicConformer}"
BATCH_SIZE="${BATCH_SIZE:-16}"
DATASETS="${DATASETS:-ringg_asr vaani}"
DEVICE="${DEVICE:-cuda:0}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/results}"
EXTRA_ARGS=()
[[ -n "${MAX_SAMPLES:-}" ]] && EXTRA_ARGS+=(--max_samples "${MAX_SAMPLES}")

"${PY}" "${SCRIPT_DIR}/run_eval.py" \
    --model_id "${MODEL_ID}" \
    --datasets ${DATASETS} \
    --batch_size "${BATCH_SIZE}" \
    --device "${DEVICE}" \
    --results_dir "${RESULTS_DIR}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} "$@"

"${PY}" -m indic_asr.score --results_dir "${RESULTS_DIR}"
