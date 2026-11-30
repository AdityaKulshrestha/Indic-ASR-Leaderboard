#!/bin/bash
# Benchmark bodhan-ai/indic-transcribe-core on every dataset/language in the Indic ASR leaderboard.
# Gated model: accept the terms on the model page and export HF_TOKEN.
# Usage:  bash models/indic_transcribe_core/run_indic_transcribe_core.sh
#   Override: DATASETS="contextual_asr" MAX_SAMPLES=50 DEVICE=cuda:1 bash models/indic_transcribe_core/run_indic_transcribe_core.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# Per-model environment (isolated deps); PyTorch comes from the XPU wheel index.
VENV="${VENV:-${SCRIPT_DIR}/.venv}"
if [[ ! -x "${VENV}/bin/python" ]]; then
    uv venv "${VENV}" --python "${PYTHON_VERSION:-3.11}"
    uv pip install --python "${VENV}/bin/python" --torch-backend=xpu -r "${SCRIPT_DIR}/requirements.txt"
fi
PY="${VENV}/bin/python"

MODEL_ID="${MODEL_ID:-bodhan-ai/indic-transcribe-core}"
BATCH_SIZE="${BATCH_SIZE:-16}"
DATASETS="${DATASETS:-contextual_asr indicst}"
DEVICE="${DEVICE:-xpu:0}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/results}"
EXTRA_ARGS=()
[[ -n "${MAX_SAMPLES:-}" ]] && EXTRA_ARGS+=(--max_samples "${MAX_SAMPLES}")
[[ -n "${AUDIO_ROOT:-}" ]] && EXTRA_ARGS+=(--audio_root "${AUDIO_ROOT}")

"${PY}" "${SCRIPT_DIR}/run_eval.py" \
    --model_id "${MODEL_ID}" \
    --datasets ${DATASETS} \
    --batch_size "${BATCH_SIZE}" \
    --device "${DEVICE}" \
    --results_dir "${RESULTS_DIR}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} "$@"

"${PY}" -m indic_asr.score --results_dir "${RESULTS_DIR}"
