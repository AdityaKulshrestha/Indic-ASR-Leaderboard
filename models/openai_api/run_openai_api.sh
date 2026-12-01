#!/bin/bash
# Benchmark an OpenAI-compatible transcription API. Requires ASR_API_KEY in the environment.
# Usage:  ASR_API_KEY=... bash models/openai_api/run_openai_api.sh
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

MODEL_ID="${MODEL_ID:-whisper-1}"
BASE_URL="${BASE_URL:-https://api.openai.com/v1}"
DATASETS="${DATASETS:-ringg_asr vaani}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/results}"
EXTRA_ARGS=()
[[ -n "${MAX_SAMPLES:-}" ]] && EXTRA_ARGS+=(--max_samples "${MAX_SAMPLES}")

"${PY}" "${SCRIPT_DIR}/run_eval.py" \
    --model_id "${MODEL_ID}" \
    --base_url "${BASE_URL}" \
    --datasets ${DATASETS} \
    --results_dir "${RESULTS_DIR}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} "$@"

"${PY}" -m indic_asr.score --results_dir "${RESULTS_DIR}"
