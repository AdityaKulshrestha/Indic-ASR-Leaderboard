# AGENT.md

Playbook for agents working on this repo (an open ASR leaderboard for Indian languages).

## Layout
* `indic_asr/` shared pipeline: `data.py` (dataset adapters), `base.py` (`ASRModel`, `APIASRModel`, `Sample`),
  `runner.py` (CLI + eval loop), `normalizer.py`, `metrics.py` (WER/CER/RTFx), `score.py`, `languages.py`.
* `models/<name>/` exactly `run_eval.py` + `run_<name>.sh` + `requirements.txt`; each model gets its own
  `.venv` (created by the launcher with `uv`, ignored by git).
* `leaderboard/app.py` Gradio UI reading `results/`; `scripts/push_space.py` publishes a static HTML Space (free tier) from `results/`; re-run it after every new result.
* `results/<model>/<dataset>/<subset>.jsonl` + `summary.json` (git-ignored).
* `tmp/` local scratch and Slurm scripts/logs. **Git-ignored; never commit it.**

## Benchmark datasets
Adapters live in `indic_asr/data.py` (`DATASETS`), launchers default to `DATASETS="ringg_asr vaani"`.
* `ringg_asr` = [RinggAI/ASR-Benchmarking-Dataset](https://huggingface.co/datasets/RinggAI/ASR-Benchmarking-Dataset):
  Hindi, split `eval`, subsets `commonvoice fleurs indictts kathbath kathbath_noisy mucs`, reference `original_reference`.
* `vaani` = [ARTPARK-IISc/Vaani-Benchmark-V1.0](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-Benchmark-V1.0):
  14 languages (one subset each), split `test`, 3 human transcripts/clip (closest-reference scoring), **gated**.
To add/change a dataset: edit its adapter + `DATASETS`, the launcher default, README, `DATASET_TITLES`/credits in `leaderboard/app.py`.
Models run only on languages in their `supported_languages`; others stay empty.

## Run a benchmark
1. One-time setup (login node, has internet): `uv sync`; `export HF_TOKEN=...` (gated models);
   run `bash models/<name>/run_<name>.sh` with `MAX_SAMPLES=8` once to create the venv and cache
   dataset + weights.
2. Submit on the H200 partition (h100 was unavailable; `--gres=gpu:1` is required) (budget 4 h, whole node is allocated, GPU via --gres=gpu:1):
   `MODEL=<name> sbatch --export=ALL tmp/run_benchmark.slurm` (default model `sravaani`; pass `DATASETS=ringg_asr` etc. to restrict; the job runs
   with `HF_HUB_OFFLINE=1`, so everything must be cached first). Logs: `tmp/logs/`.
   Smoke test: `sbatch --time=00:10:00 --export=ALL,MAX_SAMPLES=8 tmp/run_benchmark.slurm`.
3. `uv run python -m indic_asr.score [--metric wer|cer|wer_raw|cer_raw]` prints the ranking (`*_raw` = unnormalised); `uv run --extra leaderboard python leaderboard/app.py`.

If `tmp/run_benchmark.slurm` is missing, recreate it: `#SBATCH --partition=h200 --nodes=1 --time=04:00:00`,
`--output=tmp/logs/%x-%j.log`, `cd "$SLURM_SUBMIT_DIR"` (no hardcoded paths; submit from the repo root), then `bash models/$MODEL/run_$MODEL.sh` with `DEVICE=cuda:0`.

## Add a model
Copy a folder in `models/`, subclass `ASRModel` (`load`, `transcribe_batch`) or `APIASRModel`
(`request`), add the model to the README table.

## Conventions
* Test with `uv run pytest` before finishing (also run in CI).
* Remove dead code and stale references when changing something; no IndicST/contextual_asr leftovers.
* Update `README.md` (and this file) whenever datasets, commands, models or workflow change.
* Models: sravaani, indic_conformer (NeMo, `ai4bharat/IndicConformer`; needs the AI4Bharat NeMo fork pinned in its requirements, venv built with a CUDA torch), indic_transcribe_core, shrutam2, koyal, pingala (= zero-stt-hinglish, hi/en), chiraiya (hi), openai_api (needs an API key). New venvs must get a CUDA torch (`TORCH_BACKEND=cu132`); a login node has no GPU so `auto` installs CPU torch.
* Never commit tokens, `results/`, `logs/`, `tmp/` or venvs.
