# Indic ASR Leaderboard

A benchmark and leaderboard for automatic speech recognition on Indian languages, modelled on the
Hugging Face [Open ASR Leaderboard](https://github.com/huggingface/open_asr_leaderboard).

Every model is evaluated through the same pipeline: same data loading, same 16 kHz mono audio, same
text normalisation, same metrics (WER, CER, RTFx).

## Datasets

| Key | Source | Notes |
|---|---|---|
| `contextual_asr` | [sarvamai/contextual_asr_benchmark](https://huggingface.co/datasets/sarvamai/contextual_asr_benchmark) | 10 languages (bn gu hi kn ml mr or pa ta te), test split, includes a `context` string per clip. |
| `indicst` | [krutrim-ai-labs/IndicST](https://huggingface.co/datasets/krutrim-ai-labs/IndicST) (ASR only) | `conv-<lang>`: AI4Bharat conversational sentences with synthetic speech, audio ships with the repo (default). `kathbath-<lang>`, `svarah-en`: IndicST publishes only the manifests, so pass the audio with `--audio_root`. |

Both datasets are gated or require accepting terms on the Hub: export `HF_TOKEN` first.

## Setup (uv)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # once
git clone <this repo> && cd Indic-ASR-Leaderboard
export HF_TOKEN=hf_...                              # never commit tokens
uv sync                                             # core deps (tests, scoring)
```

Model dependencies are uv extras: `--extra models` (transformers based models), `--extra nemo` (Koyal),
`--extra leaderboard` (Gradio). The launch scripts select the right extra automatically.

## Run a benchmark

```bash
bash models/pingala/run_pingala.sh                       # all datasets, all supported languages
MAX_SAMPLES=50 DATASETS="contextual_asr" bash models/koyal/run_koyal.sh   # quick check
```

Each `models/<name>/` folder has exactly two files: `run_eval.py` (inference) and `run_<name>.sh`
(launcher). Useful variables: `MODEL_ID`, `BATCH_SIZE`, `DATASETS`, `DEVICE`, `MAX_SAMPLES`,
`AUDIO_ROOT`, `RESULTS_DIR`, `UV_EXTRAS`. Extra flags are forwarded to `run_eval.py`
(`uv run python models/pingala/run_eval.py --help`).

| Folder | Model | Languages |
|---|---|---|
| `indic_conformer` | [ai4bharat/indic-conformer-600m-multilingual](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) | IN-22 |
| `indic_transcribe_core` | [bodhan-ai/indic-transcribe-core](https://huggingface.co/bodhan-ai/indic-transcribe-core) | 25 |
| `shrutam2` | [bharatgenai/Shrutam-2](https://huggingface.co/bharatgenai/Shrutam-2) | 12 |
| `koyal` | [adalat-ai/koyal-indic-600m-1.0](https://huggingface.co/adalat-ai/koyal-indic-600m-1.0) | hi kn ml te |
| `pingala` | [shunyalabs/pingala-v1-universal](https://huggingface.co/shunyalabs/pingala-v1-universal) | 204 (Whisper) |
| `sravaani` | [ARTPARK-IISc/SraVaani-1.0](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0) | 65 |
| `openai_api` | any OpenAI-compatible transcription API | example of an API model |

Several of these are gated; accept their terms with the account behind `HF_TOKEN`.
Unsupported languages are skipped automatically.

## Add a model

Inherit from the base class in `indic_asr/base.py` and call `main`:

```python
from indic_asr.base import ASRModel, Sample
from indic_asr.runner import main

class MyModel(ASRModel):
    name = "my-model"
    default_model_id = "org/my-model"
    supported_languages = ["hi", "ta"]            # None = no restriction

    def load(self): ...                             # build model once
    def transcribe_batch(self, batch: list[Sample]) -> list[str]: ...

if __name__ == "__main__":
    main(MyModel)
```

Optional hooks: `add_args` (model flags), `preprocess`, `postprocess`, `supports`, `sync`.
Helpers: `self.language_name(lang)`, `self.temp_wavs(batch)` (for path-only toolkits).

**API models**: inherit `APIASRModel` instead and implement only `request(wav_bytes, sample) -> str`.
Threading (`--num_workers`), retries with backoff and API-key handling (`api_key_env`) come with the
base class; see `models/openai_api/run_eval.py`. Moving a model between local and hosted execution is a
change of parent class.

## Standardisation (as in the Open ASR Leaderboard)

* **Unified sample schema** (`Sample`): 16 kHz mono float32 audio, reference text, ISO language code.
* **Shared normaliser** (`indic_asr/normalizer.py`) applied to both references and predictions: NFC,
  zero-width removal, digit unification across scripts, punctuation/danda removal, lower-casing.
* **Metrics** (`indic_asr/metrics.py`): WER (word level), CER (grapheme level, suited to Indic scripts)
  and **RTFx** = audio seconds / inference seconds. Warmup batches are excluded from timing and GPU work
  is synchronised. For API models RTFx includes network latency.
* **Reproducibility**: fixed seed, greedy/default decoding, per-model batch size recorded in the launcher.
* **Outputs**: `results/<model>/<dataset>/<subset>.jsonl` (reference, prediction, normalised texts,
  durations) and `results/<model>/summary.json`.
* **Scoring**: `uv run python -m indic_asr.score` prints per-dataset tables ranked by macro-average WER.

## Leaderboard

```bash
uv run --extra leaderboard python leaderboard/app.py
```

A Gradio app (like the original Space) with one tab per dataset, WER and CER tables, and footers for
supporting the project, submitting models and credits. Deploy it as a Hugging Face Space by copying
`leaderboard/app.py` and `indic_asr/`, and setting `RESULTS_DIR`.

## Tests

```bash
uv run pytest
```

## Support & submissions

* 💖 Support this work: [GitHub Sponsors](https://github.com/sponsors/AdityaKulshrestha)
* 📬 Submit your model for evaluation: **kulshresthaaditya02@gmail.com**

## Credits & citations

* **IndicST**: Krutrim AI Labs. Sanket Shah, Kavya Ranjan Saxena, Kancharana Manideep Bharadwaj, Sharath Adavanne,
  Nagaraj Adiga, *IndicST: Indian Multilingual Translation Corpus For Evaluating Speech Large Language Models*,
  ICASSP 2025. Built on Kathbath, Svarah and AI4Bharat conversational data. Check the dataset licence before reuse.
* **Contextual ASR Benchmark**: Sarvam AI, [sarvamai/contextual_asr_benchmark](https://huggingface.co/datasets/sarvamai/contextual_asr_benchmark).
* **Open ASR Leaderboard**: Hugging Face, the design this project follows (Apache-2.0).
* Model authors: AI4Bharat, Bodhan AI, BharatGen, Adalat AI, Shunya Labs, ARTPARK-IISc.

Licensed under Apache-2.0. Datasets and models keep their own licences.
