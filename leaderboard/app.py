"""Gradio leaderboard (same stack as the original Open ASR Leaderboard Space).

    pip install -r requirements/requirements_leaderboard.txt
    RESULTS_DIR=results python leaderboard/app.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402

from indic_asr.score import leaderboard, load_results  # noqa: E402

RESULTS_DIR = os.environ.get("RESULTS_DIR", str(Path(__file__).resolve().parents[1] / "results"))
SPONSORS_URL = "https://github.com/sponsors/AdityaKulshrestha"
SUBMIT_EMAIL = "kulshresthaaditya02@gmail.com"

DATASET_TITLES = {
    "contextual_asr": "Contextual ASR (Sarvam AI)",
    "indicst": "IndicST (Krutrim AI Labs)",
}

INTRO = """# 🇮🇳 Indic ASR Leaderboard
Benchmarking automatic speech recognition for Indian languages. Models are ranked by macro-averaged
**WER** (lower is better) over languages; **RTFx** is audio seconds transcribed per second of compute
(higher is better; API models include network latency). Text is normalised identically for references
and predictions (Unicode NFC, punctuation/zero-width removal, digit unification)."""

FOOTER = f"""---
### 💖 Support this work
This leaderboard is built and maintained independently. If it is useful to you, please consider
[sponsoring on GitHub]({SPONSORS_URL}) to help cover compute and maintenance.

### 📬 Submit your model
To get your model evaluated and listed, email **[{SUBMIT_EMAIL}](mailto:{SUBMIT_EMAIL})** with the model
link (Hugging Face repo or API details), supported languages, and any access instructions. You can also
run the benchmark yourself (see the repository README) and send the `results/<model>/summary.json`.

### 🙏 Credits
* **IndicST** - [Krutrim AI Labs](https://huggingface.co/datasets/krutrim-ai-labs/IndicST). Shah, Saxena, Bharadwaj, Adavanne, Adiga,
  *"IndicST: Indian Multilingual Translation Corpus For Evaluating Speech Large Language Models"*, ICASSP 2025.
  Its test subsets derive from Kathbath, Svarah and AI4Bharat conversational data.
* **Contextual ASR Benchmark** - [Sarvam AI](https://huggingface.co/datasets/sarvamai/contextual_asr_benchmark).
* Methodology and tooling inspired by the [Open ASR Leaderboard](https://github.com/huggingface/open_asr_leaderboard) by Hugging Face.
* Thanks to all model authors: AI4Bharat, Bodhan AI, BharatGen, Adalat AI, Shunya Labs, ARTPARK-IISc.
"""


def build_tables():
    df = load_results(RESULTS_DIR)
    tables = {}
    for dataset in sorted(df["dataset"].unique()) if not df.empty else []:
        for metric in ("wer", "cer"):
            tables[(dataset, metric)] = leaderboard(df, dataset, metric)
    return tables


def build_app() -> gr.Blocks:
    tables = build_tables()
    with gr.Blocks(title="Indic ASR Leaderboard") as demo:
        gr.Markdown(INTRO)
        if not tables:
            gr.Markdown("_No results yet. Run a model from `models/` and refresh._")
        datasets = sorted({d for d, _ in tables})
        for dataset in datasets:
            with gr.Tab(DATASET_TITLES.get(dataset, dataset)):
                for metric in ("wer", "cer"):
                    gr.Markdown(f"#### {metric.upper()} (%) - lower is better")
                    gr.Dataframe(tables[(dataset, metric)], interactive=False)
        gr.Markdown(FOOTER)
    return demo


if __name__ == "__main__":
    build_app().launch()
