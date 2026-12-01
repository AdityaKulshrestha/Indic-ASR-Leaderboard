"""Shared evaluation loop + CLI used by every ``models/<name>/run_eval.py``."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from itertools import islice
from typing import Iterator, Type

import numpy as np
from tqdm import tqdm

from . import metrics
from .base import ASRModel, Sample
from .data import DATASETS, get_dataset
from .normalizer import normalize


def build_parser(model_cls: Type[ASRModel]) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=f"Indic ASR leaderboard evaluation: {model_cls.name}")
    p.add_argument("--model_id", type=str, default=model_cls.default_model_id)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    p.add_argument("--subsets", nargs="*", default=None, help="Subset names (default: all). e.g. fleurs mucs")
    p.add_argument("--languages", nargs="*", default=None, help="Restrict to ISO codes, e.g. hi ta")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_samples", type=int, default=None, help="Cap samples per subset (debugging).")
    p.add_argument("--warmup_steps", type=int, default=2, help="Un-timed warmup batches.")
    p.add_argument("--device", type=str, default="auto", help="auto | xpu:N | cuda:N | cpu")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--results_dir", type=str, default="results")
    p.add_argument("--tag", type=str, default=None, help="Result folder name (default: model id).")
    p.add_argument("--seed", type=int, default=42)
    model_cls.add_args(p)
    return p


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "xpu:0"
        if torch.cuda.is_available():
            return "cuda:0"
    except ImportError:
        pass
    return "cpu"


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.manual_seed_all(seed)
    except ImportError:
        pass


def _batches(it: Iterator[Sample], size: int) -> Iterator[list[Sample]]:
    while chunk := list(islice(it, size)):
        yield chunk


def evaluate_subset(model: ASRModel, ds, subset: str, args) -> tuple[list[dict], dict]:
    """Run the model over one subset; return manifest rows and the summary dict."""
    samples = ds.load(subset, args.max_samples)
    rows: list[dict] = []
    audio_s = infer_s = 0.0

    for step, batch in enumerate(tqdm(_batches(samples, args.batch_size), desc=subset)):
        if step == 0:
            for _ in range(args.warmup_steps):  # warmup on the first batch, not timed
                model.predict(batch)
        model.sync()
        t0 = time.perf_counter()
        preds = model.predict(batch)
        model.sync()
        dt = time.perf_counter() - t0
        infer_s += dt
        audio_s += sum(s.duration for s in batch)
        per_sample_t = dt / len(batch)
        for s, pred in zip(batch, preds):
            rows.append(
                {
                    "id": s.id,
                    "lang": s.lang,
                    "text": s.text,
                    "raw_refs": [s.text, *s.alt_texts],
                    "pred_text": pred,
                    "norm_text": normalize(s.text),
                    "norm_refs": [normalize(t) for t in [s.text, *s.alt_texts]],
                    "norm_pred": normalize(pred),
                    "audio_length_s": round(s.duration, 3),
                    "transcription_time_s": round(per_sample_t, 4),
                }
            )

    # Utterances whose references all normalise to empty are dropped; with several references the closest counts.
    for r in rows:
        r["norm_refs"] = [t for t in r["norm_refs"] if t]
    scored = [r for r in rows if r["norm_refs"]]
    refs, hyps = [r["norm_refs"] for r in scored], [r["norm_pred"] for r in scored]
    raw = [r for r in rows if any(t.strip() for t in r["raw_refs"])]  # unnormalised: whitespace-trimmed only
    raw_refs = [[t.strip() for t in r["raw_refs"] if t.strip()] for r in raw]
    raw_hyps = [r["pred_text"].strip() for r in raw]
    summary = {
        "wer": round(metrics.wer(refs, hyps), 2),
        "cer": round(metrics.cer(refs, hyps), 2),
        "wer_raw": round(metrics.wer(raw_refs, raw_hyps), 2),
        "cer_raw": round(metrics.cer(raw_refs, raw_hyps), 2),
        "rtfx": round(metrics.rtfx(audio_s, infer_s), 2),
        "num_samples": len(scored),
        "audio_hours": round(audio_s / 3600, 4),
        "per_language": metrics.per_language(scored),
    }
    return rows, summary


def run(model: ASRModel, args) -> dict:
    tag = args.tag or args.model_id.replace("/", "__") or model.name
    out_dir = os.path.join(args.results_dir, tag)
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "summary.json")
    summary = {"model": model.name, "model_id": args.model_id, "is_api": model.is_api, "results": {}}
    if os.path.exists(summary_path):  # allow incremental runs
        with open(summary_path) as f:
            summary["results"] = json.load(f).get("results", {})

    for name in args.datasets:
        ds = get_dataset(name)
        subsets = args.subsets or ds.subsets()
        for subset in subsets:
            if subset not in ds.subsets():
                continue
            lang = ds.subset_lang(subset)
            if (args.languages and lang not in args.languages) or not model.supports(lang):
                print(f"skip {name}/{subset}: language '{lang}' filtered or unsupported by {model.name}")
                continue
            rows, res = evaluate_subset(model, ds, subset, args)
            os.makedirs(os.path.join(out_dir, name), exist_ok=True)
            with open(os.path.join(out_dir, name, f"{subset}.jsonl"), "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            summary["results"].setdefault(name, {})[subset] = {k: v for k, v in res.items() if k != "per_language"}
            summary["results"][name][subset]["lang"] = lang
            print(f"{name}/{subset}: WER {res['wer']}  CER {res['cer']}  RTFx {res['rtfx']}  (n={res['num_samples']})")
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main(model_cls: Type[ASRModel]) -> None:
    args = build_parser(model_cls).parse_args()
    args.device = resolve_device(args.device)
    _seed(args.seed)
    model = model_cls(args)
    model.load()
    run(model, args)
