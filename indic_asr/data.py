"""Dataset adapters. Every dataset yields :class:`~indic_asr.base.Sample` objects.

To add a dataset: subclass :class:`BenchmarkDataset`, implement ``subsets`` and ``load`` and
register it in ``DATASETS``.
"""

from __future__ import annotations

import io
import json
import os
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Iterator, Optional

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .base import SAMPLING_RATE, Sample
from .languages import to_iso


def decode_audio(source, target_sr: int = SAMPLING_RATE) -> np.ndarray:
    """Read a path or raw bytes, downmix to mono and resample to ``target_sr`` (float32)."""
    data, sr = sf.read(io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != target_sr:
        g = np.gcd(int(sr), target_sr)
        data = resample_poly(data, target_sr // g, int(sr) // g).astype("float32")
    return data


class BenchmarkDataset(ABC):
    name: str = ""
    hf_repo: str = ""
    credit: str = ""

    @abstractmethod
    def subsets(self) -> list[str]:
        """All subset names, e.g. ``["hi-IN", "ta-IN", ...]``."""

    @abstractmethod
    def load(self, subset: str, max_samples: Optional[int] = None) -> Iterator[Sample]:
        """Yield samples of one subset (single language)."""

    def subset_lang(self, subset: str) -> str:
        return to_iso(subset.split("-")[-1])


# --------------------------------------------------------------------------------------------
class ContextualASR(BenchmarkDataset):
    """sarvamai/contextual_asr_benchmark - 10 languages, test split, with a context string."""

    name = "contextual_asr"
    hf_repo = "sarvamai/contextual_asr_benchmark"
    credit = "Sarvam AI - contextual_asr_benchmark"
    LANGS = ["bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"]

    def subsets(self) -> list[str]:
        return [f"{lang}-IN" for lang in self.LANGS]

    def subset_lang(self, subset: str) -> str:
        return subset.split("-")[0]

    def load(self, subset: str, max_samples: Optional[int] = None) -> Iterator[Sample]:
        from datasets import Audio, load_dataset

        ds = load_dataset(self.hf_repo, subset, split="test").cast_column("audio", Audio(decode=False))
        if max_samples:
            ds = ds.select(range(min(max_samples, len(ds))))
        for i, row in enumerate(ds):
            yield Sample(
                id=f"{subset}_{i}",
                audio=decode_audio(row["audio"]["bytes"]),
                text=row["text"],
                lang=self.subset_lang(subset),
                dataset=self.name,
                subset=subset,
                context=row.get("context"),
            )


# --------------------------------------------------------------------------------------------
class IndicST(BenchmarkDataset):
    """krutrim-ai-labs/IndicST, ASR portion only.

    Subsets (``<source>-<lang>``):
      * ``conv-<lang>``     AI4Bharat conversational sentences, synthetic speech. Audio ships with
                            the HF repo, so this runs out of the box (default).
      * ``kathbath-<lang>`` Kathbath read speech and ``svarah-en`` Indian-accented English.
                            IndicST only publishes the manifests; supply the audio with
                            ``--audio_root`` (paths in the manifest are relative to it).
    """

    name = "indicst"
    hf_repo = "krutrim-ai-labs/IndicST"
    credit = "Krutrim AI Labs - IndicST (Shah et al., ICASSP 2025)"
    CONV_LANGS = ["bn", "gu", "hi", "kn", "ml", "mr", "ta", "te", "en"]
    KATHBATH_LANGS = ["bn", "gu", "hi", "kn", "ml", "mr", "ta", "te"]
    CONV_DIR = "ast/ai4bharat-test-set"

    def __init__(self, audio_root: Optional[str] = None, include_external: bool = False):
        self.audio_root = audio_root
        self.include_external = include_external or bool(audio_root)

    def subsets(self) -> list[str]:
        subs = [f"conv-{lang}" for lang in self.CONV_LANGS]
        if self.include_external:
            subs += [f"kathbath-{lang}" for lang in self.KATHBATH_LANGS] + ["svarah-en"]
        return subs

    def _download(self, filename: str) -> str:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(self.hf_repo, filename, repo_type="dataset")

    def load(self, subset: str, max_samples: Optional[int] = None) -> Iterator[Sample]:
        source, lang = subset.split("-")
        if source == "conv":
            yield from self._load_conv(subset, lang, max_samples)
        else:
            yield from self._load_external(subset, source, lang, max_samples)

    def _load_conv(self, subset: str, lang: str, max_samples: Optional[int]) -> Iterator[Sample]:
        with open(self._download(f"{self.CONV_DIR}/test.json")) as f:
            entries = json.load(f)["annotation"]
        seen, rows = set(), []
        for e in entries:
            if to_iso(e["source_language"]) != lang or e["path"] in seen:
                continue
            seen.add(e["path"])
            rows.append(e)
        rows = rows[:max_samples] if max_samples else rows
        rels = ["/".join(e["path"].split("/")[-2:]) for e in rows]
        # Fetch only the clips we need, in parallel (files are cached by huggingface_hub).
        with ThreadPoolExecutor(16) as pool:
            local = list(pool.map(lambda r: self._download(f"{self.CONV_DIR}/wav_files/{r}"), rels))
        for e, rel, path in zip(rows, rels, local):
            yield Sample(
                id=f"{subset}_{rel}",
                audio=decode_audio(path),
                text=e["source_text"],
                lang=lang,
                dataset=self.name,
                subset=subset,
            )

    def _load_external(self, subset: str, source: str, lang: str, max_samples: Optional[int]) -> Iterator[Sample]:
        if not self.audio_root:
            raise RuntimeError(
                f"IndicST subset '{subset}' needs local audio: pass --audio_root pointing at the "
                "directory that contains e.g. 'hindi/kathbath/audios/*.wav'."
            )
        with open(self._download(f"asr/{source}.json")) as f:
            entries = json.load(f)
        n = 0
        for e in entries:
            if to_iso(e["path"].split("/")[0]) != lang:
                continue
            path = os.path.join(self.audio_root, e["path"])
            if not os.path.exists(path):
                continue
            yield Sample(
                id=f"{subset}_{e['path']}",
                audio=decode_audio(path),
                text=e["text"],
                lang=lang,
                dataset=self.name,
                subset=subset,
            )
            n += 1
            if max_samples and n >= max_samples:
                return


DATASETS = {"contextual_asr": ContextualASR, "indicst": IndicST}


def get_dataset(name: str, **kwargs) -> BenchmarkDataset:
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Available: {sorted(DATASETS)}")
    cls = DATASETS[name]
    return cls(**kwargs) if cls is IndicST else cls()
