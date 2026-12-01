"""Dataset adapters. Every dataset yields :class:`~indic_asr.base.Sample` objects.

To add a dataset: subclass :class:`BenchmarkDataset`, implement ``subsets`` and ``load`` and
register it in ``DATASETS``.
"""

from __future__ import annotations

import io
import re
from abc import ABC, abstractmethod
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
        """All subset names, e.g. ``["commonvoice", "fleurs", ...]``."""

    @abstractmethod
    def load(self, subset: str, max_samples: Optional[int] = None) -> Iterator[Sample]:
        """Yield samples of one subset (single language)."""

    def subset_lang(self, subset: str) -> str:
        return to_iso(subset.split("-")[-1])


# --------------------------------------------------------------------------------------------
class RinggASR(BenchmarkDataset):
    """RinggAI/ASR-Benchmarking-Dataset - Hindi, ``eval`` split, 6 subsets (one per source corpus).

    Reference transcript: ``original_reference``. The ``ringg``/``elevenlabs``/``deepgram``/``sarvam``
    columns are third-party system outputs and are ignored.
    """

    name = "ringg_asr"
    hf_repo = "RinggAI/ASR-Benchmarking-Dataset"
    credit = "RinggAI - ASR-Benchmarking-Dataset"
    SUBSETS = ["commonvoice", "fleurs", "indictts", "kathbath", "kathbath_noisy", "mucs"]
    LANG = "hi"

    def subsets(self) -> list[str]:
        return list(self.SUBSETS)

    def subset_lang(self, subset: str) -> str:
        return self.LANG

    def load(self, subset: str, max_samples: Optional[int] = None) -> Iterator[Sample]:
        from datasets import Audio, load_dataset

        ds = load_dataset(self.hf_repo, subset, split="eval").cast_column("audio", Audio(decode=False))
        if max_samples:
            ds = ds.select(range(min(max_samples, len(ds))))
        for row in ds:
            yield Sample(
                id=row["id"],
                audio=decode_audio(row["audio"]["bytes"]),
                text=row["original_reference"],
                lang=self.LANG,
                dataset=self.name,
                subset=subset,
            )


class VaaniBenchmark(BenchmarkDataset):
    """ARTPARK-IISc/Vaani-Benchmark-V1.0 - 14 languages, ``test`` split, three human transcripts per clip.

    Gated dataset: accept its terms on the Hub with the account behind ``HF_TOKEN``. Following the
    dataset card, bracketed annotations (``(..)``, ``[..]``, ``{..}``, ``<..>``) are removed from the
    references; each clip is scored against its closest transcript (see :func:`indic_asr.metrics.error_counts`).
    """

    name = "vaani"
    hf_repo = "ARTPARK-IISc/Vaani-Benchmark-V1.0"
    credit = "ARTPARK-IISc - Vaani-Benchmark-V1.0"
    LANGS = {  # config name -> ISO / ISO 639-3 code
        "Hindi": "hi", "Telugu": "te", "Malayalam": "ml", "Mizo": "lus", "Nepali": "ne", "Khortha": "kfr",
        "Bengali": "bn", "Assamese": "as", "Chhattisgarhi": "hne", "Gujarati": "gu", "Manipuri": "mni",
        "Nyishi": "njz", "Tamil": "ta", "English": "en",
    }  # fmt: skip
    _BRACKETS = re.compile(r"\([^)]*\)|\[[^\]]*\]|\{[^}]*\}|<[^>]*>")

    def subsets(self) -> list[str]:
        return [name.lower() for name in self.LANGS]

    def subset_lang(self, subset: str) -> str:
        return {k.lower(): v for k, v in self.LANGS.items()}[subset]

    def load(self, subset: str, max_samples: Optional[int] = None) -> Iterator[Sample]:
        from datasets import Audio, load_dataset

        ds = load_dataset(self.hf_repo, subset.capitalize(), split="test").cast_column("audio", Audio(decode=False))
        if max_samples:
            ds = ds.select(range(min(max_samples, len(ds))))
        for i, row in enumerate(ds):
            refs = [self._clean(row[k]) for k in ("transcription_v1", "transcription_v2", "transcription_v3")]
            refs = [r for r in refs if r]
            yield Sample(
                id=f"{subset}_{i}",
                audio=decode_audio(row["audio"]["bytes"]),
                text=refs[0] if refs else "",
                alt_texts=refs[1:],
                lang=self.subset_lang(subset),
                dataset=self.name,
                subset=subset,
            )

    def _clean(self, text: Optional[str]) -> str:
        return " ".join(self._BRACKETS.sub(" ", text or "").split())


DATASETS = {RinggASR.name: RinggASR, VaaniBenchmark.name: VaaniBenchmark}


def get_dataset(name: str) -> BenchmarkDataset:
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Available: {sorted(DATASETS)}")
    return DATASETS[name]()
