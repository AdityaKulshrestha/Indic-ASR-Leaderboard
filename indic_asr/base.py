"""Base classes every model in ``models/`` inherits from.

Local models subclass :class:`ASRModel` and implement ``load`` and ``transcribe_batch``.
Hosted/API models subclass :class:`APIASRModel` and implement only ``request``; switching a
model between local and API execution is a matter of changing the parent class.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import tempfile
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Iterator, Optional, Sequence

import numpy as np
import soundfile as sf

from .languages import LANGUAGE_NAMES

SAMPLING_RATE = 16_000


@dataclass
class Sample:
    """One benchmark utterance in the schema shared by all datasets and models."""

    id: str
    audio: np.ndarray  # mono float32 at 16 kHz
    text: str  # reference transcript
    lang: str  # ISO 639-1/3 code, e.g. "hi"
    dataset: str = ""
    subset: str = ""
    alt_texts: list = field(default_factory=list)  # further reference transcripts (multi-annotator datasets)
    sampling_rate: int = SAMPLING_RATE
    meta: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sampling_rate


class ASRModel(ABC):
    """Base class for locally executed ASR models.

    Subclass contract:
      * ``load()``              - build the model/processor (called once).
      * ``transcribe_batch()``  - return one raw string per sample.
    Optional hooks: ``add_args``, ``supports``, ``preprocess``, ``postprocess``, ``sync``.
    """

    #: Short name used for result folders and the leaderboard.
    name: str = "asr-model"
    #: ISO codes the model can transcribe; ``None`` means "no restriction".
    supported_languages: Optional[Sequence[str]] = None
    #: Default Hugging Face model id (overridable with ``--model_id``).
    default_model_id: str = ""
    #: True for hosted models; the runner then skips device/dtype handling.
    is_api: bool = False
    sampling_rate: int = SAMPLING_RATE

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.model_id: str = args.model_id or self.default_model_id
        self.device: str = args.device
        self.dtype: str = args.dtype

    # ----- CLI -----------------------------------------------------------------------------
    @classmethod
    def add_args(cls, parser: argparse.ArgumentParser) -> None:
        """Hook to register model specific CLI flags."""

    # ----- lifecycle -----------------------------------------------------------------------
    @abstractmethod
    def load(self) -> None:
        """Load weights / open clients."""

    @abstractmethod
    def transcribe_batch(self, batch: list[Sample]) -> list[str]:
        """Return one raw transcript per sample in ``batch`` (same order)."""

    # ----- hooks ---------------------------------------------------------------------------
    def supports(self, lang: str) -> bool:
        return self.supported_languages is None or lang in self.supported_languages

    def preprocess(self, batch: list[Sample]) -> list[Sample]:
        """Model specific input shaping (default: identity; audio is already 16 kHz mono)."""
        return batch

    def postprocess(self, text: str) -> str:
        """Model specific output cleanup before the shared normalizer runs."""
        return (text or "").strip()

    def sync(self) -> None:
        """Block until device work is finished (needed for accurate timing on GPU)."""
        if self.is_api:
            return
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elif hasattr(torch, "xpu") and torch.xpu.is_available():
                torch.xpu.synchronize()
        except ImportError:
            pass

    # ----- entry point used by the runner --------------------------------------------------
    def predict(self, batch: list[Sample]) -> list[str]:
        outputs = self.transcribe_batch(self.preprocess(batch))
        if len(outputs) != len(batch):
            raise RuntimeError(f"{self.name}: got {len(outputs)} outputs for {len(batch)} samples")
        return [self.postprocess(o) for o in outputs]

    # ----- helpers for subclasses ----------------------------------------------------------
    @staticmethod
    def language_name(lang: str) -> str:
        return LANGUAGE_NAMES.get(lang, lang)

    @contextlib.contextmanager
    def temp_wavs(self, batch: list[Sample]) -> Iterator[list[str]]:
        """Write the batch to temporary 16 kHz wav files (for toolkits that only take paths)."""
        with tempfile.TemporaryDirectory(prefix="indic_asr_") as tmp:
            paths = []
            for i, s in enumerate(batch):
                path = os.path.join(tmp, f"{i}.wav")
                sf.write(path, s.audio, s.sampling_rate, subtype="PCM_16")
                paths.append(path)
            yield paths


class APIASRModel(ASRModel):
    """Base class for hosted ASR services.

    Implement :meth:`request` (one audio clip -> text). Batching, threading, retries and API key
    handling are provided here. Subclasses set ``api_key_env`` and optionally ``base_url``.
    """

    is_api = True
    api_key_env: str = "ASR_API_KEY"
    base_url: str = ""
    max_retries: int = 5
    retry_backoff_s: float = 2.0

    @classmethod
    def add_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--base_url", type=str, default=None, help="API endpoint root.")
        parser.add_argument("--num_workers", type=int, default=8, help="Concurrent API requests.")

    def load(self) -> None:
        self.api_key = os.environ.get(self.api_key_env, "")
        if not self.api_key:
            raise RuntimeError(f"Set the {self.api_key_env} environment variable for {self.name}.")
        self.base_url = getattr(self.args, "base_url", None) or self.base_url
        self.pool = ThreadPoolExecutor(max_workers=getattr(self.args, "num_workers", 8))

    @abstractmethod
    def request(self, wav_bytes: bytes, sample: Sample) -> str:
        """Send one 16 kHz mono wav (as bytes) to the service and return the transcript."""

    @staticmethod
    def to_wav_bytes(sample: Sample) -> bytes:
        buf = io.BytesIO()
        sf.write(buf, sample.audio, sample.sampling_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def _request_with_retry(self, sample: Sample) -> str:
        wav = self.to_wav_bytes(sample)
        for attempt in range(self.max_retries):
            try:
                return self.request(wav, sample)
            except Exception as exc:  # noqa: BLE001 - network errors vary by client library
                if attempt == self.max_retries - 1:
                    print(f"[{self.name}] giving up on {sample.id}: {exc}")
                    return ""
                time.sleep(self.retry_backoff_s * 2**attempt)
        return ""

    def transcribe_batch(self, batch: list[Sample]) -> list[str]:
        return list(self.pool.map(self._request_with_retry, batch))
