"""Shunya Labs Pingala V1 Universal (Whisper architecture, 204 languages)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from indic_asr.base import ASRModel, Sample  # noqa: E402
from indic_asr.runner import main  # noqa: E402


class Pingala(ASRModel):
    name = "pingala-v1-universal"
    default_model_id = "shunyalabs/pingala-v1-universal"  # gated: accept terms + HF_TOKEN
    # Whisper's language list has no Odia.
    supported_languages = ["bn", "gu", "hi", "kn", "ml", "mr", "pa", "ta", "te", "en"]

    def load(self):
        from transformers import pipeline

        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model_id,
            torch_dtype=getattr(torch, self.dtype),
            device=self.device,
            chunk_length_s=30,  # Whisper window; longer clips are chunked
        )

    def transcribe_batch(self, batch: list[Sample]) -> list[str]:
        # One language per call: group by language so generate_kwargs stay valid for the whole batch.
        outs: list[str] = [""] * len(batch)
        for lang in {s.lang for s in batch}:
            idx = [i for i, s in enumerate(batch) if s.lang == lang]
            # Cap decoding by clip length: on very short clips the model loops until 448 tokens.
            max_new = min(440, int(max(batch[i].duration for i in idx) * 20) + 24)
            res = self.pipe(
                [{"raw": batch[i].audio, "sampling_rate": batch[i].sampling_rate} for i in idx],
                batch_size=len(idx),
                generate_kwargs={"language": self.language_name(lang).lower(), "task": "transcribe", "max_new_tokens": max_new},
            )
            for i, r in zip(idx, res):
                outs[i] = r["text"]
        return outs


if __name__ == "__main__":
    main(Pingala)
