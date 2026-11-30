"""Bodhan AI Indic-Transcribe-core (Canary-style FastConformer + Transformer, 25 languages)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from indic_asr.base import ASRModel, Sample  # noqa: E402
from indic_asr.runner import main  # noqa: E402

LANGS = ["en", "as", "bn", "brx", "doi", "gu", "hi", "kn", "ks", "kok", "mai", "ml", "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur"]


class IndicTranscribeCore(ASRModel):
    name = "indic-transcribe-core"
    default_model_id = "bodhan-ai/indic-transcribe-core"  # gated: accept terms + HF_TOKEN
    supported_languages = LANGS

    def load(self):
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(self.model_id)
        sys.path.insert(0, model_dir)  # model code ships inside the repo
        from indic_transcribe import IndicTranscribe

        import torch

        self.asr = IndicTranscribe.from_pretrained(
            model_dir, device=self.device, dtype=getattr(torch, self.dtype)
        )

    def transcribe_batch(self, batch: list[Sample]) -> list[str]:
        with self.temp_wavs(batch) as paths:
            outs = []
            for path, s in zip(paths, batch):
                # bound runaway decoding: ~20 tokens/s of audio is far above real speech rates
                out = self.asr(path, lang=s.lang, max_new_tokens=min(512, 32 + int(20 * s.duration)))
                outs.append(out[0] if isinstance(out, tuple) else out)
        return outs


if __name__ == "__main__":
    main(IndicTranscribeCore)
