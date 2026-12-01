"""BharatGen Shrutam-2 (Conformer encoder + MoE projector + LLM decoder, 12 Indic languages)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402

from indic_asr.base import ASRModel, Sample  # noqa: E402
from indic_asr.runner import main  # noqa: E402


def _load_with_soundfile(path, *args, **kwargs):
    """torchaudio>=2.9 decodes through torchcodec, which needs system FFmpeg libraries (absent on many clusters)."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr


torchaudio.load = _load_with_soundfile


class Shrutam2(ASRModel):
    name = "shrutam-2"
    default_model_id = "bharatgenai/Shrutam-2"
    supported_languages = ["hi", "mr", "ta", "te", "ml", "kn", "or", "bn", "ur", "as", "gu", "pa"]

    def load(self):
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.model_id)

        class _IdsTokenizer:
            """transformers>=5 returns a BatchEncoding from apply_chat_template; the model code expects ids."""

            pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            eos_token_id = tok.eos_token_id

            def __getattr__(self, k):
                return getattr(tok, k)

            def apply_chat_template(self, *a, **kw):
                out = tok.apply_chat_template(*a, **kw)
                return list(out["input_ids"]) if hasattr(out, "keys") else out

        self.tokenizer = _IdsTokenizer()
        self.model = AutoModel.from_pretrained(self.model_id, trust_remote_code=True).to(self.device).eval()

    @torch.inference_mode()
    def transcribe_batch(self, batch: list[Sample]) -> list[str]:
        prompts = [f"Transcribe speech to {self.language_name(s.lang)} text." for s in batch]
        with self.temp_wavs(batch) as paths:
            out = self.model.transcribe(paths, prompts=prompts, batch_size=len(paths), tokenizer=self.tokenizer)
        return [out] if isinstance(out, str) else list(out)


if __name__ == "__main__":
    main(Shrutam2)
