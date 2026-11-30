"""ARTPARK-IISc SraVaani 1.0 (FastConformer hybrid TDT-CTC, 65 Indian languages/dialects)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from indic_asr.base import ASRModel, Sample  # noqa: E402
from indic_asr.runner import main  # noqa: E402


class SraVaani(ASRModel):
    name = "sravaani-1.0"
    default_model_id = "ARTPARK-IISc/SraVaani-1.0"  # gated: accept terms + HF_TOKEN

    def load(self):
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(self.model_id, trust_remote_code=True).to(self.device).eval()

    @torch.inference_mode()
    def transcribe_batch(self, batch: list[Sample]) -> list[str]:
        # The model is language-agnostic at inference time (no language argument).
        with self.temp_wavs(batch) as paths:
            hyps = self.model.transcribe(paths, return_hypotheses=True)
        return [h.text if hasattr(h, "text") else str(h) for h in hyps]


if __name__ == "__main__":
    main(SraVaani)
