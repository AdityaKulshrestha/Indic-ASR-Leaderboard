"""Chiraiya GRPO (Hindi speech LLM: IndicConformer-style encoder + Nandi-Mini LLM)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from indic_asr.base import ASRModel, Sample  # noqa: E402
from indic_asr.runner import main  # noqa: E402


class Chiraiya(ASRModel):
    name = "chiraiya-grpo"
    default_model_id = "Aditya02/chiraiya-grpo"
    supported_languages = ["hi"]  # Hindi only

    def load(self):
        from transformers import AutoFeatureExtractor, AutoModel, AutoTokenizer

        self.extractor = AutoFeatureExtractor.from_pretrained(self.model_id, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(self.model_id, trust_remote_code=True).eval().to(self.device)

    @torch.inference_mode()
    def transcribe_batch(self, batch: list[Sample]) -> list[str]:
        feats = self.extractor([s.audio for s in batch], sampling_rate=batch[0].sampling_rate, return_tensors="pt").to(self.device)
        ids = self.model.generate(**feats)
        return [t.strip() for t in self.tokenizer.batch_decode(ids, skip_special_tokens=True)]


if __name__ == "__main__":
    main(Chiraiya)
