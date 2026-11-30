"""AI4Bharat IndicConformer (600M multilingual, hybrid CTC/RNNT) on the Indic ASR leaderboard."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from indic_asr.base import ASRModel, Sample  # noqa: E402
from indic_asr.runner import main  # noqa: E402

IN22 = ["as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml", "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur"]


class IndicConformer(ASRModel):
    name = "indic-conformer"
    default_model_id = "ai4bharat/indic-conformer-600m-multilingual"
    supported_languages = IN22

    @classmethod
    def add_args(cls, parser):
        parser.add_argument("--decoder", choices=["ctc", "rnnt"], default="rnnt")

    def load(self):
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(self.model_id, trust_remote_code=True).to(self.device).eval()

    @torch.inference_mode()
    def transcribe_batch(self, batch: list[Sample]) -> list[str]:
        # The remote code takes one (1, T) waveform plus a language code per call.
        outs = []
        for s in batch:
            wav = torch.from_numpy(s.audio)[None].to(self.device)
            outs.append(self.model(wav, s.lang, self.args.decoder))
        return outs


if __name__ == "__main__":
    main(IndicConformer)
