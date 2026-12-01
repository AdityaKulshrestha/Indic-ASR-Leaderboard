"""AI4Bharat IndicConformer (multilingual NeMo hybrid CTC/RNNT). Needs the AI4Bharat NeMo fork (see requirements.txt)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from indic_asr.base import ASRModel, Sample  # noqa: E402
from indic_asr.runner import main  # noqa: E402

LANGS = ["as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml", "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur"]


class IndicConformer(ASRModel):
    name = "indic-conformer"
    default_model_id = "ai4bharat/IndicConformer"
    supported_languages = LANGS

    @classmethod
    def add_args(cls, parser):
        parser.add_argument("--decoder", choices=["ctc", "rnnt"], default="rnnt")

    def load(self):
        from huggingface_hub import snapshot_download
        from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel

        ckpt = next(Path(snapshot_download(self.model_id)).glob("*.nemo"))
        self.model = EncDecHybridRNNTCTCBPEModel.restore_from(str(ckpt), map_location=self.device).eval()
        self.model.cur_decoder = self.args.decoder

    def transcribe_batch(self, batch: list[Sample]) -> list[str]:
        with self.temp_wavs(batch) as paths:
            out = self.model.transcribe(paths, batch_size=len(paths), verbose=False, language_id=batch[0].lang)
        if isinstance(out, tuple):  # older NeMo returns (best, all)
            out = out[0]
        return [getattr(h, "text", h) for h in out]


if __name__ == "__main__":
    main(IndicConformer)
