"""Adalat AI Koyal Indic 600M (NeMo prompt-conditioned FastConformer RNN-T; hi/kn/ml/te)."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from indic_asr.base import ASRModel, Sample  # noqa: E402
from indic_asr.runner import main  # noqa: E402


class Koyal(ASRModel):
    name = "koyal-indic"
    default_model_id = "adalat-ai/koyal-indic-600m-1.0"
    supported_languages = ["hi", "kn", "ml", "te"]

    def load(self):
        import nemo.collections.asr as nemo_asr

        self.model = nemo_asr.models.ASRModel.from_pretrained(self.model_id, map_location=self.device)
        self.model.eval()
        self.model.encoder.set_default_att_context_size([-1, -1])  # offline operating point

    def transcribe_batch(self, batch: list[Sample]) -> list[str]:
        # Koyal reads the target language from the manifest; bare path lists are not supported.
        with self.temp_wavs(batch) as paths, tempfile.NamedTemporaryFile("w", suffix=".jsonl") as manifest:
            for path, s in zip(paths, batch):
                manifest.write(
                    json.dumps(
                        {"audio_filepath": path, "duration": s.duration, "text": "", "lang": f"{s.lang}-IN", "prompt_mode": "langID"}
                    )
                    + "\n"
                )
            manifest.flush()
            hyps = self.model.transcribe(manifest.name, batch_size=len(batch))
        return [h.text if hasattr(h, "text") else str(h) for h in hyps]


if __name__ == "__main__":
    main(Koyal)
