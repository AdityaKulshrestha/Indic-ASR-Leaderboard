"""Example hosted model: any OpenAI-compatible ``/audio/transcriptions`` endpoint.

Demonstrates the API path: inherit :class:`APIASRModel`, implement ``request`` - nothing else.
    export ASR_API_KEY=...
    python run_eval.py --model_id whisper-1 --base_url https://api.openai.com/v1
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import requests  # noqa: E402

from indic_asr.base import APIASRModel, Sample  # noqa: E402
from indic_asr.runner import main  # noqa: E402


class OpenAICompatibleAPI(APIASRModel):
    name = "openai-compatible-api"
    default_model_id = "whisper-1"
    api_key_env = "ASR_API_KEY"
    base_url = "https://api.openai.com/v1"

    def request(self, wav_bytes: bytes, sample: Sample) -> str:
        resp = requests.post(
            f"{self.base_url.rstrip('/')}/audio/transcriptions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            data={"model": self.model_id, "language": sample.lang},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["text"]


if __name__ == "__main__":
    main(OpenAICompatibleAPI)
