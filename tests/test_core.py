import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from indic_asr import metrics, runner  # noqa: E402
from indic_asr.base import APIASRModel, ASRModel, Sample  # noqa: E402
from indic_asr.data import BenchmarkDataset  # noqa: E402
from indic_asr.normalizer import normalize  # noqa: E402
from indic_asr.score import leaderboard, load_results  # noqa: E402


def test_normalizer_indic():
    assert normalize("नमस्ते,  दुनिया।") == "नमस्ते दुनिया"
    assert normalize("साल २०२४ Hello!") == "साल 2024 hello"
    assert normalize("क\u200dष") == "कष"  # zero-width joiner removed, marks kept
    assert normalize("தமிழ்") == "தமிழ்"  # virama/vowel signs preserved


def test_metrics():
    assert metrics.wer(["a b c d"], ["a b c d"]) == 0
    assert metrics.wer(["a b c d"], ["a x c"]) == 50.0
    assert metrics.cer(["नमस्ते"], ["नमस्ते"]) == 0
    # one grapheme cluster wrong out of two
    assert metrics.cer(["का मा"], ["का सा"]) == 50.0


def test_multi_reference_uses_closest():
    assert metrics.wer([["a b c", "a x c"]], ["a x c"]) == 0
    assert metrics.wer([["a b c", "a y c"]], ["a x c"]) == pytest.approx(100 / 3)


class FakeDataset(BenchmarkDataset):
    name = "fake"

    def subsets(self):
        return ["hi-IN", "ta-IN"]

    def subset_lang(self, subset):
        return subset.split("-")[0]

    def load(self, subset, max_samples=None):
        for i in range(5):
            yield Sample(f"{subset}_{i}", np.zeros(16000, "float32"), "नमस्ते दुनिया", self.subset_lang(subset), "fake", subset)


class EchoModel(ASRModel):
    name = "echo"
    supported_languages = ["hi"]

    def load(self):
        pass

    def transcribe_batch(self, batch):
        return ["नमस्ते, दुनिया।" for _ in batch]


class FakeAPI(APIASRModel):
    name = "fake-api"

    def load(self):
        from concurrent.futures import ThreadPoolExecutor

        self.pool = ThreadPoolExecutor(2)

    def request(self, wav_bytes, sample):
        assert wav_bytes[:4] == b"RIFF"
        return "नमस्ते दुनिया"


def _args(tmp_path, model_id="echo"):
    return argparse.Namespace(
        model_id=model_id, device="cpu", dtype="float32", datasets=["fake"], subsets=None, languages=None,
        batch_size=2, max_samples=None, warmup_steps=1, results_dir=str(tmp_path), tag=None,
        seed=0, num_workers=2,
    )  # fmt: skip


def test_runner_end_to_end_and_language_skip(tmp_path, monkeypatch):
    monkeypatch.setitem(runner.DATASETS, "fake", FakeDataset)
    monkeypatch.setattr(runner, "get_dataset", lambda name, **kw: FakeDataset())
    args = _args(tmp_path)
    summary = runner.run(EchoModel(args), args)
    res = summary["results"]["fake"]
    assert list(res) == ["hi-IN"]  # ta unsupported -> skipped
    assert res["hi-IN"]["wer"] == 0 and res["hi-IN"]["num_samples"] == 5
    assert res["hi-IN"]["wer_raw"] > 0  # "दुनिया।" vs "दुनिया": only the raw score sees punctuation
    rows = [json.loads(line) for line in open(os.path.join(tmp_path, "echo", "fake", "hi-IN.jsonl"), encoding="utf-8")]
    assert rows[0]["norm_pred"] == "नमस्ते दुनिया"

    df = load_results(str(tmp_path))
    assert leaderboard(df, "fake").iloc[0]["Avg WER"] == 0


def test_api_model_inherits_same_interface(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "get_dataset", lambda name, **kw: FakeDataset())
    args = _args(tmp_path, "fake-api")
    model = FakeAPI(args)
    model.load()
    summary = runner.run(model, args)
    assert summary["is_api"] is True
    assert set(summary["results"]["fake"]) == {"hi-IN", "ta-IN"}
