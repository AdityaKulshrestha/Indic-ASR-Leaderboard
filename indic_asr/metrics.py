"""WER / CER / RTFx. CER is computed over grapheme clusters, which is the right unit for Indic scripts."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import regex
from rapidfuzz.distance import Levenshtein


def _graphemes(text: str) -> list[str]:
    return regex.findall(r"\X", "".join(text.split()))


def error_counts(refs: Sequence[str], hyps: Sequence[str], unit: str) -> tuple[int, int]:
    """Return (edit_distance, reference_length) summed over the corpus."""
    errors = total = 0
    for r, h in zip(refs, hyps):
        rt, ht = (r.split(), h.split()) if unit == "word" else (_graphemes(r), _graphemes(h))
        errors += Levenshtein.distance(rt, ht)
        total += len(rt)
    return errors, total


def wer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    e, n = error_counts(refs, hyps, "word")
    return 100.0 * e / n if n else 0.0


def cer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    e, n = error_counts(refs, hyps, "char")
    return 100.0 * e / n if n else 0.0


def rtfx(audio_seconds: float, inference_seconds: float) -> float:
    return audio_seconds / inference_seconds if inference_seconds > 0 else 0.0


def per_language(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Group manifest rows (with ``norm_text``/``norm_pred``/``lang``) and score each language."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["lang"]].append(r)
    return {
        lang: {
            "wer": round(wer([r["norm_text"] for r in g], [r["norm_pred"] for r in g]), 2),
            "cer": round(cer([r["norm_text"] for r in g], [r["norm_pred"] for r in g]), 2),
            "num_samples": len(g),
        }
        for lang, g in sorted(groups.items())
    }
