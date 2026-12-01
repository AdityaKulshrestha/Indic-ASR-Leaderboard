"""WER / CER / RTFx. CER is computed over grapheme clusters, which is the right unit for Indic scripts."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import regex
from rapidfuzz.distance import Levenshtein


def _graphemes(text: str) -> list[str]:
    return regex.findall(r"\X", "".join(text.split()))


def _tokens(text: str, unit: str) -> list[str]:
    return text.split() if unit == "word" else _graphemes(text)


def error_counts(refs: Sequence[str | Sequence[str]], hyps: Sequence[str], unit: str) -> tuple[int, int]:
    """Return (edit_distance, reference_length) summed over the corpus.

    An entry of ``refs`` may be a list of alternative references (multi-annotator datasets); the
    closest one is used for that utterance.
    """
    errors = total = 0
    for r, h in zip(refs, hyps):
        ht = _tokens(h, unit)
        best = None
        for alt in [r] if isinstance(r, str) else r:
            rt = _tokens(alt, unit)
            cand = (Levenshtein.distance(rt, ht), len(rt))
            best = cand if best is None or cand[0] < best[0] else best
        errors += best[0]
        total += best[1]
    return errors, total


def wer(refs: Sequence[str | Sequence[str]], hyps: Sequence[str]) -> float:
    e, n = error_counts(refs, hyps, "word")
    return 100.0 * e / n if n else 0.0


def cer(refs: Sequence[str | Sequence[str]], hyps: Sequence[str]) -> float:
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
            "wer": round(wer([r["norm_refs"] for r in g], [r["norm_pred"] for r in g]), 2),
            "cer": round(cer([r["norm_refs"] for r in g], [r["norm_pred"] for r in g]), 2),
            "num_samples": len(g),
        }
        for lang, g in sorted(groups.items())
    }
