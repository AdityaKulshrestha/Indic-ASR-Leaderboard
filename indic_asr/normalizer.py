"""Text normalization applied to BOTH references and predictions before scoring.

Dependency-free and script agnostic so every Indic language is treated identically:
  1. Unicode NFC, drop zero-width joiners/marks and BOM.
  2. Map digits of any script (Devanagari, Bengali, Tamil, ...) to ASCII digits.
  3. Lower-case (affects Latin text in code-mixed speech).
  4. Replace punctuation and symbols (incl. danda U+0964/U+0965) with spaces; combining
     marks (vowel signs, viramas, nuktas) are always kept.
  5. Collapse whitespace.
"""

import re
import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u200e\u200f\u2060\ufeff"), None)
_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").translate(_ZERO_WIDTH)
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "Nd":
            out.append(str(unicodedata.digit(ch)))
        elif cat[0] in "PS":
            out.append(" ")
        elif cat[0] == "C" and ch not in "\t\n":
            out.append(" ")
        else:
            out.append(ch.lower())
    return _WS.sub(" ", "".join(out)).strip()
