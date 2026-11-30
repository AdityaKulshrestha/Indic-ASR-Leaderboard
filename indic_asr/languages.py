"""Language code helpers shared by datasets and models."""

LANGUAGE_NAMES = {
    "as": "Assamese", "bn": "Bengali", "brx": "Bodo", "doi": "Dogri", "en": "English",
    "gu": "Gujarati", "hi": "Hindi", "kn": "Kannada", "kok": "Konkani", "ks": "Kashmiri",
    "mai": "Maithili", "ml": "Malayalam", "mni": "Manipuri", "mr": "Marathi", "ne": "Nepali",
    "or": "Odia", "pa": "Punjabi", "sa": "Sanskrit", "sat": "Santali", "sd": "Sindhi",
    "ta": "Tamil", "te": "Telugu", "ur": "Urdu",
}  # fmt: skip

# Full language names used by IndicST manifests -> ISO code.
NAME_TO_CODE = {v.lower(): k for k, v in LANGUAGE_NAMES.items()}
NAME_TO_CODE["bengali_cm"] = "bn"


def to_iso(value: str) -> str:
    """Map 'hi-IN', 'Hindi', 'hindi' or 'hi' to the bare ISO code ('hi')."""
    v = value.strip().lower()
    if v in NAME_TO_CODE:
        return NAME_TO_CODE[v]
    return v.split("-")[0].split("_")[0]
