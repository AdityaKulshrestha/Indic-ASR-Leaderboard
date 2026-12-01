"""Language code helpers shared by datasets and models."""

LANGUAGE_NAMES = {
    "as": "Assamese", "bn": "Bengali", "brx": "Bodo", "doi": "Dogri", "en": "English", "hne": "Chhattisgarhi",
    "gu": "Gujarati", "hi": "Hindi", "kn": "Kannada", "kfr": "Khortha", "kok": "Konkani", "ks": "Kashmiri", "lus": "Mizo",
    "mai": "Maithili", "ml": "Malayalam", "mni": "Manipuri", "mr": "Marathi", "ne": "Nepali", "njz": "Nyishi",
    "or": "Odia", "pa": "Punjabi", "sa": "Sanskrit", "sat": "Santali", "sd": "Sindhi",
    "ta": "Tamil", "te": "Telugu", "ur": "Urdu",
}  # fmt: skip

# Full language names -> ISO code.
NAME_TO_CODE = {v.lower(): k for k, v in LANGUAGE_NAMES.items()}


def to_iso(value: str) -> str:
    """Map 'hi-IN', 'Hindi', 'hindi' or 'hi' to the bare ISO code ('hi')."""
    v = value.strip().lower()
    if v in NAME_TO_CODE:
        return NAME_TO_CODE[v]
    return v.split("-")[0].split("_")[0]
