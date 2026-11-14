import re
import unicodedata


def clean_text(text: str) -> str:
    """Normalize Unicode, whitespace, and common extraction artifacts."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
