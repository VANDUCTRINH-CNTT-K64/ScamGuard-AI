from __future__ import annotations

import re
import unicodedata

URL_RE = re.compile(r"(?:https?://|www\.)[^\s]+", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[\s.-]?\d){8,10}(?!\d)")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def extract_urls(text: str) -> list[str]:
    return URL_RE.findall(str(text))


def redact_private_data(text: str) -> str:
    text = PHONE_RE.sub(" <so_dien_thoai> ", str(text))
    return re.sub(r"\b\d{9,14}\b", " <so> ", text)


def prepare_text(text: str) -> str:
    return redact_private_data(normalize_text(text))
