"""Retained input-normalization functions, independent of model imports."""

import re

def _repair_mojibake(s: str) -> str:
    text = str(s or "")
    if not text:
        return ""
    if not any(marker in text for marker in ("â", "Ã", "Î", "�")):
        return text
    try:
        repaired = text.encode("latin1", errors="ignore").decode("utf-8", errors="ignore")
    except Exception:
        return text
    return repaired or text

def _norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", _repair_mojibake(s)).strip()

def normalize_text(text: str) -> str:
    return _norm_space(text).lower()

def normalize_title(text: str) -> str:
    raw = normalize_text(text)
    raw = re.sub(r"[^a-z0-9]+", " ", raw)
    return re.sub(r"\s+", " ", raw).strip()
