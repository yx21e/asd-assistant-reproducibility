"""Exact retained grounding and anchor functions."""
from __future__ import annotations
import re

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "with",
}

def normalize_text(text: str) -> str:
    return _norm_space(text).lower()

def content_tokens(text: str) -> List[str]:
    toks = re.findall(r"[A-Za-z0-9_./:+-]+", normalize_text(text))
    return [t for t in toks if len(t) > 1 and t not in STOPWORDS]

def grounded_token_ratio(answer: str, contexts: Sequence[str]) -> float:
    atoks = content_tokens(answer)
    if not atoks:
        return 0.0
    cset = set(content_tokens("\n".join(contexts)))
    return sum(tok in cset for tok in atoks) / len(atoks)

def normalize_task3_text(*parts: object) -> str:
    return re.sub(r"\s+", " ", " ".join(str(part or "") for part in parts)).strip()

def topic_anchor_terms(topic: str) -> list[str]:
    mapping = {
        "clinical_features": ["clinical", "development", "social", "behavior", "language", "sensory"],
        "diagnosis_screening": ["screen", "diagnos", "assessment", "questionnaire", "instrument"],
        "biomarkers": ["biomarker", "seroton", "microbiome", "eeg", "mri", "blood"],
        "epidemiology_population": ["prevalence", "incidence", "population", "cohort", "sex", "gender", "adult", "disparit", "underdiagnos", "demograph"],
        "methods_study_design": ["review", "meta", "trial", "cohort", "method", "study"],
        "risk_pathogenesis": ["risk", "etiology", "mechanism", "genetic", "prenatal", "environment"],
        "general_autism": ["autism", "spectrum", "disorder"],
    }
    return mapping.get(topic, mapping["general_autism"])

def count_anchor_hits(text: str, anchors: Iterable[str]) -> int:
    raw = normalize_task3_text(text).lower()
    return sum(anchor.lower() in raw for anchor in anchors)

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
