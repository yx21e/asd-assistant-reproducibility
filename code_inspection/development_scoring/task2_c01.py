"""Retained function bodies; extraction does not alter scoring rules."""
from __future__ import annotations
import re
import statistics
import numpy as np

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

def _norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", _repair_mojibake(s)).strip()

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

def answer_body_for_relevance(task: str, text: str) -> str:
    raw = _norm_space(text or "")
    if task == "task1":
        return extract_tagged_section(raw, "answer") or raw
    if task == "task2":
        answer = extract_tagged_section(raw, "answer")
        reasoning = extract_tagged_section(raw, "reasoning")
        return _norm_space(" ".join(part for part in (answer, reasoning) if part)) or raw
    return raw

def answer_relevance(query: str, answer: str, embed_model) -> float:
    body = answer or ""
    embs = encode_texts(embed_model, [query, body])
    if len(embs) < 2:
        return 0.0
    return max(0.0, min(1.0, cosine(embs[0], embs[1])))

def content_tokens(text: str) -> List[str]:
    toks = re.findall(r"[A-Za-z0-9_./:+-]+", normalize_text(text))
    return [t for t in toks if len(t) > 1 and t not in STOPWORDS]

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    return float(np.dot(a, b))

def encode_texts(model, texts: Sequence[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 1), dtype="float32")
    embs = model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(embs, dtype="float32")

def extract_tagged_section(text: str, tag: str) -> str:
    raw = str(text or "")
    pattern = rf"<{tag}>\s*(.*?)\s*</{tag}>"
    match = re.search(pattern, raw, flags=re.IGNORECASE | re.DOTALL)
    return _norm_space(match.group(1)) if match else ""

def faithfulness_score(task: str, answer: str, contexts: Sequence[str], embed_model) -> float:
    units = split_task_units(task, answer)
    if not units:
        return 0.0
    ctx_texts = list(contexts)
    ctx_embs = encode_texts(embed_model, ctx_texts) if ctx_texts else np.zeros((0, 1), dtype="float32")
    unit_embs = encode_texts(embed_model, units)
    scores = []
    for idx, unit in enumerate(units):
        unit_ratio = grounded_token_ratio(unit, ctx_texts)
        sim = 0.0
        if len(ctx_embs) and idx < len(unit_embs):
            sim = float(np.max(np.dot(ctx_embs, unit_embs[idx])))
            sim = max(0.0, min(1.0, sim))
        scores.append(0.55 * unit_ratio + 0.45 * sim)
    return safe_mean(scores)

def grounded_token_ratio(answer: str, contexts: Sequence[str]) -> float:
    atoks = content_tokens(answer)
    if not atoks:
        return 0.0
    cset = set(content_tokens("\n".join(contexts)))
    return sum(tok in cset for tok in atoks) / len(atoks)

def normalize_text(text: str) -> str:
    return _norm_space(text).lower()

def safe_mean(values: Sequence[float]) -> float:
    return float(statistics.mean(values)) if values else 0.0

def split_task_units(task: str, answer: str) -> List[str]:
    raw = str(answer or "")
    units: List[str] = []
    if task == "task3":
        for line in raw.splitlines():
            line = _norm_space(line)
            if not line:
                continue
            if line.lower().startswith("summary:") or line.lower().startswith("bottom line:") or line.startswith("- "):
                units.append(line)
        if not units and raw:
            units = [_norm_space(piece) for piece in re.split(r"(?<=[.!?])\s+", raw) if _norm_space(piece)]
        return units

    reasoning = extract_tagged_section(raw, "reasoning")
    answer_text = extract_tagged_section(raw, "answer")
    for line in reasoning.splitlines():
        line = _norm_space(line)
        if not line or line.lower().startswith("step "):
            continue
        units.append(line)
    if answer_text:
        units.append(answer_text)
    elif raw:
        units.extend(_norm_space(piece) for piece in re.split(r"(?<=[.!?])\s+", raw) if _norm_space(piece))
    return units

