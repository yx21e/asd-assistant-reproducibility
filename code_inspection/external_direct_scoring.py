"""Exact retained scoring and bootstrap functions; no generation code."""

from __future__ import annotations

import re

import statistics

import numpy as np

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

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

def safe_mean(values: Sequence[float]) -> float:
    return float(statistics.mean(values)) if values else 0.0

def extract_tagged_section(text: str, tag: str) -> str:
    raw = str(text or "")
    pattern = rf"<{tag}>\s*(.*?)\s*</{tag}>"
    match = re.search(pattern, raw, flags=re.IGNORECASE | re.DOTALL)
    return _norm_space(match.group(1)) if match else ""

def answer_body_for_relevance(task: str, text: str) -> str:
    raw = _norm_space(text or "")
    if task == "task1":
        return extract_tagged_section(raw, "answer") or raw
    if task == "task2":
        answer = extract_tagged_section(raw, "answer")
        reasoning = extract_tagged_section(raw, "reasoning")
        return _norm_space(" ".join(part for part in (answer, reasoning) if part)) or raw
    return raw

def content_tokens(text: str) -> List[str]:
    toks = re.findall(r"[A-Za-z0-9_./:+-]+", normalize_text(text))
    return [t for t in toks if len(t) > 1 and t not in STOPWORDS]

def grounded_token_ratio(answer: str, contexts: Sequence[str]) -> float:
    atoks = content_tokens(answer)
    if not atoks:
        return 0.0
    cset = set(content_tokens("\n".join(contexts)))
    return sum(tok in cset for tok in atoks) / len(atoks)

def split_task_units(task: str, answer: str, mode: str = "default") -> List[str]:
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
        answer_text = re.sub(
            r"^Question addressed:\s*.*?\.\s+",
            "",
            answer_text,
            flags=re.IGNORECASE,
        )
        if task == "task2" and mode in {
            "task2_sentence_split",
            "task2_slot_weighted",
            "task2_sentence_split_drop_pmid_wrapper",
        }:
            answer_sentences = [_norm_space(piece) for piece in re.split(r"(?<=[.!?])\s+", answer_text) if _norm_space(piece)]
            if task == "task2" and mode == "task2_sentence_split_drop_pmid_wrapper":
                answer_sentences = [
                    sentence
                    for sentence in answer_sentences
                    if not normalize_text(sentence).startswith(("pmid-backed references:", "selected pmid-backed references:"))
                ]
            if answer_sentences:
                units.extend(answer_sentences)
            else:
                units.append(answer_text)
        else:
            units.append(answer_text)
    elif raw:
        units.extend(_norm_space(piece) for piece in re.split(r"(?<=[.!?])\s+", raw) if _norm_space(piece))
    return units

def encode_texts(model, texts: Sequence[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 1), dtype="float32")
    embs = model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(embs, dtype="float32")

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    return float(np.dot(a, b))

def strip_reference_noise(text: str) -> str:
    raw = str(text or "")
    raw = re.sub(r"\(PMID:\s*[0-9]+\)", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"PMID:\s*[0-9]+", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\[[^\]]+\]", "", raw)
    return _norm_space(raw)

def extract_question_lead(answer: str) -> str:
    raw = str(answer or "")
    compact = _norm_space(raw)
    compact_match = re.search(r"(Question addressed:\s*.*?)(?:\s+Summary:|\s+Evidence highlights:)", compact, flags=re.IGNORECASE)
    if not compact_match:
        compact_match = re.search(
            r"(Question addressed:\s*.*?\.)(?:\s+Association evidence for autism candidate gene|\s+The selected context|\s+Key cited evidence:|\s+Statistical minima:)",
            compact,
            flags=re.IGNORECASE,
        )
    if compact_match:
        return _norm_space(compact_match.group(1))
    for line in raw.splitlines():
        line = _norm_space(line)
        if line.lower().startswith("question addressed:"):
            return line
    return ""

def answer_relevance(query: str, answer: str, embed_model, task: str = "", mode: str = "full") -> float:
    body = answer or ""
    if mode == "clean_full":
        body = strip_reference_noise(body)
    elif task == "task2" and mode == "task2_question_lead":
        body = extract_question_lead(body) or body
    elif task == "task3" and mode == "task3_question_lead":
        body = extract_question_lead(body) or body
    embs = encode_texts(embed_model, [query, body])
    if len(embs) < 2:
        return 0.0
    return max(0.0, min(1.0, cosine(embs[0], embs[1])))

def faithfulness_score(task: str, answer: str, contexts: Sequence[str], embed_model, mode: str = "default") -> float:
    units = split_task_units(task, answer, mode=mode)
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
    if task == "task2" and mode == "task2_slot_weighted":
        weights = [task2_unit_weight(unit) for unit in units]
        denom = sum(weights)
        if denom <= 0:
            return safe_mean(scores)
        return float(sum(score * weight for score, weight in zip(scores, weights)) / denom)
    if task == "task3" and mode == "task3_bullets_only":
        evidence_scores = [score for unit, score in zip(units, scores) if unit.startswith("- ")]
        return safe_mean(evidence_scores) if evidence_scores else safe_mean(scores)
    if task == "task3" and mode == "task3_evidence_weighted":
        weights = [task3_unit_weight(unit) for unit in units]
        denom = sum(weights)
        if denom <= 0:
            return safe_mean(scores)
        return float(sum(score * weight for score, weight in zip(scores, weights)) / denom)
    return safe_mean(scores)

def task2_unit_weight(unit: str) -> float:
    text = normalize_text(unit)
    if text.startswith("statistical minima:"):
        return 1.35
    if text.startswith("eqtl evidence regions:") or text.startswith("sqtl evidence regions:"):
        return 1.25
    if text.startswith("brain-region context:"):
        return 1.2
    if text.startswith("pmid-backed references:") or text.startswith("selected pmid-backed references:"):
        return 1.2
    if text.startswith("key supporting excerpt:") or text.startswith("key cited evidence:") or text.startswith("representative cited evidence:"):
        return 1.15
    if text.startswith("selected pmid-backed study:") or text.startswith("representative pmid-backed study:"):
        return 1.0
    if text.startswith("mechanism clues"):
        return 0.65
    if text.startswith("interpretation:"):
        return 0.8
    if text.startswith("autism association evidence for ") or text.startswith("evidence for "):
        return 0.82
    if "supports autism-explicit relevance" in text or "provides direct gene-explicit autism support" in text:
        return 0.8
    return 1.0

def task3_unit_weight(unit: str) -> float:
    text = normalize_text(unit)
    if text.startswith("- "):
        return 1.0
    if text.startswith("summary:"):
        # Task 3 answers are literature syntheses; this sensitivity mode asks
        # how grounded the evidence-bearing bullets are when summary
        # abstraction is treated as light scaffolding rather than equal-weight evidence.
        return 0.05
    if text.startswith("bottom line:"):
        return 0.05
    return 0.25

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

def bootstrap(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20261113)
    means = values[rng.integers(0, len(values), (5000, len(values)))].mean(axis=1)
    return float(np.quantile(means, .025)), float(np.quantile(means, .975))
