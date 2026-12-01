"""Unchanged retained Task 1 scoring functions; no network or model calls."""
import re
from collections import Counter

def norm_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()

def normalize_text(text: str) -> str:
    return norm_space(text).lower()

def extract_tagged_section(text: str, tag: str) -> str:
    raw = str(text or "")
    match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", raw, flags=re.IGNORECASE | re.DOTALL)
    return norm_space(match.group(1)) if match else ""

def answer_text_for_metrics(text: str) -> str:
    answer = extract_tagged_section(text, "answer")
    return answer if answer else norm_space(text)

def token_f1(pred: str, ref: str) -> float:
    ptoks = normalize_text(pred).split()
    rtoks = normalize_text(ref).split()
    if not ptoks and not rtoks:
        return 1.0
    if not ptoks or not rtoks:
        return 0.0
    pc = Counter(ptoks)
    rc = Counter(rtoks)
    overlap = sum((pc & rc).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(ptoks)
    recall = overlap / len(rtoks)
    return 2 * precision * recall / (precision + recall)

def critical_tokens(text: str) -> list[str]:
    patterns = [
        r"GRCh\d+:[0-9-]+",
        r"T2T:[0-9-]+",
        r"Brain_[A-Za-z0-9_\-]+",
        r"chr[0-9XYM]+_[0-9]+_[A-Z]+_[A-Z]+_b38",
        r"[0-9]+\.[0-9]+e[+-]?[0-9]+",
        r"PMID:\s*[0-9]+",
        r"\b[A-Z0-9-]{2,15}\b",
    ]
    found: list[str] = []
    for pattern in patterns:
        found.extend(re.findall(pattern, text))
    out: list[str] = []
    seen: set[str] = set()
    for item in found:
        item = norm_space(item)
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out

def critical_token_recall(pred: str, ref: str) -> float:
    ref_toks = critical_tokens(ref)
    if not ref_toks:
        return 1.0
    pred_norm = normalize_text(pred)
    return sum(tok.lower() in pred_norm for tok in ref_toks) / len(ref_toks)

def score_task1(raw_rows: list[dict], resources: dict) -> list[dict]:
    out = []
    refs = resources["task1_refs"]
    for row in raw_rows:
        ref = refs[row["query"]]
        metric_answer = answer_text_for_metrics(row.get("answer", ""))
        metric_reference = answer_text_for_metrics(ref.get("response", ""))
        out.append(
            {
                "query": row["query"],
                "model": row["model"],
                "answer": row.get("answer", ""),
                "reference": ref.get("response", ""),
                "exact_match": 1.0 if normalize_text(metric_answer) == normalize_text(metric_reference) else 0.0,
                "token_f1": token_f1(metric_answer, metric_reference),
                "critical_token_recall": critical_token_recall(metric_answer, metric_reference),
                "metadata": row.get("metadata", {}),
            }
        )
    return out
