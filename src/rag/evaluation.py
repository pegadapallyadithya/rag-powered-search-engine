"""Evaluation: retrieval metrics + honest answer-quality heuristics.

Precision@K / Recall@K / MRR / latency are exact computations against
labelled relevant chunk IDs (or source+page keys).
Faithfulness / answer relevance here are transparent token-overlap
HEURISTICS, not an LLM judge: they flag answers whose words do not come
from the retrieved context, but they cannot prove correctness. The UI
labels them as heuristics.
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from dataclasses import dataclass, field

from .retrieval import tokenize


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = retrieved[:k]
    return sum(1 for r in top if r in relevant) / k


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return sum(1 for r in retrieved[:k] if r in relevant) / len(relevant)


def mrr(retrieved: list[str], relevant: set[str]) -> float:
    for i, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / i
    return 0.0


def hit_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """1.0 if at least one correct chunk is in the top K, else 0.0."""
    return 1.0 if any(r in relevant for r in retrieved[:k]) else 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Ranking quality: correct chunks higher up score more (0..1)."""
    dcg = sum(1.0 / math.log2(i + 1)
              for i, r in enumerate(retrieved[:k], start=1) if r in relevant)
    ideal = sum(1.0 / math.log2(i + 1)
                for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


@dataclass
class EvalCase:
    question: str
    relevant: set[str] = field(default_factory=set)  # chunk IDs or "file|page"
    # relevant empty + answerable=False = out-of-scope question: correct
    # retrieval is returning NOTHING (then the app says not-found).
    answerable: bool = True


@dataclass
class EvalReport:
    cases: int
    k: int
    precision_at_k: float
    recall_at_k: float
    mrr: float
    avg_latency_ms: float
    hit_at_k: float = 0.0
    ndcg_at_k: float = 0.0
    # Share of out-of-scope cases where retrieval correctly returned
    # nothing (1.0 when there are no such cases).
    unanswerable_accuracy: float = 1.0
    per_case: list[dict] = field(default_factory=list)


def chunk_key(chunk) -> str:
    return getattr(chunk, "chunk_id", "") or f"{chunk.source}|{chunk.page}"


def evaluate_retrieval(cases: list[EvalCase], search_fn, k: int = 4) -> EvalReport:
    """search_fn(question, top_k) -> retrieved chunks (with chunk_id/source/page).

    This measures RETRIEVAL quality - are the correct chunks found and
    ranked well - separately from whether the final answer sounds good.
    A case counts as relevant-hit if either the chunk ID or its
    'source|page' key is in the labelled relevant set. Cases with
    answerable=False should retrieve nothing.
    """
    rows, latencies = [], []
    for case in cases:
        start = time.perf_counter()
        chunks = search_fn(case.question, k)
        latencies.append((time.perf_counter() - start) * 1000)
        keys = []
        for c in chunks:
            keys.append(c.chunk_id if getattr(c, "chunk_id", "")
                        and c.chunk_id in case.relevant
                        else f"{c.source}|{c.page}")
        if not case.answerable:
            correct_empty = 1.0 if not keys else 0.0
            rows.append({
                "question": case.question, "answerable": False,
                "precision_at_k": correct_empty,
                "recall_at_k": correct_empty, "mrr": correct_empty,
                "hit_at_k": correct_empty, "ndcg_at_k": correct_empty,
                "retrieved": keys, "expected": [],
            })
            continue
        rows.append({
            "question": case.question, "answerable": True,
            "precision_at_k": precision_at_k(keys, case.relevant, k),
            "recall_at_k": recall_at_k(keys, case.relevant, k),
            "mrr": mrr(keys, case.relevant),
            "hit_at_k": hit_at_k(keys, case.relevant, k),
            "ndcg_at_k": ndcg_at_k(keys, case.relevant, k),
            "retrieved": keys, "expected": sorted(case.relevant),
        })
    n = len(cases) or 1
    unanswerable = [r for r in rows if not r["answerable"]]
    return EvalReport(
        cases=len(cases), k=k,
        precision_at_k=sum(r["precision_at_k"] for r in rows) / n,
        recall_at_k=sum(r["recall_at_k"] for r in rows) / n,
        mrr=sum(r["mrr"] for r in rows) / n,
        hit_at_k=sum(r["hit_at_k"] for r in rows) / n,
        ndcg_at_k=sum(r["ndcg_at_k"] for r in rows) / n,
        unanswerable_accuracy=(
            sum(r["hit_at_k"] for r in unanswerable) / len(unanswerable)
            if unanswerable else 1.0),
        avg_latency_ms=sum(latencies) / n if latencies else 0.0,
        per_case=rows,
    )


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    """Load labelled cases from evaluation/eval_questions.json.

    Each question may carry "relevant": ["file.pdf|1", ...] (the correct
    source pages) and "answerable": false for out-of-scope questions.
    Questions without labels are skipped - unlabelled cases cannot
    measure retrieval and must not invent a score.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = []
    for item in data.get("questions", []):
        relevant = set(item.get("relevant") or [])
        answerable = bool(item.get("answerable", True))
        if answerable and not relevant:
            continue
        cases.append(EvalCase(question=item["question"],
                              relevant=relevant, answerable=answerable))
    return cases


_CITATION = re.compile(r"\[\d+\]")


def faithfulness_heuristic(answer: str, context_texts: list[str]) -> float:
    """Share of answer content-words that appear in the retrieved context.
    1.0 = every word grounded; low = possible hallucination. Heuristic."""
    answer_tokens = set(tokenize(_CITATION.sub("", answer or "")))
    if not answer_tokens:
        return 0.0
    context_tokens: set[str] = set()
    for text in context_texts:
        context_tokens.update(tokenize(text))
    return len(answer_tokens & context_tokens) / len(answer_tokens)


def answer_relevance_heuristic(question: str, answer: str) -> float:
    """Share of question content-words addressed in the answer. Heuristic."""
    q = set(tokenize(question))
    if not q:
        return 0.0
    return len(q & set(tokenize(answer))) / len(q)
