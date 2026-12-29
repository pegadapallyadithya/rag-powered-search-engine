"""Hybrid retrieval helpers: keyword (BM25-style) + semantic fusion.

Semantic search finds meaning; keyword search finds exact terms (policy
numbers, names, codes) that embeddings can blur. Hybrid combines both.
Pure stdlib - no new dependencies.
"""
from __future__ import annotations

import hashlib
import math
import re
import threading
from collections import Counter

from .logging_config import get_logger

log = get_logger(__name__)
_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "the", "a", "an", "is", "are", "what", "how", "many", "much", "of",
    "to", "in", "on", "for", "and", "or", "do", "does", "i", "me", "my",
    "this", "that", "it", "with", "can", "be", "by", "at", "from",
}


# Step 15: candidate chunks are re-scored on every question; caching their
# token counts avoids re-tokenising the same text again and again.
_token_cache: dict[str, Counter] = {}
_token_lock = threading.Lock()


def _token_counts(text: str) -> Counter:
    key = hashlib.sha256((text or "").encode("utf-8")).hexdigest()
    with _token_lock:
        hit = _token_cache.get(key)
        if hit is None:
            if len(_token_cache) > 5000:
                _token_cache.clear()
            hit = Counter(tokenize(text))
            _token_cache[key] = hit
        return hit


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall((text or "").lower())
            if t not in STOPWORDS and len(t) > 1]


def keyword_scores(query: str, documents: list[str]) -> list[float]:
    """BM25-style scores, normalised to 0..1 (best document = 1.0)."""
    q_terms = tokenize(query)
    if not q_terms or not documents:
        return [0.0] * len(documents)
    doc_counts = [_token_counts(d) for d in documents]
    doc_lens = [sum(c.values()) for c in doc_counts]
    avg_len = (sum(doc_lens) / len(doc_lens)) or 1.0
    doc_freq = Counter()
    for counts in doc_counts:
        doc_freq.update(counts.keys())
    n = len(documents)
    k1, b = 1.5, 0.75
    scores = []
    for counts, doc_len in zip(doc_counts, doc_lens):
        score = 0.0
        for term in q_terms:
            tf = counts.get(term, 0)
            if not tf:
                continue
            idf = math.log(1 + (n - doc_freq[term] + 0.5)
                           / (doc_freq[term] + 0.5))
            denom = tf + k1 * (1 - b + b * doc_len / avg_len)
            score += idf * (tf * (k1 + 1)) / denom
        scores.append(score)
    best = max(scores) if scores else 0.0
    return [s / best if best > 0 else 0.0 for s in scores]


def semantic_score(distance: float) -> float:
    """Cosine distance (0=identical) -> similarity 0..1."""
    return max(0.0, min(1.0, 1.0 - distance / 2.0))


def fuse(semantic: float, keyword: float, alpha: float) -> float:
    """alpha = semantic weight (0..1); 1.0 = semantic only."""
    alpha = max(0.0, min(1.0, alpha))
    return alpha * semantic + (1 - alpha) * keyword
