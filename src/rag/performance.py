"""STEP 15 - Performance timing (measured, never guessed).

One StageTimings object travels with every answer / processing run so the
UI and the benchmark report the same numbers: document processing,
embedding, retrieval, LLM generation, time-to-first-token (TTFT, streaming
only) and total. All values are milliseconds from time.perf_counter().
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass
class StageTimings:
    processing_ms: float = 0.0   # PDF extraction + chunking (ingestion)
    embedding_ms: float = 0.0    # embedding generation (0 = all cached)
    retrieval_ms: float = 0.0    # query embedding + vector/keyword search
    llm_ms: float = 0.0          # LLM generation (first token -> last)
    ttft_ms: float | None = None  # time to first streamed token
    total_ms: float = 0.0

    def as_dict(self) -> dict:
        return {
            "processing_ms": round(self.processing_ms, 2),
            "embedding_ms": round(self.embedding_ms, 2),
            "retrieval_ms": round(self.retrieval_ms, 2),
            "llm_ms": round(self.llm_ms, 2),
            "ttft_ms": None if self.ttft_ms is None else round(self.ttft_ms, 2),
            "total_ms": round(self.total_ms, 2),
        }

    def summary(self) -> str:
        parts = []
        if self.processing_ms:
            parts.append(f"processing {self.processing_ms:.0f} ms")
        if self.embedding_ms:
            parts.append(f"embedding {self.embedding_ms:.0f} ms")
        if self.retrieval_ms:
            parts.append(f"retrieval {self.retrieval_ms:.0f} ms")
        if self.ttft_ms is not None:
            parts.append(f"first token {self.ttft_ms:.0f} ms")
        if self.llm_ms:
            parts.append(f"LLM {self.llm_ms:.0f} ms")
        parts.append(f"total {self.total_ms:.0f} ms")
        return " · ".join(parts)


@contextmanager
def timed(timings: StageTimings, field: str):
    """`with timed(t, "retrieval_ms"): ...` accumulates elapsed ms."""
    start = time.perf_counter()
    try:
        yield
    finally:
        setattr(timings, field,
                getattr(timings, field) + (time.perf_counter() - start) * 1000)
