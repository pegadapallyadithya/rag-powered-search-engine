"""Optional reranking: re-score retrieved chunks against the question.

Modular and OFF by default (Settings.rerank_enabled). The cross-encoder
reads question+chunk together, so it is more accurate than embeddings
alone but slower and downloads a model on first use. If it cannot load,
retrieval order is kept and the failure is logged - never a crash.
"""
from __future__ import annotations

from .logging_config import get_logger

log = get_logger(__name__)


class CrossEncoderReranker:
    def __init__(self, model_name: str, model=None):
        self.model_name = model_name
        self._model = model  # injectable for tests

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, chunks: list, top_k: int) -> list:
        if not chunks:
            return chunks
        try:
            scores = self._get_model().predict(
                [(query, c.text) for c in chunks])
            if hasattr(scores, "tolist"):
                scores = scores.tolist()
            ranked = sorted(zip(chunks, scores),
                            key=lambda pair: float(pair[1]), reverse=True)
            out = []
            for chunk, score in ranked[:top_k]:
                chunk.rerank_score = float(score)
                out.append(chunk)
            return out
        except Exception as exc:  # optional feature: degrade gracefully
            log.warning("Reranking unavailable (%s); keeping retrieval order",
                        exc)
            return chunks[:top_k]
