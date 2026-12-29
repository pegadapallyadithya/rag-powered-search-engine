"""STEP 3 - Embedding Generation.

Input : Chunk list from Step 2 (chunk ID, text, filename, page number).
Output: EmbeddedChunk list ready for ChromaDB storage in Step 4. Every
        embedded chunk keeps its chunk ID, original text, embedding vector,
        document filename and page number - the vector can never drift away
        from the chunk it belongs to.

Model: Sentence Transformers `all-MiniLM-L6-v2` (unchanged from the original
project - small, fast, 384 dimensions, good enough for document search).
It stays configurable via Settings / EMBEDDING_MODEL for future upgrades;
changing the model changes cache keys and stored metadata, so old vectors
are never silently mixed with new-model vectors.

What this step does, in order:
1. Skip empty/whitespace chunks (reported, never embedded).
2. Reuse cached embeddings for unchanged text (same model + same text ->
   same vector), so re-processing a document does not re-embed it.
3. Embed the rest in batches (default 32) - one model call per batch is
   far faster than one call per chunk.
4. Validate every vector: non-empty, all numbers, and one consistent
   dimension across the whole run (and against the model's known size).
5. If a batch fails, retry its chunks one by one so one bad chunk is
   reported by ID and the others still succeed.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import Chunk
from .config import Settings

DEFAULT_BATCH_SIZE = 32


class EmbeddingError(Exception):
    pass


@dataclass(frozen=True)
class EmbeddedChunk:
    """One chunk + its embedding, ready for ChromaDB (Step 4)."""

    chunk_id: str
    text: str               # original chunk text
    embedding: tuple[float, ...]
    source: str             # PDF filename
    page: int               # 1-based page number
    chunk_index: int
    model: str              # embedding model that produced this vector
    from_cache: bool = False

    @property
    def dimension(self) -> int:
        return len(self.embedding)

    def metadata(self) -> dict:
        """Metadata stored beside the vector in ChromaDB.

        embedding_model is included so Step 4 can tell whether a stored
        chunk was embedded with the current model or needs re-embedding.
        """
        return {"source": self.source, "page": self.page,
                "chunk_index": self.chunk_index,
                "embedding_model": self.model}

    def to_dict(self, include_vector: bool = False) -> dict:
        data = {"chunk_id": self.chunk_id, "document": self.source,
                "page": self.page, "chunk_index": self.chunk_index,
                "text": self.text, "model": self.model,
                "dimension": self.dimension, "from_cache": self.from_cache}
        if include_vector:
            data["embedding"] = list(self.embedding)
        return data


@dataclass
class EmbeddingResult:
    embedded: list[EmbeddedChunk] = field(default_factory=list)
    skipped_empty: list[str] = field(default_factory=list)   # chunk IDs
    errors: list[str] = field(default_factory=list)          # per-chunk errors

    elapsed_ms: float = 0.0   # Step 15: measured embedding time

    @property
    def generated(self) -> int:
        return sum(1 for e in self.embedded if not e.from_cache)

    @property
    def cache_hits(self) -> int:
        return sum(1 for e in self.embedded if e.from_cache)

    @property
    def dimension(self) -> int | None:
        return self.embedded[0].dimension if self.embedded else None


def _cache_key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\n{text}".encode("utf-8")).hexdigest()


class EmbeddingGenerator:
    """Batch embedding with caching and dimension validation.

    `model` / `model_factory` are injectable so tests can use a fake model
    (no download); in the app the real SentenceTransformer loads lazily.
    """

    def __init__(self, settings: Settings, model=None, model_factory=None):
        self.settings = settings
        self.model_name = settings.embedding_model
        self.batch_size = max(1, settings.embedding_batch_size)
        self._model = model
        self._model_factory = model_factory
        self._dimension: int | None = None
        self._cache: dict[str, list[float]] = {}
        self._cache_path = (Path(settings.embedding_cache_path)
                            if settings.embedding_cache_path else None)
        self._lock = threading.RLock()  # model + cache are shared (Step 15)
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._load_cache()
        if self._model is not None:
            self._learn_dimension()

    def _learn_dimension(self) -> None:
        """Known dimension up front (384 for all-MiniLM-L6-v2) lets us
        reject wrong-sized vectors instead of corrupting the store."""
        getter = getattr(self._model, "get_sentence_embedding_dimension", None)
        if callable(getter):
            try:
                dim = getter()
            except Exception:
                dim = None
            if isinstance(dim, int) and dim > 0:
                self._dimension = dim

    # -- model ----------------------------------------------------------------
    def _get_model(self):
        if self._model is None:
            if self._model_factory is not None:
                self._model = self._model_factory(self.model_name)
            else:
                try:
                    from sentence_transformers import SentenceTransformer
                except ImportError as exc:  # pragma: no cover
                    raise EmbeddingError(
                        "sentence-transformers is not installed. "
                        "Run: pip install -r requirements.txt"
                    ) from exc
                try:
                    self._model = SentenceTransformer(self.model_name)
                except Exception as exc:
                    raise EmbeddingError(
                        f"Could not load embedding model {self.model_name!r}: {exc}"
                    ) from exc
            self._learn_dimension()
        return self._model

    @property
    def dimension(self) -> int | None:
        return self._dimension

    # -- disk cache (unchanged documents are not re-embedded) ------------------
    def _load_cache(self) -> None:
        if not self._cache_path or not self._cache_path.is_file():
            return
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._cache = {str(k): [float(x) for x in v]
                               for k, v in data.items()
                               if isinstance(v, list) and v}
        except Exception:
            self._cache = {}  # a broken cache must never break embedding

    def _save_cache(self) -> None:
        if not self._cache_path:
            return
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._cache), encoding="utf-8")
            os.replace(tmp, self._cache_path)
        except Exception:
            pass  # cache is an optimisation, not a requirement

    # -- validation -------------------------------------------------------------
    def _validate(self, vector, chunk_id: str) -> tuple[float, ...]:
        try:
            values = tuple(float(x) for x in vector)
        except (TypeError, ValueError) as exc:
            raise EmbeddingError(
                f"Embedding for chunk {chunk_id} is not numeric.") from exc
        if not values:
            raise EmbeddingError(f"Embedding for chunk {chunk_id} is empty.")
        if not all(math.isfinite(x) for x in values):
            raise EmbeddingError(
                f"Embedding for chunk {chunk_id} contains NaN/infinity.")
        if self._dimension is None:
            self._dimension = len(values)
        elif len(values) != self._dimension:
            raise EmbeddingError(
                f"Embedding dimension mismatch for chunk {chunk_id}: "
                f"got {len(values)}, expected {self._dimension} "
                f"(model {self.model_name}).")
        return values

    def _encode_batch(self, texts: list[str]) -> list:
        model = self._get_model()
        try:
            vectors = model.encode(
                texts, batch_size=self.batch_size,
                show_progress_bar=False, normalize_embeddings=True,
            )
        except TypeError:
            # Older/minimal model objects may not accept every keyword.
            vectors = model.encode(texts, show_progress_bar=False)
        if hasattr(vectors, "tolist"):
            vectors = vectors.tolist()
        vectors = list(vectors)
        if len(vectors) != len(texts):
            raise EmbeddingError(
                f"Model returned {len(vectors)} embeddings for "
                f"{len(texts)} texts.")
        return vectors

    # -- public API -------------------------------------------------------------
    def embed_chunks(self, chunks: list[Chunk]) -> EmbeddingResult:
        """Step 2 chunks -> embedded chunks (order preserved)."""
        with self._lock:  # concurrent calls queue instead of corrupting cache
            return self._embed_chunks_locked(chunks)

    def _embed_chunks_locked(self, chunks: list[Chunk]) -> EmbeddingResult:
        start = time.perf_counter()
        result = EmbeddingResult()
        by_id: dict[str, EmbeddedChunk] = {}
        pending: list[Chunk] = []

        for chunk in chunks:
            if not chunk.text or not chunk.text.strip():
                result.skipped_empty.append(chunk.chunk_id)
                continue
            cached = self._cache.get(_cache_key(self.model_name, chunk.text))
            if cached is not None:
                try:
                    vector = self._validate(cached, chunk.chunk_id)
                except EmbeddingError:
                    vector = None  # stale/wrong-size cache entry: regenerate
                if vector is not None:
                    by_id[chunk.chunk_id] = EmbeddedChunk(
                        chunk.chunk_id, chunk.text, vector, chunk.source,
                        chunk.page, chunk.chunk_index, self.model_name,
                        from_cache=True)
                    continue
            pending.append(chunk)

        for start in range(0, len(pending), self.batch_size):
            batch = pending[start:start + self.batch_size]
            try:
                vectors = self._encode_batch([c.text for c in batch])
                pairs = list(zip(batch, vectors))
            except EmbeddingError:
                raise
            except Exception:
                # Isolate the failure: retry one by one, report bad chunks.
                pairs = []
                for chunk in batch:
                    try:
                        pairs.append((chunk, self._encode_batch([chunk.text])[0]))
                    except EmbeddingError:
                        raise
                    except Exception as exc:
                        result.errors.append(
                            f"{chunk.chunk_id}: embedding failed ({exc})")
            for chunk, raw in pairs:
                try:
                    vector = self._validate(raw, chunk.chunk_id)
                except EmbeddingError as exc:
                    result.errors.append(str(exc))
                    continue
                self._cache[_cache_key(self.model_name, chunk.text)] = list(vector)
                by_id[chunk.chunk_id] = EmbeddedChunk(
                    chunk.chunk_id, chunk.text, vector, chunk.source,
                    chunk.page, chunk.chunk_index, self.model_name)

        if pending:
            self._save_cache()
        # Same order as input, minus skipped/failed chunks.
        result.embedded = [by_id[c.chunk_id] for c in chunks
                           if c.chunk_id in by_id]
        result.elapsed_ms = (time.perf_counter() - start) * 1000
        return result

    def embed_query(self, query: str) -> list[float]:
        """Embed one search query (same model + dimension checks).

        Step 15: repeated questions hit a small in-memory LRU cache.
        Queries are NOT written to the disk cache - rewriting the whole
        cache file on every question was pure overhead.
        """
        query = (query or "").strip()
        if not query:
            raise EmbeddingError("Cannot embed an empty query.")
        with self._lock:
            hit = self._query_cache.get(query)
            if hit is not None:
                self._query_cache.move_to_end(query)
                return list(hit)
            cached = self._cache.get(_cache_key(self.model_name, query))
            vector = None
            if cached is not None:
                try:
                    vector = list(self._validate(cached, "<query>"))
                except EmbeddingError:
                    vector = None
            if vector is None:
                vector = list(self._validate(
                    self._encode_batch([query])[0], "<query>"))
            self._query_cache[query] = vector
            while len(self._query_cache) > 128:
                self._query_cache.popitem(last=False)
            return list(vector)
