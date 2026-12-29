"""STEP 4 (storage) - Embedded chunks -> ChromaDB; semantic search.

Embedding generation itself is Step 3 (embeddings.py). This module stores
EmbeddedChunk objects and searches them. add_chunks() keeps the original
one-call API for the UI: it skips chunks already stored unchanged with the
current model, embeds only the rest (Step 3), then upserts."""
from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from functools import lru_cache

from .chunking import Chunk
from .config import Settings
from .embeddings import EmbeddedChunk, EmbeddingError, EmbeddingGenerator
from .logging_config import get_logger
from .retrieval import fuse, keyword_scores, semantic_score
from .security import workspace_collection_name

log = get_logger(__name__)


class VectorStoreError(Exception):
    pass


@dataclass
class AddResult:
    """Step 15: what add_chunks did, with measured stage times."""
    stored: int = 0            # chunks now stored (new + already present)
    newly_embedded: int = 0
    skipped_unchanged: int = 0
    embedding_ms: float = 0.0
    storage_ms: float = 0.0


@dataclass
class RetrievedChunk:
    text: str
    source: str
    page: int
    distance: float      # cosine distance, lower = more similar
    chunk_id: str = ""
    keyword_score: float = 0.0   # BM25-style, 0..1 (hybrid search)
    score: float = 0.0           # fused hybrid score, higher = better
    rerank_score: float | None = None

    @property
    def citation(self) -> str:
        return f"{self.source}, page {self.page}"


class VectorStore:
    def __init__(self, settings: Settings,
                 embedder: EmbeddingGenerator | None = None,
                 collection_name: str | None = None, client=None,
                 workspace_id: str | None = None):
        """Workspace isolation: each workspace gets its OWN ChromaDB
        collection (derived from workspace_id), so one user's documents
        can never be searched/deleted by another workspace. Chunks also
        carry workspace_id metadata and search drops foreign-workspace
        rows as defence in depth. collection_name overrides the derived
        name (tests). client is injectable for tests."""
        self.settings = settings
        self.workspace_id = (workspace_id or settings.workspace_id
                             or "default")
        self.collection_name = collection_name or workspace_collection_name(
            settings.collection_name, self.workspace_id)
        self._client = client
        self._lock = threading.RLock()   # Chroma writes serialised (Step 15)
        self._collection_obj = None      # cached handle, no re-open per call
        self.last_search_ms: float = 0.0
        # Injectable for tests; normally the real Step 3 generator.
        self.embedder = embedder or EmbeddingGenerator(settings)

    # -- lazy heavy dependencies, so importing this module stays cheap -------
    def _get_client(self):
        if self._client is None:
            try:
                from chromadb import PersistentClient
            except ImportError as exc:  # pragma: no cover
                raise VectorStoreError(
                    "chromadb is not installed. Run: pip install -r requirements.txt"
                ) from exc
            self._client = PersistentClient(path=self.settings.db_path)
        return self._client

    def _collection(self, create: bool = False):
        if self._collection_obj is not None:
            return self._collection_obj
        client = self._get_client()
        if create:
            self._collection_obj = client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            return self._collection_obj
        try:
            self._collection_obj = client.get_collection(
                name=self.collection_name)
            return self._collection_obj
        except Exception as exc:
            raise VectorStoreError(
                "No documents processed yet. Upload PDFs and click Process Documents."
            ) from exc

    # -- public API -----------------------------------------------------------
    def add_embedded(self, embedded: list[EmbeddedChunk]) -> int:
        """Store Step 3 output in ChromaDB (Step 4 storage)."""
        if not embedded:
            raise VectorStoreError("No embedded chunks to store.")
        dims = {e.dimension for e in embedded}
        if len(dims) != 1:
            raise VectorStoreError(
                f"Mixed embedding dimensions {sorted(dims)}; refusing to store.")
        collection = self._collection(create=True)
        collection.upsert(
            ids=[e.chunk_id for e in embedded],
            documents=[e.text for e in embedded],
            embeddings=[list(e.embedding) for e in embedded],
            metadatas=[{**e.metadata(), "workspace_id": self.workspace_id}
                       for e in embedded],
        )
        return len(embedded)

    def _already_stored_ids(self, chunks: list[Chunk]) -> set[str]:
        """Chunk IDs already stored unchanged with the current model.

        Chunk IDs hash the text, so a matching ID + matching
        embedding_model metadata means the stored vector is still correct
        and re-embedding would be wasted work.
        """
        try:
            collection = self._collection()
            found = collection.get(ids=[c.chunk_id for c in chunks],
                                   include=["metadatas"])
        except Exception:
            return set()
        done = set()
        for chunk_id, meta in zip(found.get("ids") or [],
                                  found.get("metadatas") or []):
            if (meta or {}).get("embedding_model") == self.settings.embedding_model:
                done.add(chunk_id)
        return done

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """Embed (Step 3) + store (Step 4). Returns chunks stored/kept."""
        return self.add_chunks_timed(chunks).stored

    def add_chunks_timed(self, chunks: list[Chunk]) -> AddResult:
        """add_chunks with Step 15 stage timings + skip counts."""
        chunks = [c for c in chunks if c.text and c.text.strip()]
        if not chunks:
            raise VectorStoreError("No text chunks to store.")
        with self._lock:
            already = self._already_stored_ids(chunks)
            todo = [c for c in chunks if c.chunk_id not in already]
            result = AddResult(stored=len(already),
                               skipped_unchanged=len(already))
            if todo:
                try:
                    embedded = self.embedder.embed_chunks(todo)
                except EmbeddingError as exc:
                    raise VectorStoreError(str(exc)) from exc
                result.embedding_ms = embedded.elapsed_ms
                result.newly_embedded = len(embedded.embedded)
                if embedded.embedded:
                    start = time.perf_counter()
                    result.stored += self.add_embedded(embedded.embedded)
                    result.storage_ms = (time.perf_counter() - start) * 1000
                if embedded.errors:
                    raise VectorStoreError(
                        f"Stored {result.stored} chunk(s); embedding failed "
                        "for: " + "; ".join(embedded.errors))
                if not embedded.embedded:
                    raise VectorStoreError("No chunks could be embedded.")
            return result

    def _all_stored(self) -> list[RetrievedChunk]:
        try:
            found = self._collection().get(include=["documents", "metadatas"])
        except VectorStoreError:
            return []
        out = []
        for cid, text, meta in zip(found.get("ids") or [],
                                   found.get("documents") or [],
                                   found.get("metadatas") or []):
            meta = meta or {}
            out.append(RetrievedChunk(
                text=text or "", source=str(meta.get("source", "Unknown")),
                page=int(meta.get("page", 0) or 0), distance=1.0,
                chunk_id=cid))
        return out

    def list_documents(self) -> dict[str, int]:
        """{filename: chunk count} currently indexed (metadata only -
        Step 15: never fetch chunk text just to count documents)."""
        counts: dict[str, int] = {}
        try:
            found = self._collection().get(include=["metadatas"])
        except VectorStoreError:
            return counts
        for meta in found.get("metadatas") or []:
            owner = (meta or {}).get("workspace_id")
            if owner is not None and owner != self.workspace_id:
                continue
            name = str((meta or {}).get("source", "Unknown"))
            counts[name] = counts.get(name, 0) + 1
        return counts

    def delete_document(self, source: str) -> int:
        """Delete every chunk of one document; other documents untouched."""
        with self._lock:
            try:
                found = self._collection().get(
                    where={"source": source}, include=["metadatas"])
                ids = list(found.get("ids") or [])
            except TypeError:
                ids = [c.chunk_id for c in self._all_stored()
                       if c.source == source]
            except VectorStoreError:
                return 0
            if ids:
                self._collection().delete(ids=ids)
                log.info("Deleted %d chunks of %s", len(ids), source)
            return len(ids)

    def search(self, query: str, top_k: int | None = None,
               max_distance: float | None = None,
               hybrid: bool | None = None) -> list[RetrievedChunk]:
        """Semantic search, optionally hybrid-fused with keyword scores.

        Threshold: semantic candidates farther than max_distance are
        dropped, unless keyword score is strong (>=0.5, exact-term hit).
        """
        start = time.perf_counter()
        try:
            return self._search_locked(query, top_k, max_distance, hybrid)
        finally:
            self.last_search_ms = (time.perf_counter() - start) * 1000

    def _search_locked(self, query, top_k, max_distance, hybrid):
        query = (query or "").strip()
        if not query:
            return []
        top_k = top_k or self.settings.top_k
        threshold = (self.settings.max_distance
                     if max_distance is None else max_distance)
        use_hybrid = self.settings.hybrid_enabled if hybrid is None else hybrid
        collection = self._collection()
        count = collection.count()
        if count == 0:
            return []
        try:
            embedding = [self.embedder.embed_query(query)]
        except EmbeddingError as exc:
            raise VectorStoreError(str(exc)) from exc
        # Step 15: hybrid only needs a few extra candidates to re-rank
        # (3x top_k, capped by candidate_k) - fetching 20 to keep 4 was
        # wasted keyword scoring. Reranking asks for candidate_k itself.
        fetch = min(max(top_k, min(self.settings.candidate_k, top_k * 3)
                        if use_hybrid else top_k), count)
        results = collection.query(
            query_embeddings=embedding, n_results=fetch,
            include=["documents", "metadatas", "distances"])
        ids = (results.get("ids") or [[]])[0]
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]
        kw = keyword_scores(query, documents) if use_hybrid else [0.0]*len(documents)
        retrieved: list[RetrievedChunk] = []
        for cid, text, meta, distance, kscore in zip(
                ids, documents, metadatas, distances, kw):
            meta = meta or {}
            owner = meta.get("workspace_id")
            if owner is not None and owner != self.workspace_id:
                continue  # another workspace's chunk: never leak it
            distance = float(distance if distance is not None else 1.0)
            if distance > threshold and kscore < 0.5:
                continue  # weak match: "not found" beats guessing
            chunk = RetrievedChunk(
                text=text, source=str(meta.get("source", "Unknown")),
                page=int(meta.get("page", 0) or 0), distance=distance,
                chunk_id=cid, keyword_score=kscore)
            chunk.score = (fuse(semantic_score(distance), kscore,
                                self.settings.hybrid_alpha)
                           if use_hybrid else semantic_score(distance))
            retrieved.append(chunk)
        retrieved.sort(key=lambda c: c.score, reverse=True)
        log.info("search %r -> %d/%d chunks (hybrid=%s)",
                 query[:60], min(len(retrieved), top_k), count, use_hybrid)
        return retrieved[:top_k]

    def count(self) -> int:
        try:
            return self._collection().count()
        except VectorStoreError:
            return 0

    def clear(self) -> bool:
        with self._lock:
            self._collection_obj = None
            try:
                self._get_client().delete_collection(
                    name=self.collection_name)
                return True
            except Exception:
                return False


@lru_cache(maxsize=1)
def get_store() -> VectorStore:
    from .config import load_settings

    return VectorStore(load_settings())
