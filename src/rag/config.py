"""STEP 0 - Settings. Read this first.

Central configuration, overridable through environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    # Models. all-MiniLM-L6-v2: 384-dim, small/fast, original project model.
    # Configurable for future upgrades; changing it re-embeds (cache keys
    # and stored metadata include the model name, so vectors never mix).
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_batch_size: int = 32          # chunks per model call (Step 3)
    embedding_cache_path: str = "data/embedding_cache.json"  # "" disables
    ollama_model: str = "llama3"
    ollama_base_url: str = "http://localhost:11434"
    ollama_keep_alive: str = "10m"   # keep model loaded between questions
    llm_temperature: float = 0.1
    llm_num_predict: int = 512       # cap answer tokens (speed + focus)
    stream_enabled: bool = True      # stream tokens to the UI (TTFT)

    # Storage
    db_path: str = "data/chroma_db"
    collection_name: str = "documents"

    # Chunking: 200 chars (old version) was too small to keep meaning together.
    # 900/150 keeps a paragraph-sized idea in one chunk with overlap for context.
    chunk_size: int = 900
    chunk_overlap: int = 150

    # Retrieval
    top_k: int = 4
    # Chroma cosine distance: 0 = identical, larger = less similar.
    # Chunks farther than this are dropped so weak matches don't pollute answers.
    max_distance: float = 0.85

    # Retrieval: hybrid = semantic + keyword (exact terms embeddings blur)
    hybrid_enabled: bool = True
    hybrid_alpha: float = 0.6       # semantic weight; 1.0 = semantic only
    candidate_k: int = 20           # candidates fetched before fusion/top-k

    # Optional modules, OFF by default (extra model download / behaviour)
    rerank_enabled: bool = False
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    query_rewrite_enabled: bool = False

    # Chat / prompt budget (Step 15): shorter prompts = faster LLM, but the
    # budget is generous (top-4 x 900-char chunks = 3600) so quality holds.
    history_turns: int = 4
    max_context_chars: int = 6000
    max_history_chars: int = 1200
    processed_manifest_path: str = "data/processed_manifest.json"

    # Security / isolation: upload limits + per-workspace collection.
    # workspace_id isolates documents (collection per workspace); it is
    # NOT authentication - see security.py / README Docker section.
    workspace_id: str = "default"
    max_upload_mb: int = 25          # per file
    max_upload_files: int = 20       # per batch
    max_total_upload_mb: int = 100   # per batch
    max_pdf_pages: int = 500         # per file (zip-bomb style guard)

    # Hallucination control: verify answers against retrieved context.
    # Strict = invented citations/numbers or uncited answers are
    # replaced by the not-found sentence (grounding.py).
    grounding_strict: bool = True
    grounding_min_faithfulness: float = 0.35  # warning threshold only

    # Optional OCR for scanned PDFs (requirements-ocr.txt + Tesseract).
    ocr_enabled: bool = False
    ocr_language: str = "eng"
    ocr_dpi: int = 300

    def validate(self) -> "Settings":
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if not 0.0 < self.max_distance <= 2.0:
            raise ValueError("max_distance must be in (0, 2]")
        if self.history_turns < 0:
            raise ValueError("history_turns must be >= 0")
        if not 0.0 <= self.hybrid_alpha <= 1.0:
            raise ValueError("hybrid_alpha must be in [0, 1]")
        if self.candidate_k <= 0:
            raise ValueError("candidate_k must be positive")
        if not self.embedding_model.strip():
            raise ValueError("embedding_model must not be empty")
        if self.embedding_batch_size <= 0:
            raise ValueError("embedding_batch_size must be positive")
        if self.max_context_chars <= 0 or self.max_history_chars < 0:
            raise ValueError("prompt budgets must be positive")
        if self.llm_num_predict <= 0:
            raise ValueError("llm_num_predict must be positive")
        if self.max_upload_mb <= 0 or self.max_upload_files <= 0 \
                or self.max_total_upload_mb <= 0 or self.max_pdf_pages <= 0:
            raise ValueError("upload limits must be positive")
        if not 0.0 <= self.grounding_min_faithfulness <= 1.0:
            raise ValueError("grounding_min_faithfulness must be in [0, 1]")
        if not 72 <= self.ocr_dpi <= 600:
            raise ValueError("ocr_dpi must be in [72, 600]")
        if not self.ocr_language.strip():
            raise ValueError("ocr_language must not be empty")
        return self

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1_048_576

    @property
    def max_total_upload_bytes(self) -> int:
        return self.max_total_upload_mb * 1_048_576

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            embedding_model=os.getenv("EMBEDDING_MODEL", cls.embedding_model),
            embedding_batch_size=_int_env(
                "EMBEDDING_BATCH_SIZE", cls.embedding_batch_size),
            embedding_cache_path=os.getenv(
                "EMBEDDING_CACHE_PATH", cls.embedding_cache_path),
            ollama_model=os.getenv("OLLAMA_MODEL", cls.ollama_model),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", cls.ollama_base_url),
            db_path=os.getenv("CHROMA_DB_PATH", cls.db_path),
            collection_name=os.getenv("CHROMA_COLLECTION", cls.collection_name),
            chunk_size=_int_env("CHUNK_SIZE", cls.chunk_size),
            chunk_overlap=_int_env("CHUNK_OVERLAP", cls.chunk_overlap),
            top_k=_int_env("TOP_K", cls.top_k),
            max_distance=_float_env("MAX_DISTANCE", cls.max_distance),
            history_turns=_int_env("HISTORY_TURNS", cls.history_turns),
            hybrid_enabled=_bool_env("HYBRID_ENABLED", cls.hybrid_enabled),
            hybrid_alpha=_float_env("HYBRID_ALPHA", cls.hybrid_alpha),
            candidate_k=_int_env("CANDIDATE_K", cls.candidate_k),
            rerank_enabled=_bool_env("RERANK_ENABLED", cls.rerank_enabled),
            rerank_model=os.getenv("RERANK_MODEL", cls.rerank_model),
            query_rewrite_enabled=_bool_env(
                "QUERY_REWRITE_ENABLED", cls.query_rewrite_enabled),
            ollama_keep_alive=os.getenv(
                "OLLAMA_KEEP_ALIVE", cls.ollama_keep_alive),
            llm_temperature=_float_env("LLM_TEMPERATURE", cls.llm_temperature),
            llm_num_predict=_int_env("LLM_NUM_PREDICT", cls.llm_num_predict),
            stream_enabled=_bool_env("STREAM_ENABLED", cls.stream_enabled),
            max_context_chars=_int_env(
                "MAX_CONTEXT_CHARS", cls.max_context_chars),
            max_history_chars=_int_env(
                "MAX_HISTORY_CHARS", cls.max_history_chars),
            processed_manifest_path=os.getenv(
                "PROCESSED_MANIFEST_PATH", cls.processed_manifest_path),
            workspace_id=os.getenv("WORKSPACE_ID", cls.workspace_id),
            max_upload_mb=_int_env("MAX_UPLOAD_MB", cls.max_upload_mb),
            max_upload_files=_int_env(
                "MAX_UPLOAD_FILES", cls.max_upload_files),
            max_total_upload_mb=_int_env(
                "MAX_TOTAL_UPLOAD_MB", cls.max_total_upload_mb),
            max_pdf_pages=_int_env("MAX_PDF_PAGES", cls.max_pdf_pages),
            grounding_strict=_bool_env(
                "GROUNDING_STRICT", cls.grounding_strict),
            grounding_min_faithfulness=_float_env(
                "GROUNDING_MIN_FAITHFULNESS",
                cls.grounding_min_faithfulness),
            ocr_enabled=_bool_env("OCR_ENABLED", cls.ocr_enabled),
            ocr_language=os.getenv("OCR_LANGUAGE", cls.ocr_language),
            ocr_dpi=_int_env("OCR_DPI", cls.ocr_dpi),
        ).validate()


def load_settings() -> Settings:
    """Load .env if python-dotenv is installed, then read the environment."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    return Settings.from_env()
