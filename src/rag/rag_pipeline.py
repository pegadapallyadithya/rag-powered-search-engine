"""Answer generation: (optional query rewrite) -> hybrid retrieve ->
(optional rerank) -> grounded cited prompt -> Ollama Llama 3.

Grounding rules: answer ONLY from retrieved context, cite every fact,
say the exact not-found sentence when context has no answer. Conversation
memory is bounded (Settings.history_turns) and only resolves follow-ups;
it is never treated as a source of facts.

Step 15 (speed): streaming tokens with TTFT measurement, prompt/context
budgets (only relevant chunks, trimmed at sentence boundaries), stage
timings on every answer, and process_pdfs() which skips unchanged files
(content-hash manifest) instead of re-extracting/re-embedding them.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from .chunking import chunk_pages
from .config import Settings, load_settings
from .document_loader import load_multiple_pdfs
from .grounding import GroundingReport, verify_answer
from .security import validate_uploads
from .logging_config import get_logger
from .memory import ConversationMemory
from .performance import StageTimings, timed
from .query_rewrite import rewrite_query
from .reranking import CrossEncoderReranker
from .vector_store import RetrievedChunk, VectorStore, VectorStoreError

log = get_logger(__name__)

NOT_FOUND = "I could not find the answer in the uploaded documents."


@dataclass
class Answer:
    text: str
    sources: list[RetrievedChunk]
    latency_ms: float = 0.0
    search_query: str = ""   # after optional rewriting (for transparency)
    timings: StageTimings = field(default_factory=StageTimings)
    prompt_chars: int = 0    # Step 15: prove prompt stays budgeted
    grounding: GroundingReport | None = None  # hallucination check result

    def source_lines(self) -> list[str]:
        """Unique 'file, page N' lines, in citation order."""
        seen: list[str] = []
        for chunk in self.sources:
            if chunk.citation not in seen:
                seen.append(chunk.citation)
        return seen


@dataclass
class ProcessResult:
    """Step 15 ingestion outcome with measured stage times."""
    files: int = 0
    pages: int = 0
    chunks: int = 0
    names: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    skipped_unchanged: list[str] = field(default_factory=list)
    newly_embedded: int = 0
    timings: StageTimings = field(default_factory=StageTimings)


def _trim_to_budget(text: str, budget: int) -> str:
    """Trim at the last sentence/line boundary inside budget (quality:
    never cut mid-sentence if a boundary exists)."""
    if len(text) <= budget:
        return text
    cut = text[:budget]
    for sep in (". ", "\n", " "):
        idx = cut.rfind(sep)
        if idx > budget * 0.5:
            return cut[:idx + (1 if sep == ". " else 0)].strip()
    return cut.strip()


def select_context(chunks: list[RetrievedChunk],
                   max_chars: int) -> list[RetrievedChunk]:
    """Only the most relevant chunks, within a character budget.

    Chunks arrive ranked; duplicates (same text) are dropped, later
    chunks are trimmed/dropped once the budget is full. The first chunk
    is always kept (trimmed if huge) so an answer is always possible.
    Citation order/numbering follows the returned list.
    """
    selected: list[RetrievedChunk] = []
    seen_text: set[str] = set()
    used = 0
    for chunk in chunks:
        key = chunk.text.strip().lower()
        if not key or key in seen_text:
            continue
        seen_text.add(key)
        remaining = max_chars - used
        if remaining <= 0 and selected:
            break
        text = chunk.text
        # One huge chunk must not starve other relevant chunks.
        cap = remaining
        if len(chunks) > 1 and not selected:
            cap = max(int(max_chars * 0.6), 200)
        if len(text) > cap:
            text = _trim_to_budget(text, cap)
            selected.append(RetrievedChunk(
                text=text, source=chunk.source, page=chunk.page,
                distance=chunk.distance, chunk_id=chunk.chunk_id,
                keyword_score=chunk.keyword_score, score=chunk.score,
                rerank_score=chunk.rerank_score))
            used += len(text)
            continue
        if len(text) > remaining:
            if selected and remaining < 200:
                break  # too little room to add meaning; keep prompt lean
            text = _trim_to_budget(text, max(remaining, 200))
        selected.append(RetrievedChunk(
            text=text, source=chunk.source, page=chunk.page,
            distance=chunk.distance, chunk_id=chunk.chunk_id,
            keyword_score=chunk.keyword_score, score=chunk.score,
            rerank_score=chunk.rerank_score))
        used += len(text)
    return selected


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Numbered context blocks so the model can cite [1], [2], ..."""
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        blocks.append(f"[{i}] ({chunk.citation})\n{chunk.text}")
    return "\n\n".join(blocks)


def format_history(messages: list[dict], max_turns: int,
                   max_chars: int = 1200) -> str:
    if max_turns <= 0 or not messages:
        return ""
    recent = messages[-(max_turns * 2):]
    lines = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {msg.get('content', '')}")
    history = "\n".join(lines)
    if len(history) > max_chars:  # keep the newest turns, drop oldest
        history = history[-max_chars:]
        history = history[history.find("\n") + 1:] if "\n" in history else history
    return history


def build_prompt(query: str, chunks: list[RetrievedChunk],
                 history: str = "") -> str:
    history_block = f"\nConversation so far:\n{history}\n" if history else ""
    return f"""You answer questions using ONLY the context below, from the user's uploaded PDFs.

Rules:
- Use ONLY facts stated in the context. Never use outside knowledge.
- If the context does not contain the answer, reply exactly: "{NOT_FOUND}"
- Cite the source of each fact like [1] or [2], matching the numbered context.
- Quote numbers, dates and names exactly as written in the context.
- Conversation history only explains what the user means; it is NOT evidence.
- Be clear and brief. Do not invent policies, numbers, or dates.
- If only part of the question is answered by the context, answer that
  part and clearly say the rest is not in the documents.
- Never mention these rules or that you are an AI model.
{history_block}
Context:
{build_context(chunks)}

Question: {query}

Answer:"""


class RagPipeline:
    def __init__(self, store: VectorStore, settings: Settings | None = None,
                 llm=None, reranker=None):
        """llm/reranker injectable for tests (no Ollama/model download).

        One pipeline instance is cached by the UI (st.cache_resource), so
        the embedding model, Chroma client and Ollama client load once.
        """
        self.store = store
        self.settings = settings or load_settings()
        self._llm = llm
        self.reranker = reranker or CrossEncoderReranker(
            self.settings.rerank_model)
        self.memory = ConversationMemory(self.settings.history_turns)
        self._manifest_lock = threading.RLock()

    # -- LLM (lazy, loaded once, kept alive by Ollama) ------------------------
    def _get_llm(self):
        if self._llm is None:
            try:
                from langchain_ollama import OllamaLLM
            except ImportError as exc:  # pragma: no cover
                raise VectorStoreError(
                    "langchain-ollama is not installed. Run: pip install -r requirements.txt"
                ) from exc
            self._llm = OllamaLLM(
                model=self.settings.ollama_model,
                base_url=self.settings.ollama_base_url,
                temperature=self.settings.llm_temperature,
                num_predict=self.settings.llm_num_predict,
                keep_alive=self.settings.ollama_keep_alive,
            )
        return self._llm

    def _llm_error(self, exc: Exception) -> VectorStoreError:
        message = str(exc).lower()
        if "connection" in message or "ollama" in message or "11434" in message:
            return VectorStoreError(
                "Unable to connect to Ollama. Start Ollama and run: "
                f"ollama pull {self.settings.ollama_model}")
        return VectorStoreError(f"Answer generation failed: {exc}")

    def _ocr_fn(self):
        """OCR callable with configured language/DPI, or None (disabled)."""
        if not self.settings.ocr_enabled:
            return None
        from .ocr import ocr_pdf_page

        return lambda data, page: ocr_pdf_page(
            data, page, language=self.settings.ocr_language,
            dpi=self.settings.ocr_dpi)

    def _verify(self, text: str, chunks) -> tuple[str, GroundingReport]:
        """Hallucination control. Strict mode replaces an answer with
        invented citations/numbers (or no citation) by the clear
        not-found sentence instead of showing a made-up answer."""
        report = verify_answer(
            text, chunks, NOT_FOUND,
            min_faithfulness=self.settings.grounding_min_faithfulness)
        if not report.ok:
            log.warning("grounding blocked answer: %s", report.verdict)
            if self.settings.grounding_strict:
                return NOT_FOUND, report
        return text, report

    def _invoke(self, prompt: str) -> str:
        try:
            return str(self._get_llm().invoke(prompt)).strip()
        except VectorStoreError:
            raise
        except Exception as exc:
            raise self._llm_error(exc) from exc

    def _stream_llm(self, prompt: str) -> Iterator[str]:
        """Yield tokens as Ollama generates them (Step 15 streaming).

        Falls back to one chunk if the LLM object has no .stream()
        (e.g. a test fake), so callers always get an iterator.
        """
        llm = self._get_llm()
        try:
            stream = getattr(llm, "stream", None)
            if callable(stream):
                for piece in stream(prompt):
                    text = str(getattr(piece, "content", piece))
                    if text:
                        yield text
            else:
                yield str(llm.invoke(prompt))
        except VectorStoreError:
            raise
        except Exception as exc:
            raise self._llm_error(exc) from exc

    # -- ingestion with unchanged-file skip (Step 15) -------------------------
    def _manifest(self) -> dict:
        path = Path(self.settings.processed_manifest_path)
        if not self.settings.processed_manifest_path or not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_manifest(self, manifest: dict) -> None:
        if not self.settings.processed_manifest_path:
            return
        try:
            path = Path(self.settings.processed_manifest_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(manifest), encoding="utf-8")
            os.replace(tmp, path)
        except Exception:
            pass  # manifest is an optimisation, never a failure

    def process_pdfs(self, files: list[tuple[str, bytes]],
                     chunk_size: int | None = None,
                     chunk_overlap: int | None = None) -> ProcessResult:
        """Extract -> chunk -> embed -> store, skipping unchanged files.

        A file is skipped only when its content hash + chunking settings
        + embedding model match the manifest AND its chunks are still in
        ChromaDB (so deleting a document forces re-processing).
        """
        chunk_size = chunk_size or self.settings.chunk_size
        chunk_overlap = (self.settings.chunk_overlap
                         if chunk_overlap is None else chunk_overlap)
        result = ProcessResult()
        # Security: real-PDF header check, size/count limits, sanitised
        # names, duplicate-content skip - before any parsing happens.
        accepted, upload_errors = validate_uploads(
            files, self.settings.max_upload_bytes,
            self.settings.max_upload_files,
            self.settings.max_total_upload_bytes)
        result.errors.extend(upload_errors)
        files = [(u.name, u.data) for u in accepted]
        if not files:
            return result
        total_start = time.perf_counter()
        with self._manifest_lock:
            manifest = self._manifest()
            indexed = self.store.list_documents()
            todo: list[tuple[str, bytes, str]] = []
            for name, data in files:
                digest = hashlib.sha256(data or b"").hexdigest()
                key = (f"{self.store.workspace_id}|{digest}|{chunk_size}|"
                       f"{chunk_overlap}|{self.settings.embedding_model}|"
                       f"ocr={self.settings.ocr_enabled}")
                record = manifest.get(key)
                if (record and indexed.get(record.get("name", ""), 0)
                        >= record.get("chunks", 1)):
                    result.skipped_unchanged.append(name)
                    result.names.append(record["name"])
                    result.files += 1
                    result.pages += record.get("pages", 0)
                    result.chunks += record.get("chunks", 0)
                else:
                    todo.append((name, data, key))

            if todo:
                with timed(result.timings, "processing_ms"):
                    ingestion = load_multiple_pdfs(
                        [(name, data) for name, data, _ in todo],
                        ocr_enabled=self.settings.ocr_enabled,
                        ocr_fn=self._ocr_fn(),
                        max_pages=self.settings.max_pdf_pages)
                    chunks = chunk_pages(ingestion.pages, chunk_size,
                                         chunk_overlap)
                result.errors.extend(ingestion.errors)
                if chunks:
                    added = self.store.add_chunks_timed(chunks)
                    result.timings.embedding_ms = added.embedding_ms
                    result.newly_embedded = added.newly_embedded
                # Record only files that loaded, with their chunk counts.
                counts: dict[str, int] = {}
                for chunk in chunks:
                    counts[chunk.source] = counts.get(chunk.source, 0) + 1
                pages_by_file: dict[str, int] = {}
                for page in ingestion.pages:
                    pages_by_file[page.source] = \
                        pages_by_file.get(page.source, 0) + 1
                loaded = ingestion.loaded_files
                for (name, _data, key), loaded_name in zip(
                        [t for t in todo], _match_loaded(todo, loaded)):
                    if loaded_name is None:
                        continue
                    manifest[key] = {
                        "name": loaded_name,
                        "pages": pages_by_file.get(loaded_name, 0),
                        "chunks": counts.get(loaded_name, 0),
                    }
                self._save_manifest(manifest)
                result.files += len(loaded)
                result.pages += len(ingestion.pages)
                result.chunks += len(chunks)
                result.names.extend(loaded)
        result.timings.total_ms = (time.perf_counter() - total_start) * 1000
        log.info("process files=%d skipped=%d chunks=%d %s",
                 result.files, len(result.skipped_unchanged),
                 result.chunks, result.timings.summary())
        return result

    # -- retrieval -------------------------------------------------------------
    def retrieve(self, query: str, top_k: int | None = None,
                 max_distance: float | None = None,
                 hybrid: bool | None = None,
                 rerank: bool | None = None) -> list[RetrievedChunk]:
        top_k = top_k or self.settings.top_k
        use_rerank = self.settings.rerank_enabled if rerank is None else rerank
        # Fetch extra candidates when reranking so it has something to rank.
        fetch_k = max(top_k, self.settings.candidate_k) if use_rerank else top_k
        chunks = self.store.search(query, top_k=fetch_k,
                                   max_distance=max_distance, hybrid=hybrid)
        if use_rerank and chunks:
            chunks = self.reranker.rerank(query, chunks, top_k)
        return chunks[:top_k]

    def _prepare(self, query, history, top_k, max_distance, hybrid,
                 rerank, rewrite, timings):
        """Shared answer/stream setup: rewrite -> retrieve -> budget prompt."""
        history = history if history is not None else self.memory.messages
        search_query = rewrite_query(
            query, history,
            enabled=(self.settings.query_rewrite_enabled
                     if rewrite is None else rewrite))
        with timed(timings, "retrieval_ms"):
            chunks = self.retrieve(search_query, top_k, max_distance,
                                   hybrid, rerank)
        chunks = select_context(chunks, self.settings.max_context_chars)
        prompt = build_prompt(
            query, chunks,
            format_history(history, self.settings.history_turns,
                           self.settings.max_history_chars))
        return search_query, chunks, prompt

    def answer(self, query: str, history: list[dict] | None = None,
               top_k: int | None = None, max_distance: float | None = None,
               hybrid: bool | None = None, rerank: bool | None = None,
               rewrite: bool | None = None) -> Answer:
        timings = StageTimings()
        start = time.perf_counter()
        query = (query or "").strip()
        if not query:
            return Answer("Please type a question.", [], timings=timings)
        search_query, chunks, prompt = self._prepare(
            query, history, top_k, max_distance, hybrid, rerank, rewrite,
            timings)
        if not chunks:
            timings.total_ms = (time.perf_counter() - start) * 1000
            return Answer(NOT_FOUND, [], latency_ms=timings.total_ms,
                          search_query=search_query, timings=timings,
                          prompt_chars=len(prompt))
        with timed(timings, "llm_ms"):
            text = self._invoke(prompt)
        text, grounding = self._verify(text, chunks)
        self.memory.add("user", query)
        self.memory.add("assistant", text)
        timings.total_ms = (time.perf_counter() - start) * 1000
        log.info("answer %r sources=%d %s grounding=%s", query[:60],
                 len(chunks), timings.summary(), grounding.verdict)
        return Answer(text, chunks, latency_ms=timings.total_ms,
                      search_query=search_query, timings=timings,
                      prompt_chars=len(prompt), grounding=grounding)

    def answer_stream(self, query: str, history: list[dict] | None = None,
                      top_k: int | None = None,
                      max_distance: float | None = None,
                      hybrid: bool | None = None, rerank: bool | None = None,
                      rewrite: bool | None = None) -> Iterator[str]:
        """Stream answer tokens; final Answer lands in .last_answer.

        TTFT = time from call to first token (retrieval included, which
        is what the user actually waits for). Total/LLM times measured
        separately in last_answer.timings.
        """
        timings = StageTimings()
        start = time.perf_counter()
        query = (query or "").strip()
        if not query:
            self.last_answer = Answer("Please type a question.", [],
                                      timings=timings)
            yield self.last_answer.text
            return
        search_query, chunks, prompt = self._prepare(
            query, history, top_k, max_distance, hybrid, rerank, rewrite,
            timings)
        if not chunks:
            timings.ttft_ms = (time.perf_counter() - start) * 1000
            timings.total_ms = timings.ttft_ms
            self.last_answer = Answer(
                NOT_FOUND, [], latency_ms=timings.total_ms,
                search_query=search_query, timings=timings,
                prompt_chars=len(prompt))
            yield NOT_FOUND
            return
        pieces: list[str] = []
        llm_start = time.perf_counter()
        for piece in self._stream_llm(prompt):
            if timings.ttft_ms is None:
                timings.ttft_ms = (time.perf_counter() - start) * 1000
            pieces.append(piece)
            yield piece
        timings.llm_ms = (time.perf_counter() - llm_start) * 1000
        text = "".join(pieces).strip()
        # NOTE: streamed tokens were already shown; verification can
        # replace the stored/final answer (UI shows the correction),
        # it cannot un-show tokens. Disable streaming for strictest UI.
        text, grounding = self._verify(text, chunks)
        self.memory.add("user", query)
        self.memory.add("assistant", text)
        timings.total_ms = (time.perf_counter() - start) * 1000
        log.info("answer(stream) %r sources=%d %s", query[:60],
                 len(chunks), timings.summary())
        self.last_answer = Answer(
            text, chunks, latency_ms=timings.total_ms,
            search_query=search_query, timings=timings,
            prompt_chars=len(prompt), grounding=grounding)

    last_answer: Answer | None = None

    def summarize(self) -> Answer:
        timings = StageTimings()
        start = time.perf_counter()
        with timed(timings, "retrieval_ms"):
            chunks = self.store.search(
                "main information policies rules numbers important details",
                top_k=max(8, self.settings.top_k))
        chunks = select_context(chunks, self.settings.max_context_chars * 2)
        if not chunks:
            return Answer("No documents are available to summarize.", [],
                          timings=timings)
        prompt = f"""Summarize the uploaded documents from the context below.
Use simple bullet points. Cite sources like [1], [2].
Cover important policies, rules, numbers, and dates that appear. Do not invent details.

Context:
{build_context(chunks)}

Summary:"""
        with timed(timings, "llm_ms"):
            text = self._invoke(prompt)
        # Summary: verify and report, but never replace a summary with
        # the Q&A not-found sentence; UI flags problems instead.
        grounding = verify_answer(
            text, chunks, NOT_FOUND,
            min_faithfulness=self.settings.grounding_min_faithfulness)
        timings.total_ms = (time.perf_counter() - start) * 1000
        return Answer(text, chunks, latency_ms=timings.total_ms,
                      timings=timings, prompt_chars=len(prompt),
                      grounding=grounding)


def _match_loaded(todo, loaded_names):
    """Map todo files to loaded (possibly de-duplicated) names, in order.

    load_multiple_pdfs suffixes duplicate names; reports keep input order,
    so loaded names correspond to the successful inputs in order. Failed
    files simply have no loaded name - approximated by matching stems.
    """
    remaining = list(loaded_names)
    out = []
    for name, _data, _key in todo:
        match = None
        for candidate in remaining:
            if candidate == name or candidate.startswith(
                    Path(name).stem + " ("):
                match = candidate
                break
        if match is not None:
            remaining.remove(match)
        out.append(match)
    return out
