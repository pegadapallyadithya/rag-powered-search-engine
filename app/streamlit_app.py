"""Professional Streamlit UI for the RAG-Powered Search Engine.

Layout (based on Adithya's running app, 29 Dec 2026):
  Sidebar  -> Document Manager (upload, process, indexed status, clear)
  Main     -> Title, welcome banner, stats cards, sample questions,
              chat with page-level citations + retrieved passages, footer.

Run from the project root:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

# Allow running both as `streamlit run app/streamlit_app.py` and as a module.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import streamlit as st

from dataclasses import replace

from rag.config import Settings, load_settings
from rag.evaluation import (EvalCase, answer_relevance_heuristic,
                            evaluate_retrieval, faithfulness_heuristic)
from rag.rag_pipeline import RagPipeline
from rag.vector_store import VectorStore, VectorStoreError

st.set_page_config(
    page_title="RAG-Powered Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Professional styling: indigo/slate theme, cards, pills, rounded controls.
# Colours also live in .streamlit/config.toml so widgets match the CSS.
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .stApp { background: #f8fafc; }
      .block-container { padding-top: 2.2rem; padding-bottom: 1.5rem;
                         max-width: 1150px; }
      section[data-testid="stSidebar"] {
          background: #ffffff; border-right: 1px solid #e2e8f0; }
      section[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }

      .app-title { font-size: 2.35rem; font-weight: 800; color: #0f172a;
                   letter-spacing: -0.02em; margin: 0 0 .25rem 0; }
      .app-title .accent { color: #4f46e5; }
      .app-subtitle { color: #64748b; font-size: 1.02rem; margin: 0 0 1rem 0; }

      .welcome-banner {
          background: linear-gradient(90deg, #eef2ff, #e0e7ff);
          border: 1px solid #c7d2fe; border-radius: 12px;
          padding: .85rem 1.1rem; color: #312e81; font-size: .98rem;
          margin-bottom: 1.1rem; }

      .stat-card {
          background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px;
          padding: .9rem 1rem; box-shadow: 0 1px 3px rgba(15,23,42,.05);
          min-height: 92px; }
      .stat-label { color: #64748b; font-size: .78rem; font-weight: 700;
                    text-transform: uppercase; letter-spacing: .06em; }
      .stat-value { color: #0f172a; font-size: 1.65rem; font-weight: 800;
                    line-height: 1.25; }
      .stat-note { color: #94a3b8; font-size: .82rem; }

      .status-pill { display: inline-block; padding: .22rem .7rem;
                     border-radius: 999px; font-size: .82rem; font-weight: 700; }
      .status-ready { background: #dcfce7; color: #166534; }
      .status-waiting { background: #fef3c7; color: #92400e; }

      .doc-row { background: #f1f5f9; border: 1px solid #e2e8f0;
                 border-radius: 10px; padding: .55rem .75rem;
                 margin-bottom: .45rem; font-size: .9rem; color: #1e293b;
                 word-break: break-all; }
      .source-line { color: #4f46e5; font-size: .86rem; font-weight: 600; }

      .stButton > button { border-radius: 10px; font-weight: 600; }
      .stButton > button[kind="primary"] {
          background: #4f46e5; border-color: #4f46e5; }
      .stButton > button[kind="primary"]:hover {
          background: #4338ca; border-color: #4338ca; }
      div[data-testid="stChatMessage"] {
          background: #ffffff; border: 1px solid #e2e8f0;
          border-radius: 14px; padding: .4rem .6rem; }
      div[data-testid="stChatInput"] textarea { border-radius: 12px; }

      .app-footer { margin-top: 2rem; padding-top: .9rem;
                    border-top: 1px solid #e2e8f0; color: #94a3b8;
                    font-size: .85rem; text-align: center; }
      .app-footer b { color: #64748b; }
    </style>
    """,
    unsafe_allow_html=True,
)

SAMPLE_QUESTIONS = [
    "Summarize this document in simple points.",
    "What are the key rules and numbers in this document?",
    "How many paid leave days are allowed?",
    "What is the notice period?",
]


@st.cache_resource
def get_pipeline(workspace_id: str) -> tuple[RagPipeline, VectorStore, Settings]:
    """One pipeline per workspace: separate Chroma collection, manifest
    and embedding cache, so workspaces' documents never mix. NOTE:
    workspace ID is isolation, not a login (see README)."""
    base = load_settings()
    slug = "".join(c if c.isalnum() or c in "_-" else "_"
                   for c in workspace_id.strip().lower()) or "default"
    settings = replace(
        base, workspace_id=workspace_id,
        processed_manifest_path=f"data/{slug}/processed_manifest.json",
        embedding_cache_path=f"data/{slug}/embedding_cache.json")
    store = VectorStore(settings, workspace_id=workspace_id)
    return RagPipeline(store, settings), store, settings


_base_settings = load_settings()
st.session_state.setdefault("workspace_id", _base_settings.workspace_id)
pipeline, store, settings = get_pipeline(st.session_state.workspace_id)

# ---------------- session state ----------------
st.session_state.setdefault("messages", [])
st.session_state.setdefault("documents_ready", store.count() > 0)
st.session_state.setdefault("doc_stats", None)
st.session_state.setdefault("pending_query", None)


def indexed_chunks() -> int:
    stats = st.session_state.doc_stats
    return stats["chunks"] if stats else store.count()


def passages_of(result) -> list[dict]:
    """Serialisable retrieved passages, so citations survive a rerun."""
    return [
        {"citation": c.citation, "distance": c.distance, "text": c.text}
        for c in result.sources
    ]


def render_sources(message: dict) -> None:
    if message.get("sources"):
        st.markdown(
            '<div class="source-line">📄 Sources: '
            + html.escape(" · ".join(message["sources"]))
            + "</div>",
            unsafe_allow_html=True,
        )
    if message.get("grounding"):
        verdict = message["grounding"]
        if verdict.startswith("blocked"):
            st.warning("🛡️ Hallucination check blocked the generated "
                       "answer (" + verdict + "). Showing not-found "
                       "instead of a made-up answer.")
        elif "warnings" in verdict:
            st.caption("🛡️ Grounding: " + verdict +
                       " — verify against the passages below.")
        else:
            st.caption("🛡️ Grounding: " + verdict)
    if message.get("latency_ms") is not None:
        st.caption(
            f"⏱ {message.get('timings') or str(round(message['latency_ms'])) + ' ms'}"
            f" · faithfulness (heuristic) "
            f"{message.get('faithfulness', 0):.2f} · relevance (heuristic) "
            f"{message.get('relevance', 0):.2f}")
    if message.get("passages"):
        with st.expander("🔎 View retrieved passages"):
            for i, passage in enumerate(message["passages"], start=1):
                st.markdown(
                    f"**[{i}] {passage['citation']}** "
                    f"(distance {passage['distance']:.3f})"
                )
                st.write(passage["text"])


def ask(query: str) -> None:
    """Append the question, stream a cited answer, store both.

    Step 15: tokens appear as Llama 3 generates them (st.write_stream),
    so the user reads while the model finishes; stage timings (retrieval,
    first token, LLM, total) are shown under the answer.
    """
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)
    kwargs = dict(
        history=history,
        top_k=st.session_state.get("top_k", settings.top_k),
        max_distance=st.session_state.get("max_distance",
                                           settings.max_distance),
        hybrid=st.session_state.get("hybrid", settings.hybrid_enabled),
        rerank=st.session_state.get("rerank", settings.rerank_enabled),
        rewrite=st.session_state.get("rewrite",
                                      settings.query_rewrite_enabled),
    )
    with st.chat_message("assistant"):
        try:
            if settings.stream_enabled:
                with st.spinner("🔍 Searching documents..."):
                    stream = pipeline.answer_stream(query, **kwargs)
                    first = next(stream, "")
                # write_stream renders tokens live; first token already
                # waited for retrieval, so spinner only covers searching.
                def _rest():
                    yield first
                    yield from stream
                st.write_stream(_rest())
                result = pipeline.last_answer
            else:
                with st.spinner("🔍 Searching documents and generating..."):
                    result = pipeline.answer(query, **kwargs)
                st.write(result.text)
            message = {
                "role": "assistant",
                "content": result.text,
                "sources": result.source_lines(),
                "passages": passages_of(result),
                "latency_ms": result.latency_ms,
                "timings": result.timings.summary(),
                "grounding": (result.grounding.verdict
                              if getattr(result, "grounding", None)
                              else ""),
                "faithfulness": faithfulness_heuristic(
                    result.text, [c.text for c in result.sources]),
                "relevance": answer_relevance_heuristic(query, result.text),
            }
        except VectorStoreError as exc:
            message = {"role": "assistant", "content": f"⚠️ {exc}",
                       "sources": [], "passages": []}
            st.write(message["content"])
        render_sources(message)
    st.session_state.messages.append(message)


# ---------------- sidebar: Document Manager ----------------
with st.sidebar:
    ready_sidebar = st.session_state.documents_ready
    st.markdown("## 📄 Document Manager")
    st.caption("Upload and manage your documents.")
    workspace_input = st.text_input(
        "Workspace ID (isolates your documents)",
        value=st.session_state.workspace_id,
        help="Each workspace has its own document index; documents "
             "never mix between workspaces. This is isolation, not a "
             "password — anyone who knows the ID can open it.")
    if workspace_input.strip() and \
            workspace_input.strip() != st.session_state.workspace_id:
        st.session_state.workspace_id = workspace_input.strip()
        st.session_state.messages = []
        st.session_state.doc_stats = None
        st.session_state.pop("documents_ready", None)
        st.rerun()

    if st.session_state.documents_ready:
        st.markdown(
            '<span class="status-pill status-ready">● Indexed — ready to ask</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-pill status-waiting">● No documents indexed yet</span>',
            unsafe_allow_html=True,
        )
    st.write("")

    uploaded_files = st.file_uploader(
        "Upload PDF Files",
        type=["pdf"],
        accept_multiple_files=True,
        help=(f"PDF only, max {settings.max_upload_mb} MB per file, "
              f"{settings.max_upload_files} files. "
              + ("OCR is ON for scanned PDFs." if settings.ocr_enabled
                 else "Scanned PDFs need OCR_ENABLED=true + "
                      "requirements-ocr.txt.")),
    )

    with st.expander("⚙️ Chunking / retrieval settings"):
        chunk_size = st.slider(
            "Chunk size (characters)", 300, 2000, settings.chunk_size, 50
        )
        chunk_overlap = st.slider(
            "Chunk overlap", 0, min(500, chunk_size - 50),
            settings.chunk_overlap, 10,
        )
        st.session_state["top_k"] = st.slider(
            "Top-K chunks", 1, 10, settings.top_k)
        st.session_state["max_distance"] = st.slider(
            "Similarity threshold (max distance)", 0.1, 1.5,
            settings.max_distance, 0.05,
            help="Lower = stricter. Weak matches are dropped so the app "
                 "says 'not found' instead of guessing.")
        st.session_state["hybrid"] = st.toggle(
            "Hybrid search (semantic + keyword)", settings.hybrid_enabled)
        st.session_state["rerank"] = st.toggle(
            "Reranking (cross-encoder, downloads model first use)",
            settings.rerank_enabled)
        st.session_state["rewrite"] = st.toggle(
            "Query rewriting for follow-ups", settings.query_rewrite_enabled)
        st.caption(
            f"Model: {settings.ollama_model} · "
            f"Embeddings: {settings.embedding_model}"
        )

    if uploaded_files:
        st.success(f"📚 {len(uploaded_files)} document(s) selected")
        with st.expander("View Selected Documents"):
            for f in uploaded_files:
                st.markdown(
                    f'<div class="doc-row">📄 {html.escape(f.name)}'
                    f"<br><small>{f.size / 1024:.1f} KB</small></div>",
                    unsafe_allow_html=True,
                )

        if st.button("⚙️ Process Documents", type="primary",
                     use_container_width=True):
            with st.spinner("Extracting text, chunking, embedding..."):
                # Step 15: unchanged files (same content/settings/model,
                # still indexed) are skipped - no re-extract/re-embed.
                processed = pipeline.process_pdfs(
                    [(f.name, f.getvalue()) for f in uploaded_files],
                    chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            for error in processed.errors:
                st.error(error)
            if processed.chunks:
                st.session_state.documents_ready = True
                st.session_state.doc_stats = {
                    "files": processed.files,
                    "pages": processed.pages,
                    "chunks": processed.chunks,
                    "names": processed.names,
                }
                if processed.skipped_unchanged:
                    st.info("♻️ Skipped unchanged (already indexed): "
                            + ", ".join(processed.skipped_unchanged))
                st.caption(f"⏱ {processed.timings.summary()}")
                if processed.errors:
                    st.warning("Some files failed; the rest were processed.")
                else:
                    st.success("Documents processed successfully!")
                st.rerun()

    if st.session_state.documents_ready:
        st.divider()
        stats = st.session_state.doc_stats
        if stats:
            st.success(
                f"🟢 {stats['files']} file(s) · {stats['pages']} pages · "
                f"{stats['chunks']} chunks indexed"
            )
        else:
            st.success(f"🟢 {store.count()} chunks already indexed")

        if st.button("📝 Summarize Documents", use_container_width=True):
            with st.spinner("Generating summary..."):
                try:
                    result = pipeline.summarize()
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": "📝 **Summary**\n\n" + result.text,
                            "sources": result.source_lines(),
                            "passages": passages_of(result),
                        }
                    )
                except VectorStoreError as exc:
                    st.error(str(exc))
            st.rerun()

        if st.button("💬 Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    indexed_docs = store.list_documents() if ready_sidebar else {}
    if indexed_docs:
        st.divider()
        st.markdown("**🗂️ Indexed documents**")
        for name, n in indexed_docs.items():
            st.caption(f"📄 {name} — {n} chunks")
        to_delete = st.selectbox("Delete one document",
                                 ["—"] + list(indexed_docs))
        if to_delete != "—" and st.button(
                f"🗑️ Delete {to_delete}", use_container_width=True):
            removed = store.delete_document(to_delete)
            st.success(f"Deleted {removed} chunks of {to_delete}.")
            if store.count() == 0:
                st.session_state.documents_ready = False
                st.session_state.doc_stats = None
            st.rerun()

    st.divider()
    if st.button("🗑️ Clear Documents", use_container_width=True):
        if store.clear():
            st.session_state.messages = []
            st.session_state.documents_ready = False
            st.session_state.doc_stats = None
            st.success("Documents and chat cleared.")
            st.rerun()
        else:
            st.warning("No documents found to clear.")

    st.caption(
        f"Embeddings: {settings.embedding_model} · "
        f"LLM: {settings.ollama_model} (Ollama, local)"
    )

# ---------------- main: title + welcome ----------------
st.markdown(
    '<div class="app-title">🔍 RAG-Powered <span class="accent">Search Engine</span></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="app-subtitle">Upload one or more PDF documents and ask '
    "questions using AI — every answer cites its source page.</p>",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="welcome-banner">👋 <b>Welcome!</b> Upload your PDF documents '
    "from the sidebar, click <b>Process Documents</b>, and start asking "
    "questions.</div>",
    unsafe_allow_html=True,
)

# ---------------- stats cards ----------------
stats = st.session_state.doc_stats or {}
ready = st.session_state.documents_ready
cards = [
    ("📄 Documents", str(stats.get("files", "—")),
     ", ".join(stats.get("names", [])) or "No file processed yet"),
    ("📑 Pages", str(stats.get("pages", "—")), "Extracted page by page"),
    ("🧩 Chunks Indexed", str(indexed_chunks() if ready else 0),
     f"Chunk {settings.chunk_size} / overlap {settings.chunk_overlap}"),
    ("🟢 Status" if ready else "🟡 Status",
     "Ready" if ready else "Waiting",
     "Indexed in ChromaDB" if ready else "Upload + Process to start"),
]
for column, (label, value, note) in zip(st.columns(4), cards):
    with column:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">{label}</div>'
            f'<div class="stat-value">{html.escape(value)}</div>'
            f'<div class="stat-note">{html.escape(note)}</div></div>',
            unsafe_allow_html=True,
        )
st.write("")

# ---------------- sample questions ----------------
if ready:
    st.markdown("**💡 Try a sample question**")
    for column, question in zip(st.columns(len(SAMPLE_QUESTIONS)),
                                SAMPLE_QUESTIONS):
        with column:
            if st.button(question, use_container_width=True):
                st.session_state.pending_query = question
                st.rerun()
    st.write("")

# ---------------- chat ----------------
if not ready and not st.session_state.messages:
    st.info(
        "👋 Upload PDFs from the sidebar, click **Process Documents**, "
        "then ask questions."
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        render_sources(message)

query = st.chat_input("Ask a question about your documents...")
if st.session_state.pending_query:
    query, st.session_state.pending_query = st.session_state.pending_query, None

if query:
    if not ready:
        st.warning("📄 Please upload and process documents first.")
    else:
        ask(query)
        st.rerun()  # redraw history cleanly with sources/passages attached

# ---------------- evaluation dashboard ----------------
with st.expander("📊 Evaluation dashboard"):
    st.caption(
        "Retrieval quality = are the CORRECT chunks retrieved and ranked "
        "well (Precision/Recall/Hit/nDCG@K, MRR), measured exact against "
        "the relevant pages you label below (one per line: question | "
        "filename|page). Out-of-scope questions should retrieve nothing. "
        "Faithfulness / "
        "relevance shown under each answer are token-overlap heuristics, "
        "not an LLM judge.")
    labelled = st.text_area(
        "Labelled cases",
        "How many paid leave days are allowed? | "
        "1-sample-company-policy.pdf|1\n"
        "What is the notice period? | 1-sample-company-policy.pdf|2",
        height=90)
    eval_k = st.slider("K for Precision@K / Recall@K", 1, 10,
                       settings.top_k, key="eval_k")
    if st.button("▶️ Run retrieval evaluation", disabled=not ready):
        cases = []
        for line in labelled.splitlines():
            if "|" in line:
                question, _, key = line.rpartition("|")
                # key may itself contain | (filename|page): split once
                parts = line.rsplit("|", 2)
                if len(parts) == 3:
                    cases.append(EvalCase(
                        parts[0].strip(),
                        {f"{parts[1].strip()}|{parts[2].strip()}"}))
        if cases:
            report = evaluate_retrieval(
                cases,
                lambda q, k: pipeline.retrieve(
                    q, top_k=k,
                    max_distance=st.session_state.get(
                        "max_distance", settings.max_distance),
                    hybrid=st.session_state.get("hybrid", True)),
                k=eval_k)
            cols = st.columns(4)
            cols[0].metric(f"Precision@{eval_k}",
                           f"{report.precision_at_k:.2f}")
            cols[1].metric(f"Recall@{eval_k}", f"{report.recall_at_k:.2f}")
            cols[2].metric("MRR", f"{report.mrr:.2f}")
            cols[3].metric(f"Hit@{eval_k}", f"{report.hit_at_k:.2f}")
            cols = st.columns(4)
            cols[0].metric(f"nDCG@{eval_k}", f"{report.ndcg_at_k:.2f}")
            cols[1].metric("Out-of-scope correct",
                           f"{report.unanswerable_accuracy:.2f}")
            cols[2].metric("Avg latency", f"{report.avg_latency_ms:.0f} ms")
            cols[3].metric("Cases", str(report.cases))
            st.dataframe(report.per_case, use_container_width=True)
        else:
            st.warning("Add at least one labelled case.")

# ---------------- footer ----------------
st.markdown(
    '<div class="app-footer"><b>RAG-Powered Search Engine</b> · '
    "Python · Streamlit · LangChain · ChromaDB · "
    "sentence-transformers (all-MiniLM-L6-v2) · Ollama + Llama 3 · PyPDF"
    "<br>Runs fully locally — your documents never leave this machine.</div>",
    unsafe_allow_html=True,
)
