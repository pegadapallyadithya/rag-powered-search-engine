# RAG Document Search Engine


## ▶ START HERE (open in VS Code)

1. Open this folder in VS Code (`File > Open Folder`).
2. Read code in this order — each file is one step:
   `src/rag/config.py` (0 Settings) → `document_loader.py` (1 PDF Loader) →
   `chunking.py` (2 Chunking) → `vector_store.py` (3 Embeddings + ChromaDB) →
   `rag_pipeline.py` (4 Answer) → `app/streamlit_app.py` (UI).
3. Run: double-click `run_app.bat` (Windows), or see Setup/Run below.
   In VS Code you can also press F5 → "Run RAG App (Streamlit)".

Upload PDF documents and ask questions about them. The app retrieves the
most relevant passages with semantic search and generates answers with
**page-level source citations** — so every answer can be checked against
the original document.

> Origin: built first as an internal proof-of-concept during an AI Engineer
> internship at Rubixe (Apr–Oct 2026). This is the improved local version:
> better chunking, metadata/citations, chat history, error handling, tests.
> It runs fully locally — no cloud API. Docker deployment is included
> (app + Ollama) for when you want to host it.

![UI preview](docs/screenshots/ui-preview.png)
*UI preview - real screenshot of the Streamlit app.*

## Features

- 📄 Upload **multiple PDFs** at once; per-file error reporting
  (empty, corrupted, password-protected, or scanned/image PDFs)
- ✂️ Configurable chunking (default **900 chars, 150 overlap**) with
  source-file + page-number metadata on every chunk
- 🔍 Semantic search in **ChromaDB** (cosine similarity) with a distance
  threshold, so weak matches are dropped instead of guessed from
- 💬 Chat interface with **conversation history** (follow-up questions work)
- 📌 Answers cite sources like `[1]`, with a Sources line
  (`policy.pdf, page 4`) and an expandable view of retrieved passages
- 📝 One-click document summary with citations
- 🖥️ Professional UI: **Document Manager** sidebar with indexed-status
  pill, stats cards (documents / pages / chunks / status), sample-question
  buttons, indigo theme (`.streamlit/config.toml` + CSS), tech-stack footer
- 🧹 Clear chat / clear documents; re-processing a file replaces its
  chunks instead of duplicating them (deterministic chunk IDs)
- ⚙️ All settings via `.env` (see `.env.example`)

## Tech Stack

| Part | Technology |
|---|---|
| UI | Streamlit |
| PDF reading | PyPDF |
| Text splitting | LangChain (`RecursiveCharacterTextSplitter`) |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector database | ChromaDB (persistent, local) |
| LLM | Ollama + Llama 3 (local) |
| Language | Python 3.10+ |

## Architecture

```text
PDF upload (multiple files)
        │
        ▼
PyPDF text extraction  ── keeps page numbers
        │
        ▼
Chunking (900 chars / 150 overlap)  ── metadata: source, page, chunk index
        │
        ▼
Embeddings (all-MiniLM-L6-v2)
        │
        ▼
ChromaDB (persistent local store)
        │
        ▼  question + chat history
Semantic search (top-k, distance-filtered)
        │
        ▼
Numbered context [1] [2] ...  ──►  Llama 3 via Ollama
        │
        ▼
Answer with citations + source pages + retrieved passages
```

## Project Structure

```text
rag-improved/
├── README.md               # START HERE
├── requirements.txt        # pip install -r requirements.txt
├── requirements-ocr.txt    # OPTIONAL scanned-PDF OCR dependencies
├── Dockerfile / docker-compose.yml  # deployment (app + Ollama)
├── .env.example            # copy to .env to change settings
├── run_app.bat             # Windows: double-click to run
├── .vscode/                # VS Code settings + F5 launch configs
├── .streamlit/config.toml  # indigo theme
├── app/
│   └── streamlit_app.py    # UI only (Document Manager + chat)
├── src/rag/                # the engine, read in step order
│   ├── config.py           # STEP 0 settings from .env, validated
│   ├── document_loader.py  # STEP 1 PDF -> page text + metadata
│   ├── chunking.py         # STEP 2 pages -> metadata-rich chunks
│   ├── embeddings.py       # STEP 3 batch embeddings + cache
│   ├── vector_store.py     # STEP 4 ChromaDB storage + hybrid search
│   ├── retrieval.py        # keyword (BM25-style) + fusion scores
│   ├── reranking.py        # optional cross-encoder reranker (off)
│   ├── query_rewrite.py    # optional follow-up rewriting (off)
│   ├── memory.py           # bounded conversation memory
│   ├── evaluation.py       # Precision/Recall/Hit/nDCG@K, MRR, latency
│   ├── grounding.py        # hallucination check vs retrieved context
│   ├── security.py         # upload validation + workspace isolation
│   ├── ocr.py              # optional scanned-PDF OCR (off by default)
│   ├── logging_config.py   # central logging (LOG_LEVEL)
│   └── rag_pipeline.py     # grounded prompt, citations, summary
├── examples/
│   └── demo_step1_loader.py  # see Step 1 output without the UI
│   ├── demo_step2_chunking.py # see Step 2 chunks + metadata
│   ├── demo_step3_embeddings.py # see Step 3 embedded chunks
│   └── benchmark_performance.py # Step 15 measured timings
├── tests/                  # unit tests (no Ollama needed)
├── evaluation/eval_questions.json
├── docs/screenshots/
└── data/                   # ChromaDB is created here at runtime
```

## Step 1 — Document Ingestion (PDF Loader)

`src/rag/document_loader.py` loads **multiple PDFs at once**
(`load_multiple_pdfs`) and outputs **every page** as
`PageText(document name, page number, extracted text)`.
Empty, corrupted, password-protected, and scanned/image PDFs produce a
clear per-file error in the report — the other PDFs still load.
Duplicate file names are kept separate (`policy.pdf`, `policy (2).pdf`).

See it without the UI:

```bash
python examples/demo_step1_loader.py your.pdf another.pdf
# OK    policy.pdf: 2/2 pages extracted
# [policy.pdf | page 1 | 812 chars] Leave policy ...
```

## Step 2 — Text Preprocessing and Intelligent Chunking

`src/rag/chunking.py` takes Step 1 pages and prepares them for embeddings:

1. **Clean** (`clean_text`): removes extra spaces/tabs, excess blank lines,
   control/zero-width characters, and joins words hyphen-split across
   lines — words, numbers, punctuation and paragraphs are kept.
2. **Split** at natural boundaries (paragraph → line → sentence → word)
   with LangChain's `RecursiveCharacterTextSplitter`.
3. **Configurable**: chunk size / overlap via `.env` (`CHUNK_SIZE`,
   `CHUNK_OVERLAP`) or the UI sliders. Default **900 / 150** characters —
   about one paragraph per chunk, overlap keeps boundary context.
4. **Metadata on every chunk**: PDF filename, page number, chunk index,
   and a unique deterministic chunk ID (re-processing replaces, not
   duplicates). Pages are chunked separately, so page citations stay exact.
5. **No empty/duplicate chunks**: blank pages produce nothing; exact
   duplicates on the same page (repeated headers) are kept once.

See it without the UI:

```bash
python examples/demo_step2_chunking.py your.pdf another.pdf
# 6 pages -> 6 chunks (900/150)
# [policy.pdf | page 1 | chunk 0 | 516 chars | policy.pdf-p1-0-...]
```


## Step 3 — Embedding Generation

`src/rag/embeddings.py` converts every Step 2 chunk into a vector with
Sentence Transformers **`all-MiniLM-L6-v2`** (unchanged model, 384
dimensions, configurable via `EMBEDDING_MODEL`):

1. **Batch processing** (`EMBEDDING_BATCH_SIZE`, default 32) — one model
   call per batch, not per chunk.
2. **Correspondence guaranteed** — output `EmbeddedChunk` carries chunk ID,
   original text, embedding vector, PDF filename and page number together.
3. **Empty/error handling** — empty chunks are skipped and reported; if a
   batch fails, chunks retry one by one so only the bad chunk is reported.
4. **Consistent dimensions** — every vector is validated (numeric, finite,
   same dimension as the model); wrong-size vectors are rejected.
5. **No re-embedding unchanged documents** — disk cache
   (`data/embedding_cache.json`, keyed by model + text) plus Step 4 skips
   chunk IDs already stored with the current model.
6. Vectors are L2-normalised for cosine search in ChromaDB (Step 4).

```bash
python examples/demo_step3_embeddings.py your.pdf another.pdf
# 6 pages -> 6 chunks -> 6 embedded (all-MiniLM-L6-v2, dimension=384, ...)
```

## Step 4+ — Storage, hybrid retrieval, answers, evaluation

- **Vector DB** (`vector_store.py`): persistent ChromaDB, one collection
  per workspace/user for isolation, add/upsert, `list_documents()`,
  `delete_document(name)`, `clear()`.
- **Retrieval**: semantic search with top-K + similarity threshold
  (`TOP_K`, `MAX_DISTANCE`); **hybrid** keyword (BM25-style) + semantic
  fusion (`HYBRID_ENABLED`, `HYBRID_ALPHA`) so exact terms/numbers are
  found too. Weak matches are dropped → honest "not found".
- **Optional, off by default**: cross-encoder **reranking**
  (`RERANK_ENABLED`, downloads a model; failure keeps retrieval order)
  and rule-based **query rewriting** for follow-ups
  (`QUERY_REWRITE_ENABLED`).
- **Answers**: Ollama Llama 3, grounded prompt (context only, cite every
  fact `[1]`, exact not-found sentence), bounded conversation memory,
  page-level citations + retrieved passages in the UI.
- **Evaluation** (`evaluation.py` + UI dashboard): exact Precision@K,
  Recall@K, MRR and latency against labelled relevant pages;
  faithfulness/relevance are labelled token-overlap **heuristics**, not
  an LLM judge.
- **UI settings**: chunk size/overlap, top-K, threshold, hybrid/rerank/
  rewrite toggles, per-document delete, evaluation dashboard.
- **Logging**: `LOG_LEVEL` env; search/answer/delete events logged.


## Step 15 — Response Speed & Performance

Accuracy first: no threshold/top-K quality cuts. Speed comes from not
redoing work and from streaming.

- **Skip unchanged PDFs**: content-hash manifest
  (`data/processed_manifest.json`, keyed by file hash + chunk settings +
  embedding model). Re-uploading the same PDF does no extraction,
  chunking or embedding - verified its chunks are still in ChromaDB, so
  deleting a document forces re-processing.
- **Batch embeddings + caches**: batch size 32, disk embedding cache,
  in-memory query-embedding LRU (queries no longer rewrite the disk
  cache file on every question), token-count cache for keyword scoring.
- **Persistent ChromaDB** + cached collection handle; document
  list/delete use metadata only, never fetch chunk text to count.
- **Efficient retrieval**: hybrid fetches `min(CANDIDATE_K, 3 x top_k)`
  candidates (12 for top-4, was 20); reranking still gets CANDIDATE_K.
- **Prompt budget**: only ranked, de-duplicated chunks up to
  `MAX_CONTEXT_CHARS` (6000), trimmed at sentence boundaries, one chunk
  capped at 60% so others still fit; history capped at
  `MAX_HISTORY_CHARS` (1200, newest kept). `LLM_NUM_PREDICT=512`,
  `OLLAMA_KEEP_ALIVE=10m` keeps Llama 3 loaded between questions.
- **Streaming**: `answer_stream()` + `st.write_stream` - tokens appear
  as generated. TTFT, retrieval, LLM and total times measured
  separately (`src/rag/performance.py`) and shown under every answer;
  processing/embedding times shown after Process Documents.
- **Concurrency**: locks around embedding model/cache, Chroma writes
  and the manifest; pipeline/store loaded once via `st.cache_resource`.
- **Measured report**: `docs/performance-report.md` +
  `python examples/benchmark_performance.py`. Build-VM numbers use
  labelled fakes (mechanism proof); real speeds are the UI timings on
  your laptop.

## Five production upgrades

### 1. Hallucination control (`src/rag/grounding.py`)
The prompt tells Llama 3: answer ONLY from retrieved context, cite every
fact, and reply exactly *"I could not find the answer in the uploaded
documents."* when the context has no answer. Prompts are not guarantees,
so every answer is then **verified against the retrieved chunks**:
invented citations (`[7]` when 4 sources exist), numbers/dates that
appear in no chunk, or a factual answer with no citation are **blocked**
and replaced by the not-found sentence (`GROUNDING_STRICT=true`, default).
Low faithfulness / uncited sentences are warnings shown in the UI.
Honest limit: deterministic checking cannot catch a wrong claim built
only from words/numbers present in context — citations + passages stay
visible so you can verify. Streaming note: tokens already shown cannot
be un-shown; the stored/final answer is corrected and flagged. Disable
`STREAM_ENABLED` for the strictest display behaviour.

### 2. Retrieval quality evaluation (`src/rag/evaluation.py`)
Measures whether the **correct chunks** are retrieved and ranked well —
not just whether the answer sounds right: Precision@K, Recall@K,
Hit@K, nDCG@K, MRR, latency, plus **out-of-scope accuracy** (questions
with no answer in the documents must retrieve nothing).
`evaluation/eval_questions.json` carries labelled relevant pages
(`relevant: ["file.pdf|1"]`, `answerable: false`); load them with
`load_eval_cases()` or use the UI evaluation dashboard. Relabel for
your own documents — unlabelled questions are skipped, never scored
with invented labels.

### 3. Scanned PDF support — optional OCR (`src/rag/ocr.py`)
Off by default. Enable: `pip install -r requirements-ocr.txt`, install
the Tesseract binary, set `OCR_ENABLED=true` (language/DPI via
`OCR_LANGUAGE` / `OCR_DPI`). Pages with no embedded text are rendered
(PyMuPDF) and OCR-read (pytesseract); page numbers/citations still
apply and OCR pages are marked in the ingestion report. Missing
dependencies fail gracefully with the exact reason. OCR text is
noisier than embedded text — verify OCR answers against the scan.

### 4. Security (`src/rag/security.py`)
Uploads are validated before parsing: PDF extension **and** `%PDF-`
header (a renamed executable is rejected), per-file size
(`MAX_UPLOAD_MB=25`), file count (`MAX_UPLOAD_FILES=20`), batch size
(`MAX_TOTAL_UPLOAD_MB=100`), page count (`MAX_PDF_PAGES=500`),
sanitised file names (no path traversal), duplicate-content skip.
**Workspace isolation**: each `WORKSPACE_ID` gets its own ChromaDB
collection, manifest and embedding cache, chunks carry workspace
metadata, and search drops foreign-workspace rows — documents from
different users/workspaces never mix. Switch workspace in the sidebar.
Honest limit: workspace ID is isolation, **not authentication** —
anyone who knows an ID can open it. For real multi-user hosting, put
the app behind your platform's login and pass the authenticated user
ID as `WORKSPACE_ID`.

### 5. Deployment — Docker + environment config
All settings are environment variables (`.env.example` lists every one;
copy to `.env`). With Docker:

```bash
docker compose up --build
docker compose exec ollama ollama pull llama3   # first time only
# open http://localhost:8501
```

`docker-compose.yml` runs the Streamlit app + Ollama together with
persistent volumes (`rag-data` = ChromaDB/caches/model download,
`ollama-models` = Llama 3 weights). `Dockerfile` alone also works
against a host Ollama (`OLLAMA_BASE_URL=http://host.docker.internal:11434`).
The image runs as a non-root user with a healthcheck. Note: Docker was
not available in the build VM, so the image build itself is unverified
there — first `docker compose up --build` on your machine is the check.
For OCR inside Docker, add `requirements-ocr.txt` + `tesseract-ocr`
to the image and set `OCR_ENABLED=true`.


## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) copy and edit settings
cp .env.example .env

# 4. Install Ollama (https://ollama.com) and pull the model
ollama pull llama3
```

## Run

```bash
streamlit run app/streamlit_app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).
Upload PDFs in the sidebar → **Process Documents** → ask questions.

**Sample PDFs to test with** (company policy, AI/ML notes, project handbook)
plus ready-made questions are provided alongside this project.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover ingestion, chunking, embeddings (batching/cache/dimension/
error isolation), hybrid retrieval, rerank fallback, query rewriting,
memory, store isolation/delete, grounded pipeline and evaluation metrics.
They use clearly-labelled fake models/Chroma and do not need Ollama or
model downloads. Real sentence-transformers/ChromaDB/Ollama behaviour is
verified by running the app after `pip install -r requirements.txt`.

## Evaluation

`evaluation/eval_questions.json` lists fact, summary, follow-up, and
out-of-scope questions with expected behaviour. A good run:
correct answer + correct citation page + no hallucination on
out-of-scope questions (must reply "I could not find the answer...").

## Limitations (honest)

- Scanned/image PDFs need optional OCR enabled (see above); OCR
  quality depends on scan quality and language data.
- Answer quality depends on retrieval quality and the local Llama 3 model;
  small local models can still make mistakes, which is why citations and
  retrieved passages are shown for verification.
- No built-in login: workspace isolation separates documents but is
  not authentication. Docker deployment is included; put it behind
  your platform's auth for multi-user hosting.
- First run downloads the embedding model (~90 MB) and needs Ollama running.
**Live demo:** https://rag-search-adithya.streamlit.app/ (free Streamlit Community Cloud; no hosted Ollama/Llama 3, so LLM generation may be unavailable there - upload/indexing/retrieval run hosted, full generation locally with Ollama)

