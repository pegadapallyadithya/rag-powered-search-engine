# RAG-Powered Search Engine — Streamlit app image.
# Build:  docker build -t rag-search .
# Run:    docker compose up --build   (app + Ollama, recommended)
#     or: docker run -p 8501:8501 -v rag-data:/app/data \
#           -e OLLAMA_BASE_URL=http://host.docker.internal:11434 rag-search
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    # Environment-based configuration (override with -e / compose / .env).
    # In compose, OLLAMA_BASE_URL points at the ollama service instead.
    OLLAMA_BASE_URL=http://host.docker.internal:11434 \
    OLLAMA_MODEL=llama3 \
    EMBEDDING_MODEL=all-MiniLM-L6-v2 \
    CHROMA_DB_PATH=/app/data/chroma_db \
    EMBEDDING_CACHE_PATH=/app/data/embedding_cache.json \
    PROCESSED_MANIFEST_PATH=/app/data/processed_manifest.json \
    WORKSPACE_ID=default \
    OCR_ENABLED=false \
    HF_HOME=/app/data/hf-cache

WORKDIR /app

# Dependencies first (layer cache). CPU-only torch keeps the image sane;
# sentence-transformers pulls torch as a dependency.
COPY requirements.txt .
RUN pip install --upgrade pip \
 && pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

COPY app ./app
COPY src ./src
COPY .streamlit ./.streamlit
COPY evaluation ./evaluation

# Non-root user; /app/data is the persistent volume (ChromaDB, caches,
# downloaded embedding model).
RUN useradd --create-home appuser \
 && mkdir -p /app/data \
 && chown -R appuser:appuser /app
USER appuser
VOLUME ["/app/data"]

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true"]
