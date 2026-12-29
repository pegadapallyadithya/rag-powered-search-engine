"""RAG engine package. Read modules in step order:
config (0) -> document_loader (1) -> chunking (2) -> embeddings (3) ->
vector_store (4 storage/search) -> rag_pipeline (answer).
The Streamlit UI lives separately in app/streamlit_app.py.
"""
