from functools import lru_cache
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer
from settings import MODEL_NAME, DB_PATH, COLLECTION_NAME


@lru_cache
def get_model():
    return SentenceTransformer(MODEL_NAME)


@lru_cache
def get_client():
    return PersistentClient(path=DB_PATH)


def create_vector_store(chunks, sources=None):

    model = get_model()
    client = get_client()

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    embeddings = model.encode(chunks).tolist()

    ids = [
        f"chunk_{i}"
        for i in range(len(chunks))
    ]

    # Store PDF source name as metadata
    if sources:
        metadatas = [
            {"source": source}
            for source in sources
        ]
    else:
        metadatas = [
            {"source": "Unknown"}
            for _ in chunks
        ]

    collection.upsert(
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )

    return collection


def search_documents(query, n_results=4):

    model = get_model()
    client = get_client()

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    query_embedding = model.encode(
        [query]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results
    )

    return results


def clear_vector_store():

    client = get_client()

    try:
        client.delete_collection(
            name=COLLECTION_NAME
        )
        return True

    except Exception:
        return False