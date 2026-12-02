"""Shared helpers: the embedding model and the ChromaDB connection."""
import chromadb

from config import CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL, QUERY_PREFIX

_model = None


def get_embedder():
    """Load the embedding model once and reuse it (loading is slow)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def embed(texts):
    """Turn a list of texts into embeddings (lists of numbers).

    Vectors are normalized so that cosine distance is computed correctly.
    """
    vectors = get_embedder().encode(
        texts, normalize_embeddings=True, show_progress_bar=len(texts) > 50
    )
    return vectors.tolist()


def embed_query(text):
    """Embed a user question. The bge model needs a short prefix on queries, not on documents."""
    return embed([QUERY_PREFIX + text])


def get_client():
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection():
    return get_client().get_collection(COLLECTION_NAME)
