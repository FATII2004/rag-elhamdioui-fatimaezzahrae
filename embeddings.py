"""Generation d'embeddings multilingues avec BAAI/bge-m3."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from config import settings


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Charge le modele une seule fois pour eviter les rechargements Streamlit."""

    return SentenceTransformer(settings.embedding_model_name)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Transforme une liste de textes en vecteurs normalises de dimension 1024."""

    if not texts:
        return []

    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
    """Genere l'embedding d'une question utilisateur."""

    return embed_texts([query])[0]

