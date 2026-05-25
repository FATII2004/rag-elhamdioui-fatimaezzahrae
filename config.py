"""Configuration centralisee du projet RAG."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Parametres lus depuis les variables d'environnement."""

    # Embeddings
    embedding_model_name: str = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "1024"))

    # Qdrant
    qdrant_mode: str = os.getenv("QDRANT_MODE", "local").lower()
    qdrant_url: str | None = os.getenv("QDRANT_URL")
    qdrant_api_key: str | None = os.getenv("QDRANT_API_KEY")
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "rag_documents")
    qdrant_local_path: str = os.getenv("QDRANT_LOCAL_PATH", "./qdrant_data")

    # Groq
    groq_api_key: str | None = os.getenv("GROQ_API_KEY")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    # Retrieval
    top_k: int = int(os.getenv("TOP_K", "4"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))


settings = Settings()

