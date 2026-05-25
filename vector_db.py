"""Gestion de la base vectorielle Qdrant en local ou dans Qdrant Cloud."""

from functools import lru_cache
from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from config import settings


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """Cree et reutilise un client Qdrant selon la configuration locale ou cloud."""

    if settings.qdrant_mode == "cloud":
        if not settings.qdrant_url or not settings.qdrant_api_key:
            raise ValueError(
                "QDRANT_MODE=cloud exige QDRANT_URL et QDRANT_API_KEY."
            )
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)

    return QdrantClient(path=settings.qdrant_local_path)


def ensure_collection(client: QdrantClient) -> None:
    """Cree la collection si elle n'existe pas deja."""

    existing = [collection.name for collection in client.get_collections().collections]
    if settings.qdrant_collection in existing:
        return

    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=VectorParams(
            size=settings.embedding_dim,
            distance=Distance.COSINE,
        ),
    )


def recreate_collection(client: QdrantClient) -> None:
    """Reinitialise la collection pour re-indexer un nouveau corpus."""

    existing = [collection.name for collection in client.get_collections().collections]
    if settings.qdrant_collection in existing:
        client.delete_collection(settings.qdrant_collection)
    ensure_collection(client)


def upsert_documents(
    client: QdrantClient,
    chunks: list[dict],
    embeddings: list[list[float]],
) -> None:
    """Insere les chunks et leurs embeddings dans Qdrant."""

    points = [
        PointStruct(
            id=str(uuid4()),
            vector=embedding,
            payload={
                "text": chunk["text"],
                "source": chunk["source"],
                "chunk_id": chunk["chunk_id"],
            },
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]

    if points:
        client.upsert(collection_name=settings.qdrant_collection, points=points)


def search_similar(
    client: QdrantClient,
    query_embedding: list[float],
    top_k: int | None = None,
) -> list[dict]:
    """Recherche les chunks les plus proches de la question."""

    limit = top_k or settings.top_k
    if hasattr(client, "query_points"):
        response = client.query_points(
            collection_name=settings.qdrant_collection,
            query=query_embedding,
            limit=limit,
            with_payload=True,
        )
        results = response.points
    else:
        results = client.search(
            collection_name=settings.qdrant_collection,
            query_vector=query_embedding,
            limit=limit,
            with_payload=True,
        )

    return [
        {
            "text": result.payload.get("text", ""),
            "source": result.payload.get("source", "source inconnue"),
            "chunk_id": result.payload.get("chunk_id", 0),
            "score": result.score,
        }
        for result in results
    ]
