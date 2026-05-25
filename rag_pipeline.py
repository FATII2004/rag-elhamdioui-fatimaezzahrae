"""Pipeline RAG complet : ingestion, retrieval et generation."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterable

from groq import Groq
from pypdf import PdfReader

from config import settings
from vector_db import (
    ensure_collection,
    get_qdrant_client,
    recreate_collection,
    search_similar,
    upsert_documents,
)


def load_pdf(path: str | Path) -> str:
    """Extrait le texte d'un fichier PDF."""

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def load_txt(path: str | Path) -> str:
    """Lit un fichier texte avec une strategie UTF-8 robuste."""

    return Path(path).read_text(encoding="utf-8", errors="ignore")


def load_document(path: str | Path) -> str:
    """Charge un document PDF ou TXT."""

    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix in {".txt", ".md"}:
        return load_txt(path)
    raise ValueError(f"Format non supporte : {suffix}")


def split_text(
    text: str,
    chunk_size: int = settings.chunk_size,
    overlap: int = settings.chunk_overlap,
) -> list[str]:
    """Decoupe le texte en chunks avec chevauchement, en respectant les paragraphes."""

    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(current) + len(paragraph) + 1 <= chunk_size:
            current = f"{current}\n{paragraph}".strip()
            continue

        if current:
            chunks.append(current)
        current = paragraph

        while len(current) > chunk_size:
            chunks.append(current[:chunk_size])
            current = current[chunk_size - overlap :]

    if current:
        chunks.append(current)

    if overlap <= 0 or len(chunks) <= 1:
        return chunks

    overlapped_chunks = []
    for index, chunk in enumerate(chunks):
        if index == 0:
            overlapped_chunks.append(chunk)
            continue
        prefix = chunks[index - 1][-overlap:]
        overlapped_chunks.append(f"{prefix}\n{chunk}")
    return overlapped_chunks


def build_chunks(documents: Iterable[tuple[str, str]]) -> list[dict]:
    """Transforme les documents en chunks indexes avec metadata source."""

    chunks = []
    for source, text in documents:
        for chunk_id, chunk_text in enumerate(split_text(text)):
            chunks.append(
                {
                    "text": chunk_text,
                    "source": source,
                    "chunk_id": chunk_id,
                }
            )
    return chunks


def ingest_documents(documents: Iterable[tuple[str, str]], reset: bool = True) -> int:
    """Indexe une liste de documents sous la forme (source, texte)."""

    chunks = build_chunks(documents)
    if not chunks:
        return 0

    client = get_qdrant_client()
    if reset:
        recreate_collection(client)
    else:
        ensure_collection(client)

    from embeddings import embed_texts

    vectors = embed_texts([chunk["text"] for chunk in chunks])
    upsert_documents(client, chunks, vectors)
    return len(chunks)


def ingest_uploaded_files(uploaded_files, raw_text: str = "", reset: bool = True) -> int:
    """Prepare les fichiers Streamlit et le texte brut pour l'indexation."""

    documents: list[tuple[str, str]] = []

    for uploaded_file in uploaded_files or []:
        suffix = Path(uploaded_file.name).suffix.lower()
        with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getbuffer())
            tmp_path = tmp.name
        try:
            documents.append((uploaded_file.name, load_document(tmp_path)))
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    if raw_text.strip():
        documents.append(("texte_brut", raw_text.strip()))

    return ingest_documents(documents, reset=reset)


def retrieve(question: str, top_k: int | None = None) -> list[dict]:
    """Recupere les passages pertinents depuis Qdrant."""

    client = get_qdrant_client()
    ensure_collection(client)
    from embeddings import embed_query

    query_vector = embed_query(question)
    return search_similar(client, query_vector, top_k=top_k)


def build_prompt(question: str, contexts: list[dict]) -> str:
    """Construit un prompt multilingue avec citations de sources."""

    context_text = "\n\n".join(
        f"[Source: {item['source']} | Chunk: {item['chunk_id']}]\n{item['text']}"
        for item in contexts
    )

    return f"""
Tu es un assistant RAG multilingue expert.
Reponds dans la meme langue que la question si possible.
Utilise uniquement le contexte fourni.
Si la reponse n'est pas dans le contexte, dis clairement que tu ne sais pas.
Cite les sources utilisees a la fin.

Contexte:
{context_text}

Question:
{question}

Reponse:
""".strip()


def generate_answer(question: str, contexts: list[dict]) -> str:
    """Genere une reponse avec Groq et Llama 3.3 70B."""

    if not settings.groq_api_key:
        raise ValueError("La variable d'environnement GROQ_API_KEY est manquante.")

    client = Groq(api_key=settings.groq_api_key)
    completion = client.chat.completions.create(
        model=settings.groq_model,
        messages=[
            {
                "role": "system",
                "content": "Tu reponds de facon fiable, concise et multilingue.",
            },
            {"role": "user", "content": build_prompt(question, contexts)},
        ],
        temperature=0.2,
        max_tokens=900,
    )
    return completion.choices[0].message.content


def answer_question(question: str, top_k: int | None = None) -> tuple[str, list[dict]]:
    """Execute retrieval + generation et retourne la reponse et les sources."""

    contexts = retrieve(question, top_k=top_k)
    if not contexts:
        return "Aucun document pertinent n'a ete trouve dans la base.", []

    answer = generate_answer(question, contexts)
    return answer, contexts
