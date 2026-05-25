"""Interface Streamlit pour le projet RAG multilingue."""

import streamlit as st

from config import settings
from rag_pipeline import answer_question, ingest_uploaded_files


st.set_page_config(page_title="RAG Multilingue", page_icon=":mag:", layout="wide")

st.title("RAG Multilingue FR / EN / AR")
st.caption("PDF, TXT et texte brut avec BGE-M3, Qdrant et Groq Llama 3.3 70B")

with st.sidebar:
    st.header("Indexation")
    uploaded_files = st.file_uploader(
        "Ajouter des documents",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    raw_text = st.text_area("Ou coller un texte brut", height=180, key="raw_text")
    reset_index = st.checkbox("Reinitialiser la collection avant indexation", value=True)

    if st.button("Indexer les documents", type="primary"):
        try:
            with st.spinner("Indexation en cours..."):
                count = ingest_uploaded_files(
                    uploaded_files,
                    st.session_state.get("raw_text", raw_text),
                    reset=reset_index,
                )
            st.success(f"{count} chunks indexes dans Qdrant.")
        except Exception as exc:
            st.error(f"Erreur pendant l'indexation : {exc}")

    st.divider()
    st.subheader("Configuration")
    st.write(f"Qdrant : `{settings.qdrant_mode}`")
    st.write(f"Collection : `{settings.qdrant_collection}`")
    st.write(f"Modele embeddings : `{settings.embedding_model_name}`")
    st.write(f"LLM : `{settings.groq_model}`")


question = st.text_input(
    "Question",
    placeholder="Exemple : Quels sont les points importants du document ?",
)
top_k = st.slider("Nombre de documents sources", min_value=1, max_value=10, value=4)

if st.button("Generer une reponse", disabled=not question.strip()):
    try:
        with st.spinner("Recherche et generation en cours..."):
            answer, sources = answer_question(question, top_k=top_k)

        st.subheader("Reponse")
        st.write(answer)

        st.subheader("Documents sources")
        for index, source in enumerate(sources, start=1):
            with st.expander(
                f"{index}. {source['source']} - chunk {source['chunk_id']} "
                f"(score {source['score']:.3f})"
            ):
                st.write(source["text"])
    except Exception as exc:
        st.error(f"Erreur pendant la generation : {exc}")
