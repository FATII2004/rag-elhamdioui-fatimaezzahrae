# TP2 RAG Multilingue avec BGE-M3, Qdrant, Groq et Streamlit

Ce projet implemente une application Retrieval-Augmented Generation (RAG) capable de repondre en francais, anglais et arabe a partir de documents PDF, TXT, Markdown ou texte brut.

## Architecture

```text
.
|-- app.py              # Interface Streamlit
|-- rag_pipeline.py     # Ingestion, chunking, retrieval, prompt et generation
|-- embeddings.py       # Embeddings BAAI/bge-m3 avec sentence-transformers
|-- vector_db.py        # Qdrant local ou Qdrant Cloud
|-- config.py           # Variables d'environnement
|-- requirements.txt    # Dependances Python
`-- README.md           # Guide d'installation et deploiement
```

## Stack technique

- Developpement initial : Google Colab
- Embeddings : `BAAI/bge-m3`, dimension 1024, multilingue FR / EN / AR
- Vector database : Qdrant
- LLM : Groq API avec `llama-3.3-70b-versatile`
- Interface : Streamlit
- Deploiement : GitHub + Streamlit Community Cloud

## Installation locale

```bash
git clone https://github.com/votre-utilisateur/tp2-rag.git
cd tp2-rag
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Configurez la cle Groq :

```bash
export GROQ_API_KEY="votre_cle_groq"
```

Sous Windows PowerShell :

```powershell
$env:GROQ_API_KEY="votre_cle_groq"
```

Lancez l'application :

```bash
streamlit run app.py
```

## Utilisation dans Google Colab

Dans un notebook Colab :

```python
!git clone https://github.com/votre-utilisateur/tp2-rag.git
%cd tp2-rag
!pip install -r requirements.txt
```

Ajoutez la cle Groq :

```python
import os
os.environ["GROQ_API_KEY"] = "votre_cle_groq"
```

Pour lancer Streamlit depuis Colab, utilisez par exemple `localtunnel` :

```python
!streamlit run app.py & npx localtunnel --port 8501
```

## Configuration Qdrant

### Mode local

Par defaut, le projet utilise Qdrant en mode local avec stockage dans `./qdrant_data`.

Variables optionnelles :

```bash
export QDRANT_MODE="local"
export QDRANT_LOCAL_PATH="./qdrant_data"
export QDRANT_COLLECTION="rag_documents"
```

### Mode Qdrant Cloud

1. Creez un cluster gratuit sur Qdrant Cloud.
2. Copiez l'URL du cluster et la cle API.
3. Configurez les variables :

```bash
export QDRANT_MODE="cloud"
export QDRANT_URL="https://xxxx.qdrant.io"
export QDRANT_API_KEY="votre_cle_qdrant"
export QDRANT_COLLECTION="rag_documents"
```

Sous Streamlit Cloud, ajoutez ces valeurs dans **App settings > Secrets**.

## Configuration Groq

1. Creez une cle API sur Groq Console.
2. Ajoutez la variable :

```bash
export GROQ_API_KEY="votre_cle_groq"
```

Modele utilise par defaut :

```bash
export GROQ_MODEL="llama-3.3-70b-versatile"
```

## Deploiement Streamlit Community Cloud

1. Poussez le projet sur GitHub.
2. Allez sur Streamlit Community Cloud.
3. Creez une nouvelle application depuis le depot GitHub.
4. Choisissez `app.py` comme fichier principal.
5. Ajoutez les secrets :

```toml
GROQ_API_KEY = "votre_cle_groq"
QDRANT_MODE = "cloud"
QDRANT_URL = "https://xxxx.qdrant.io"
QDRANT_API_KEY = "votre_cle_qdrant"
QDRANT_COLLECTION = "rag_documents"
```

Pour un deploiement cloud, Qdrant Cloud est recommande car le stockage local de Streamlit Cloud n'est pas persistant.

## Fonctionnement du pipeline RAG

1. Chargement des documents PDF, TXT, Markdown ou texte brut.
2. Decoupage en chunks avec chevauchement.
3. Generation d'embeddings avec `BAAI/bge-m3`.
4. Stockage des vecteurs dans Qdrant.
5. Recherche semantique top-k.
6. Construction d'un prompt avec contexte.
7. Generation de la reponse via Groq Llama 3.3 70B.
8. Affichage des sources dans Streamlit.

## Variables d'environnement

| Variable | Valeur par defaut | Description |
| --- | --- | --- |
| `GROQ_API_KEY` | obligatoire | Cle API Groq |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Modele Groq |
| `EMBEDDING_MODEL_NAME` | `BAAI/bge-m3` | Modele sentence-transformers |
| `EMBEDDING_DIM` | `1024` | Dimension des embeddings |
| `QDRANT_MODE` | `local` | `local` ou `cloud` |
| `QDRANT_LOCAL_PATH` | `./qdrant_data` | Dossier Qdrant local |
| `QDRANT_URL` | vide | URL Qdrant Cloud |
| `QDRANT_API_KEY` | vide | Cle API Qdrant Cloud |
| `QDRANT_COLLECTION` | `rag_documents` | Nom de collection |
| `TOP_K` | `4` | Nombre de chunks recuperes |
| `CHUNK_SIZE` | `900` | Taille approximative des chunks |
| `CHUNK_OVERLAP` | `150` | Chevauchement entre chunks |

## Conseils pour la soutenance

- Montrer l'indexation d'un PDF, puis poser une question en francais, anglais ou arabe.
- Ouvrir un document source dans l'interface pour expliquer la transparence du RAG.
- Expliquer que BGE-M3 est multilingue et que Qdrant permet une recherche semantique efficace.
- Preciser que les cles API ne sont jamais stockees dans le code.
