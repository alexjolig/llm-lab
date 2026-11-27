# rag-pdf

A simple local RAG system: chat with `llama3.1:8b` about PDFs in `data/`, using `nomic-embed-text` embeddings (via Ollama) and ChromaDB.

## Setup
All commands below are run from this folder (`cd rag-pdf`).

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
uv sync
```

## Usage
```bash
uv run python ingest.py          # index all PDFs in data/
uv run python chat.py            # chat (auto-indexes if the store is empty)
uv run python ingest.py --reset  # rebuild index (required after changing EMBEDDING_MODEL)
```

## Tests
Unit tests use pytest and need neither Ollama nor the real `chroma_db/`: the embedding
model and LLM are mocked, and ChromaDB runs in a temporary directory.
```bash
uv run pytest                                   # run all tests
uv run pytest --cov=. --cov-report=term-missing # with coverage report
```

## Configuration
All settings are fields of the `Settings` class in `config.py` (pydantic-settings), with
their defaults defined there. Any field can be overridden without touching code, using
an environment variable named `RAG_<FIELD_NAME>` (case-insensitive) or a `.env` file in
this folder (see `.env.example`). Priority: environment variable > `.env` > default.

```bash
RAG_TOP_K=5 RAG_CHAT_MODEL=llama3.2:3b uv run python chat.py
```

Values are type-checked at startup (e.g. `RAG_TOP_K=abc` fails immediately), relative
paths are resolved against this folder, and `chunk_overlap` must be smaller than `chunk_size`.
In code, use the shared instance: `from config import settings` → `settings.top_k`.

Each chunk stores `source`, `page` and `chunk_index` metadata. The collection records
which embedding model built it; `chat.py`/`ingest.py` refuse to run on a mismatch.

## Layout
- `config.py` – all settings
- `ingest.py` – load PDFs → chunk → embed → store
- `chat.py` – interactive question/answer loop with sources
- `rag/chunking.py`, `rag/vector_store.py`, `rag/ollama_client.py` – service-specific building blocks
- Generic parts (settings base class, Ollama client, ChromaDB store, text splitting, chat loop)
  come from [`shared-tools`](../shared-tools/README.md), installed as an editable path dependency
