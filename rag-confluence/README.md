# rag-confluence

A simple local RAG system: chat with `llama3.1:8b` about **Confluence pages**, using
`nomic-embed-text` embeddings (via Ollama) and ChromaDB. Same design as
[`rag-pdf`](../rag-pdf/README.md), but documents come from the Confluence REST API
instead of local PDF files.

All commands below are run from this folder (`cd rag-confluence`).

## Setup
```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
uv sync
cp .env.example .env     # then fill in URL, credentials and which pages to index
```

### Connecting to Confluence
| | Cloud | Server / Data Center |
|---|---|---|
| `RAG_CONFLUENCE_URL` | `https://<company>.atlassian.net/wiki` | `https://confluence.<company>.com` |
| `RAG_CONFLUENCE_USERNAME` | your Atlassian email | *(empty)* |
| `RAG_CONFLUENCE_API_TOKEN` | [API token](https://id.atlassian.com/manage-profile/security/api-tokens) | Personal Access Token |

Choose the pages with `RAG_CONFLUENCE_SPACE_KEYS` (e.g. `ENG,HR`) and/or
`RAG_CONFLUENCE_PAGE_IDS` (e.g. `123456,789012`), or a raw query with
`RAG_CONFLUENCE_CQL` (e.g. `ancestor = 123456` for a page tree, or
`space = ENG and label = "onboarding"`). The account only sees pages it has permission to read.

## Usage
```bash
uv run python ingest.py          # sync the index with Confluence
uv run python chat.py            # chat (auto-indexes if the store is empty)
uv run python ingest.py --reset  # rebuild index (required after changing EMBEDDING_MODEL)
```

`ingest.py` keeps the index in sync: new pages are added, edited pages (new version
number) are re-indexed, unchanged pages are skipped without re-embedding, and pages
deleted in Confluence (or no longer selected) are removed. If fetching fails (network,
credentials), the existing index is left untouched. Re-run it whenever you want fresh content.

## Tests
Unit tests use pytest and need neither Confluence, Ollama nor the real `chroma_db/`:
HTTP, the embedding model and the LLM are mocked, and ChromaDB runs in a temp directory.
```bash
uv run pytest                                   # run all tests
uv run pytest --cov=. --cov-report=term-missing # with coverage report
```

## Configuration
All settings are fields of the `Settings` class in `config.py` (pydantic-settings), with
their defaults defined there. Any field can be overridden with an environment variable
named `RAG_CONFLUENCE_<FIELD_NAME>` (case-insensitive) or a `.env` file in this folder
(see `.env.example`). Priority: environment variable > `.env` > default. Lists accept
comma-separated values, and the API token is stored as a secret (never printed).

Each chunk stores `page_id`, `title`, `space`, `url`, `version` and `chunk_index`
metadata; answers cite page titles and list the source page links. The collection
records which embedding model built it; `chat.py`/`ingest.py` refuse to run on a mismatch.

## Layout
- `config.py` – all settings
- `ingest.py` – fetch pages → chunk → embed → store (incremental sync)
- `chat.py` – interactive question/answer loop with sources
- `rag/confluence_client.py` – Confluence REST API (CQL search + pagination) and HTML → text
- `rag/chunking.py`, `rag/vector_store.py`, `rag/ollama_client.py` – service-specific building blocks
- Generic parts (settings base class, Ollama client, ChromaDB store, text splitting, chat loop)
  come from [`shared-tools`](../shared-tools/README.md), installed as an editable path dependency
