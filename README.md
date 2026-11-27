# rag-sample (monorepo)

Each top-level folder is an independent service with its own `pyproject.toml`,
`uv.lock`, virtualenv, tests and README.

| Service | Description |
|---|---|
| [`rag-pdf/`](rag-pdf/README.md) | Chat with PDFs locally: Ollama (`llama3.1:8b` + `nomic-embed-text`) and ChromaDB |
| [`rag-confluence/`](rag-confluence/README.md) | Same RAG chat, but over Confluence pages fetched via the REST API |

## Working on a service
```bash
cd <service>
uv sync          # create the service's .venv
uv run pytest    # run its tests
```

## Adding a new service
Create a new folder at the root (e.g. `my-service/`) with its own `pyproject.toml`
(`uv init my-service`), and add it to the table above.
