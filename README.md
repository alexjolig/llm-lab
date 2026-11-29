# rag-sample (monorepo)

Each service folder is an independent project with its own `pyproject.toml`,
`uv.lock`, virtualenv, tests and README. Code common to the services lives in the
`shared-tools` library, which each service installs as an editable path dependency.

| Service | Description |
|---|---|
| [`rag-pdf/`](rag-pdf/README.md) | Chat with PDFs locally: Ollama (`llama3.1:8b` + `nomic-embed-text`) and ChromaDB |
| [`rag-confluence/`](rag-confluence/README.md) | Same RAG chat, but over Confluence pages fetched via the REST API |
| [`llm-with-tools/`](llm-with-tools/README.md) | LangChain + LangGraph agent with tools: search PDFs, search Confluence, current date/time, add numbers |

| Library | Description |
|---|---|
| [`shared-tools/`](shared-tools/README.md) | Shared RAG building blocks: base settings, Ollama client, ChromaDB store, chunking, chat loop |

## Working on a service
```bash
cd <service>
uv sync          # create the service's .venv
uv run pytest    # run its tests
```

## Adding a new service
Create a new folder at the root (e.g. `my-service/`) with its own `pyproject.toml`
(`uv init my-service`), and add it to the table above. To reuse the shared RAG code:
```toml
[project]
dependencies = ["shared-tools"]

[tool.uv.sources]
shared-tools = { path = "../shared-tools", editable = true }
```
