# shared-tools

Building blocks shared by the services in this repo (`rag-pdf`, `rag-confluence`, `llm-with-tools`).
Nothing here knows about a specific document source: each service passes in its own
settings and source-specific formatting.

| Module | Provides |
|---|---|
| `shared_tools.settings` | `BaseRagSettings` – common config (Ollama, models, chunking, ChromaDB, retrieval, generation) |
| `shared_tools.ollama_client` | `OllamaClient(settings)` – batched `embed()` and streaming `chat_stream()` |
| `shared_tools.vector_store` | `VectorStore(settings, ollama)` – `get_collection()`, `check_embedding_model()`, `add()`, `search()` |
| `shared_tools.chunking` | `split_text()` – overlapping, boundary-aware character chunking |
| `shared_tools.chat` | `run_chat()` – the interactive retrieve → augment → generate loop |

## Using it from a service
```toml
# pyproject.toml
[project]
dependencies = ["shared-tools"]

[tool.uv.sources]
shared-tools = { path = "../shared-tools", editable = true }
```
```python
# config.py
class Settings(BaseRagSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_MYSVC_", env_file=BASE_DIR / ".env")
    base_dir: ClassVar[Path] = BASE_DIR        # relative paths resolve against the service folder
    chroma_collection_name: str = "my_documents"

settings = Settings()

# rag/ollama_client.py / rag/vector_store.py
ollama = OllamaClient(settings)
store = VectorStore(settings, ollama)
```
Settings are read at call time, so runtime overrides (and test monkeypatching) are respected.
Because the dependency is editable, changes here are picked up by the services immediately.

## Development
```bash
uv sync
uv run pytest
```
