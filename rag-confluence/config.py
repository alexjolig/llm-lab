"""Central configuration for the Confluence RAG service.

All settings live in the `Settings` class below (a pydantic-settings model). Each value
can be set in three ways, highest priority first:

  1. Environment variable named RAG_CONFLUENCE_<FIELD_NAME> (case-insensitive), e.g.
         export RAG_CONFLUENCE_URL="https://your-company.atlassian.net/wiki"
         export RAG_CONFLUENCE_SPACE_KEYS="ENG,HR"
         export RAG_CONFLUENCE_TOP_K=5
  2. A `.env` file in this folder with the same variable names (see .env.example).
  3. The default value written in this file.

Values from the environment are validated and converted to the right type
(e.g. "5" -> int 5, "false" -> bool False), so a typo fails fast at startup.

The rest of the code uses the shared instance:  `from config import settings`
"""

from pathlib import Path
from typing import Annotated

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Absolute path of the service root (the folder containing this file).
# Default paths are built relative to it, so the scripts work from any working directory.
BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """All configurable values of the service, overridable via RAG_CONFLUENCE_* env vars."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_CONFLUENCE_",    # RAG_CONFLUENCE_TOP_K -> top_k; avoids clashes with other services
        env_file=BASE_DIR / ".env",      # optional .env file with the same variable names
        env_file_encoding="utf-8",
        extra="ignore",                  # ignore unrelated variables in .env
    )

    # =========================================================================
    # Confluence (the document source)
    # =========================================================================
    # Base URL of your Confluence, including any context path. Page links and the REST API
    # are built from it:
    #   Cloud:              https://your-company.atlassian.net/wiki
    #   Server/Data Center: https://confluence.your-company.com   (or .../confluence)
    url: str = ""

    # Authentication:
    #   Cloud:              username = your Atlassian account email, api_token = API token
    #                       (create at https://id.atlassian.com/manage-profile/security/api-tokens)
    #   Server/Data Center: leave username empty and set api_token to a Personal Access Token
    #                       (sent as "Authorization: Bearer"), or use username + password.
    username: str = ""
    api_token: SecretStr = SecretStr("")  # SecretStr keeps the token out of logs/reprs

    # Which pages to index. Pages matching ANY of these are included:
    space_keys: Annotated[list[str], NoDecode] = []   # whole spaces, e.g. "ENG,HR"
    page_ids: Annotated[list[str], NoDecode] = []     # individual pages, e.g. "123456,789012"
    # Advanced: a raw CQL query; when set it REPLACES space_keys/page_ids, e.g.
    #   'space = ENG and label = "onboarding"'   or   'ancestor = 123456'
    cql: str = ""

    page_batch_size: int = 50       # pages requested per REST call (pagination size)
    max_pages: int = 0              # stop after this many pages in total (0 = no limit)
    request_timeout_seconds: float = 30   # timeout of each Confluence HTTP request
    verify_ssl: bool = True         # set False only for self-signed certificates on internal servers

    # =========================================================================
    # Ollama server
    # Ollama runs locally and exposes an HTTP API; all embedding and chat requests go here.
    # =========================================================================
    ollama_base_url: str = "http://localhost:11434"   # address of the local Ollama server
    ollama_timeout_seconds: float = 120               # max seconds per request (LLM answers can be slow)

    # =========================================================================
    # Models
    # =========================================================================
    # The LLM that writes the final answer from the retrieved context.
    chat_model: str = "llama3.1:8b"

    # The model that turns text into vectors (embeddings) for similarity search.
    # IMPORTANT: the SAME embedding model must be used for indexing and for questions,
    # because vectors from different models are not comparable.
    # If you change it, re-index everything: `uv run python ingest.py --reset`
    embedding_model: str = "nomic-embed-text"

    # nomic-embed-text was trained with task prefixes that tell it whether the text is a
    # document being stored or a question being asked; using them improves retrieval.
    # Set both to "" when using an embedding model that doesn't expect prefixes.
    embed_document_prefix: str = "search_document: "
    embed_query_prefix: str = "search_query: "

    # How many texts to send to Ollama in a single embedding request during indexing.
    embed_batch_size: int = 32

    # =========================================================================
    # Chunking
    # Pages are split into small overlapping pieces ("chunks") so that retrieval can
    # return only the relevant parts instead of whole pages.
    # =========================================================================
    chunk_size: int = 800        # target characters per chunk (500-1000 is a good start)
    chunk_overlap: int = 120     # characters repeated between neighbouring chunks (~10-20% of chunk_size)
                                 # so a sentence cut at a boundary still appears whole in one chunk

    # =========================================================================
    # Vector database (ChromaDB)
    # Stores each chunk's text, its embedding vector and its metadata (page title, id, url).
    # =========================================================================
    chroma_persist_dir: Path = BASE_DIR / "chroma_db"   # on-disk folder where ChromaDB saves its data
    chroma_collection_name: str = "confluence_pages"    # collection (like a table) holding the chunks
    chroma_distance_metric: str = "cosine"              # vector similarity: "cosine", "l2" or "ip"

    # =========================================================================
    # Retrieval
    # =========================================================================
    top_k: int = 4               # most-similar chunks fed to the LLM per question (3-5 is typical)

    # =========================================================================
    # Generation (answering)
    # =========================================================================
    temperature: float = 0.1     # low = factual and deterministic, high = more creative
    context_window: int = 8192   # tokens the LLM can see at once (Ollama's num_ctx)
    chat_history_turns: int = 3  # previous question/answer pairs kept for follow-ups (0 = none)
    show_sources: bool = True    # print the source page titles and links after each answer

    # Instructions given to the LLM before every conversation. It forces the model to
    # answer only from the retrieved Confluence content and to admit when the answer isn't there.
    system_prompt: str = (
        "You are a helpful assistant that answers questions using ONLY the provided "
        "context from Confluence pages. If the answer is not in the context, say you "
        "don't know based on the documentation. Be concise, and cite the page title "
        'like ("Onboarding Guide") when relevant.'
    )

    # =========================================================================
    # Validation
    # =========================================================================
    @field_validator("space_keys", "page_ids", mode="before")
    @classmethod
    def _split_comma_list(cls, value):
        """Allow lists in env vars as a simple comma-separated string ("ENG, HR")."""
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("url")
    @classmethod
    def _strip_trailing_slash(cls, url: str) -> str:
        """Normalise the base URL so we can safely append paths like '/rest/api/...'."""
        return url.strip().rstrip("/")

    @field_validator("chroma_persist_dir")
    @classmethod
    def _resolve_relative_paths(cls, path: Path) -> Path:
        """Relative paths are taken relative to the service folder, not the current
        working directory, so behaviour doesn't depend on where the script is launched."""
        return path if path.is_absolute() else BASE_DIR / path

    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        """Catch an invalid chunk configuration at startup rather than mid-indexing."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


# Single shared instance, created once at import time (env vars are read here).
settings = Settings()
