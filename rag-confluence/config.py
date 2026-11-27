"""Central configuration for the Confluence RAG service.

The settings common to every RAG service (Ollama, models, chunking, ChromaDB, retrieval,
generation) are defined once in `shared_tools.settings.BaseRagSettings`; this file only
adds the Confluence-specific fields and defaults. Each value can be set in three ways,
highest priority first:

  1. Environment variable named RAG_CONFLUENCE_<FIELD_NAME> (case-insensitive), e.g.
         export RAG_CONFLUENCE_URL="https://your-company.atlassian.net/wiki"
         export RAG_CONFLUENCE_SPACE_KEYS="ENG,HR"
         export RAG_CONFLUENCE_TOP_K=5
  2. A `.env` file in this folder with the same variable names (see .env.example).
  3. The default value (here or in BaseRagSettings).

Values from the environment are validated and converted to the right type
(e.g. "5" -> int 5, "false" -> bool False), so a typo fails fast at startup.

The rest of the code uses the shared instance:  `from config import settings`
"""

from pathlib import Path
from typing import Annotated, ClassVar

from pydantic import SecretStr, field_validator
from pydantic_settings import NoDecode, SettingsConfigDict

from shared_tools.settings import BaseRagSettings

# Absolute path of the service root (the folder containing this file).
# Default paths are built relative to it, so the scripts work from any working directory.
BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseRagSettings):
    """All configurable values of the service, overridable via RAG_CONFLUENCE_* env vars."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_CONFLUENCE_",    # RAG_CONFLUENCE_TOP_K -> top_k; avoids clashes with other services
        env_file=BASE_DIR / ".env",      # optional .env file with the same variable names
    )

    # Relative paths (e.g. RAG_CONFLUENCE_CHROMA_PERSIST_DIR=db) are resolved against this folder.
    base_dir: ClassVar[Path] = BASE_DIR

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
    # Confluence-specific overrides of the shared defaults
    # =========================================================================
    chroma_collection_name: str = "confluence_pages"    # collection (like a table) holding the chunks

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


# Single shared instance, created once at import time (env vars are read here).
settings = Settings()
