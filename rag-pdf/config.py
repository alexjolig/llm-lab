"""Central configuration for the PDF RAG service.

The settings common to every RAG service (Ollama, models, chunking, ChromaDB, retrieval,
generation) are defined once in `shared_tools.settings.BaseRagSettings`; this file only
sets the PDF-specific parts and defaults. Each value can be set in three ways, highest
priority first:

  1. Environment variable named RAG_<FIELD_NAME> (case-insensitive), e.g.
         export RAG_CHAT_MODEL="llama3.2:3b"
         export RAG_TOP_K=5
  2. A `.env` file in this folder with the same variable names.
  3. The default value (here or in BaseRagSettings).

Values from the environment are validated and converted to the right type
(e.g. "5" -> int 5, "false" -> bool False), so a typo fails fast at startup.

The rest of the code uses the shared instance:  `from config import settings`
"""

from pathlib import Path
from typing import ClassVar

from pydantic import Field, field_validator
from pydantic_settings import SettingsConfigDict

from shared_tools.settings import BaseRagSettings

# Absolute path of the service root (the folder containing this file).
# Default paths are built relative to it, so the scripts work from any working directory.
BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseRagSettings):
    """All configurable values of the RAG service, overridable via RAG_* env vars."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",               # RAG_TOP_K -> top_k; prefix avoids clashes with other services
        env_file=BASE_DIR / ".env",      # optional .env file with the same variable names
    )

    # Relative paths (e.g. RAG_DATA_DIR=docs) are resolved against this folder.
    base_dir: ClassVar[Path] = BASE_DIR

    # =========================================================================
    # Data / documents
    # =========================================================================
    data_dir: Path = Field(Path("data"), validate_default=True)   # folder that holds the PDFs to index
    pdf_glob: str = "*.pdf"              # file pattern used to find PDFs inside data_dir

    # =========================================================================
    # PDF-specific overrides of the shared defaults
    # =========================================================================
    chroma_collection_name: str = "pdf_documents"   # collection (like a table) holding the chunks

    # Instructions given to the LLM before every conversation. It forces the model to
    # answer only from the retrieved PDF content and to admit when the answer isn't there.
    system_prompt: str = (
        "You are a helpful assistant that answers questions using ONLY the provided "
        "context from PDF documents. If the answer is not in the context, say you "
        "don't know based on the document. Be concise, and cite page numbers like "
        "(p. 3) when relevant."
    )

    @field_validator("data_dir")
    @classmethod
    def _resolve_data_dir(cls, path: Path) -> Path:
        return cls.resolve_path(path)


# Single shared instance, created once at import time (env vars are read here).
settings = Settings()
