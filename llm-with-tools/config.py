"""Central configuration for the LLM-with-tools service.

The settings common to every service (Ollama, models, generation, ...) come from
`shared_tools.settings.BaseRagSettings`; this file adds the agent-specific parts. Each
value can be set in three ways, highest priority first:

  1. Environment variable named LLM_TOOLS_<FIELD_NAME> (case-insensitive), e.g.
         export LLM_TOOLS_CHAT_MODEL="qwen3:8b"
         export LLM_TOOLS_TIMEZONE="Europe/Rome"
  2. A `.env` file in this folder with the same variable names (see .env.example).
  3. The default value (here or in BaseRagSettings).

The document tools don't index anything themselves: they search the ChromaDB indexes
built by the rag-pdf and rag-confluence services (`uv run python ingest.py` there).

The rest of the code uses the shared instance:  `from config import settings`
"""

from pathlib import Path
from typing import ClassVar
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, field_validator
from pydantic_settings import SettingsConfigDict

from shared_tools.settings import BaseRagSettings

# Absolute path of the service root (the folder containing this file).
BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseRagSettings):
    """All configurable values of the service, overridable via LLM_TOOLS_* env vars.

    Where each group of settings is used:
      - chat_model, temperature, context_window, ollama_*  -> ChatOllama in agent/graph.py
      - embedding_model, embed_query_prefix, top_k         -> searching the indexes (agent/knowledge.py)
      - pdf_* / confluence_*                                -> which indexes to search, and the
                                                               search tools' descriptions (agent/tools.py)
      - timezone                                            -> get_current_datetime (agent/tools.py)
      - system_prompt, chat_history_turns                   -> every model call (agent/graph.py)
      - recursion_limit, show_tool_calls                    -> chat.py

    Note: the inherited chroma_persist_dir / chroma_collection_name / chunk_* fields are
    not used here; the agent reads two existing indexes configured below.
    """

    model_config = SettingsConfigDict(
        env_prefix="LLM_TOOLS_",         # LLM_TOOLS_TOP_K -> top_k; avoids clashes with other services
        env_file=BASE_DIR / ".env",      # optional .env file with the same variable names
    )

    # Relative paths (e.g. LLM_TOOLS_PDF_CHROMA_PERSIST_DIR=../rag-pdf/chroma_db) are
    # resolved against this folder.
    base_dir: ClassVar[Path] = BASE_DIR

    # =========================================================================
    # Knowledge sources: indexes built by the rag-pdf / rag-confluence services.
    # The embedding_model (and prefixes) must match the ones used to build them.
    # =========================================================================
    pdf_chroma_persist_dir: Path = Field(Path("../rag-pdf/chroma_db"), validate_default=True)
    pdf_collection_name: str = "pdf_documents"
    confluence_chroma_persist_dir: Path = Field(Path("../rag-confluence/chroma_db"), validate_default=True)
    confluence_collection_name: str = "confluence_pages"

    # Tool descriptions are what the LLM reads to decide which tool to call, so describe
    # what your documents are about (e.g. "football and basketball rule books").
    pdf_tool_description: str = (
        "Search the indexed PDF documents and return the most relevant passages with their "
        "file name and page number. Use it for any question about the content of the PDF "
        "documents (e.g. sports rules such as football or basketball)."
    )
    confluence_tool_description: str = (
        "Search the indexed Confluence pages (the company's internal documentation / wiki) "
        "and return the most relevant passages with page title and link. Use it for any "
        "question about internal processes, policies, guides or other Confluence content."
    )

    # =========================================================================
    # Other tools
    # =========================================================================
    timezone: str = ""   # IANA name for the date/time tool, e.g. "Europe/Rome" ("" = system local time)

    # =========================================================================
    # Agent
    # =========================================================================
    recursion_limit: int = 12    # max graph steps per question (guards against tool-call loops)
    show_tool_calls: bool = True # print which tools the agent calls, with their arguments

    # Kept short on purpose: tool *descriptions* do the routing, and long tool lists in the
    # system prompt made llama3.1:8b produce worse tool arguments in testing.
    system_prompt: str = (
        "You are a helpful assistant with access to tools.\n"
        "- Use a tool only when the request needs it: questions about the PDF documents or the "
        "Confluence pages, the current date or time, or adding numbers.\n"
        "- For greetings, thanks, or questions about yourself, just reply naturally and "
        "don't mention tools.\n"
        "- When you answer from document search results, use only those results and cite "
        "their sources (file and page, or page title). If they don't contain the answer, say so.\n"
        "Be concise."
    )

    # =========================================================================
    # Validation
    # =========================================================================
    @field_validator("pdf_chroma_persist_dir", "confluence_chroma_persist_dir")
    @classmethod
    def _resolve_index_dirs(cls, path: Path) -> Path:
        return cls.resolve_path(path).resolve()

    @field_validator("timezone")
    @classmethod
    def _check_timezone(cls, tz: str) -> str:
        """Fail at startup on a typo like "Europe/Rom" instead of when the tool is called."""
        tz = tz.strip()
        if tz:
            try:
                ZoneInfo(tz)
            except (ZoneInfoNotFoundError, ValueError) as exc:
                raise ValueError(f"unknown timezone {tz!r}") from exc
        return tz


# Single shared instance, created once at import time (env vars are read here).
settings = Settings()
