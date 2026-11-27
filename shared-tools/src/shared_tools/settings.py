"""Configuration fields shared by every RAG service.

`BaseRagSettings` holds everything that isn't specific to a document source: Ollama,
models, chunking, ChromaDB, retrieval and generation. Each service subclasses it,
sets its own env-var prefix / .env file / base folder, and adds source-specific fields:

    BASE_DIR = Path(__file__).resolve().parent

    class Settings(BaseRagSettings):
        model_config = SettingsConfigDict(env_prefix="RAG_", env_file=BASE_DIR / ".env")
        base_dir: ClassVar[Path] = BASE_DIR
        chroma_collection_name: str = "pdf_documents"
        ...

Values from the environment are validated and converted to the right type
(e.g. "5" -> int 5, "false" -> bool False), so a typo fails fast at startup.
"""

from pathlib import Path
from typing import ClassVar

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class BaseRagSettings(BaseSettings):
    """Settings common to all RAG services. Subclass it; don't instantiate it directly."""

    model_config = SettingsConfigDict(
        env_file_encoding="utf-8",
        extra="ignore",  # ignore unrelated variables in .env
    )

    # Folder that relative paths (e.g. chroma_persist_dir="chroma_db") are resolved against.
    # Services set it to their own folder so behaviour doesn't depend on the working directory.
    base_dir: ClassVar[Path] = Path.cwd()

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
    # Documents are split into small overlapping pieces ("chunks") so that retrieval can
    # return only the relevant parts instead of whole pages or documents.
    # =========================================================================
    chunk_size: int = 800        # target characters per chunk (500-1000 is a good start)
    chunk_overlap: int = 120     # characters repeated between neighbouring chunks (~10-20% of chunk_size)
                                 # so a sentence cut at a boundary still appears whole in one chunk

    # =========================================================================
    # Vector database (ChromaDB)
    # Stores each chunk's text, its embedding vector and its metadata.
    # =========================================================================
    # On-disk folder where ChromaDB saves its data (relative -> inside base_dir).
    chroma_persist_dir: Path = Field(Path("chroma_db"), validate_default=True)
    chroma_collection_name: str = "documents"   # collection (like a table) holding the chunks
    chroma_distance_metric: str = "cosine"      # vector similarity: "cosine", "l2" or "ip"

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
    show_sources: bool = True    # print where the context came from after each answer

    # Instructions given to the LLM before every conversation. Services override it to
    # describe their own documents and citation style.
    system_prompt: str = (
        "You are a helpful assistant that answers questions using ONLY the provided "
        "context. If the answer is not in the context, say you don't know. Be concise."
    )

    # =========================================================================
    # Validation
    # =========================================================================
    @classmethod
    def resolve_path(cls, path: Path) -> Path:
        """Take relative paths relative to the service folder (base_dir), not the current
        working directory. Subclasses can reuse it in validators for their own path fields."""
        return path if path.is_absolute() else cls.base_dir / path

    @field_validator("chroma_persist_dir")
    @classmethod
    def _resolve_chroma_persist_dir(cls, path: Path) -> Path:
        return cls.resolve_path(path)

    @model_validator(mode="after")
    def _check_chunking(self):
        """Catch an invalid chunk configuration at startup rather than mid-indexing."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self
