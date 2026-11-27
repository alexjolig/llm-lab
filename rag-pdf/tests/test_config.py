"""Tests for config.py: defaults, RAG_* environment overrides, .env files and validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from config import BASE_DIR, Settings


@pytest.fixture
def clean_env(monkeypatch):
    """Remove any RAG_* variables from the real environment so tests see pure defaults."""
    import os

    for name in list(os.environ):
        if name.upper().startswith("RAG_"):
            monkeypatch.delenv(name)


def make(**kwargs) -> Settings:
    """Build Settings without reading the service's real .env file."""
    return Settings(_env_file=None, **kwargs)


def test_defaults(clean_env):
    s = make()
    assert s.ollama_base_url == "http://localhost:11434"
    assert s.ollama_timeout_seconds == 120
    assert s.chat_model == "llama3.1:8b"
    assert s.embedding_model == "nomic-embed-text"
    assert s.embed_document_prefix == "search_document: "
    assert s.embed_query_prefix == "search_query: "
    assert s.embed_batch_size == 32
    assert s.data_dir == BASE_DIR / "data"
    assert s.pdf_glob == "*.pdf"
    assert s.chunk_size == 800
    assert s.chunk_overlap == 120
    assert s.chroma_persist_dir == BASE_DIR / "chroma_db"
    assert s.chroma_collection_name == "pdf_documents"
    assert s.chroma_distance_metric == "cosine"
    assert s.top_k == 4
    assert s.temperature == 0.1
    assert s.context_window == 8192
    assert s.chat_history_turns == 3
    assert s.show_sources is True
    assert s.system_prompt.startswith("You are a helpful assistant")


def test_env_vars_override_and_are_type_converted(clean_env, monkeypatch):
    monkeypatch.setenv("RAG_CHAT_MODEL", "llama3.2:3b")
    monkeypatch.setenv("RAG_TOP_K", "5")
    monkeypatch.setenv("RAG_TEMPERATURE", "0.7")
    monkeypatch.setenv("RAG_SHOW_SOURCES", "false")
    monkeypatch.setenv("RAG_OLLAMA_BASE_URL", "http://gpu-box:11434")

    s = make()

    assert s.chat_model == "llama3.2:3b"
    assert s.top_k == 5
    assert s.temperature == 0.7
    assert s.show_sources is False
    assert s.ollama_base_url == "http://gpu-box:11434"


def test_env_var_names_are_case_insensitive(clean_env, monkeypatch):
    monkeypatch.setenv("rag_top_k", "2")
    assert make().top_k == 2


def test_unprefixed_env_vars_are_ignored(clean_env, monkeypatch):
    # Without the RAG_ prefix the variable belongs to someone else (e.g. another service).
    monkeypatch.setenv("TOP_K", "99")
    assert make().top_k == 4


def test_invalid_env_value_fails_fast(clean_env, monkeypatch):
    monkeypatch.setenv("RAG_TOP_K", "not-a-number")
    with pytest.raises(ValidationError):
        make()


def test_dotenv_file_is_read(clean_env, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("RAG_CHUNK_SIZE=1000\nRAG_CHUNK_OVERLAP=150\nUNRELATED=x\n")

    s = Settings(_env_file=env_file)

    assert (s.chunk_size, s.chunk_overlap) == (1000, 150)


def test_env_var_beats_dotenv_file(clean_env, tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("RAG_TOP_K=3\n")
    monkeypatch.setenv("RAG_TOP_K", "5")
    assert Settings(_env_file=env_file).top_k == 5


def test_relative_paths_resolve_against_service_folder(clean_env, monkeypatch):
    monkeypatch.setenv("RAG_DATA_DIR", "docs")
    monkeypatch.setenv("RAG_CHROMA_PERSIST_DIR", "/abs/db")

    s = make()

    assert s.data_dir == BASE_DIR / "docs"
    assert s.chroma_persist_dir == Path("/abs/db")


def test_overlap_not_smaller_than_chunk_size_is_rejected(clean_env):
    with pytest.raises(ValidationError, match="chunk_overlap"):
        make(chunk_size=100, chunk_overlap=100)
