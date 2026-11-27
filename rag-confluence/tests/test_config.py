"""Tests for config.py: defaults, RAG_CONFLUENCE_* env overrides, .env files and validation."""

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from config import BASE_DIR, Settings


@pytest.fixture
def clean_env(monkeypatch):
    """Remove any RAG_CONFLUENCE_* variables from the real environment so tests see pure defaults."""
    for name in list(os.environ):
        if name.upper().startswith("RAG_CONFLUENCE_"):
            monkeypatch.delenv(name)


def make(**kwargs) -> Settings:
    """Build Settings without reading the service's real .env file."""
    return Settings(_env_file=None, **kwargs)


def test_defaults(clean_env):
    s = make()
    # Confluence
    assert s.url == ""
    assert s.username == ""
    assert s.api_token.get_secret_value() == ""
    assert s.space_keys == []
    assert s.page_ids == []
    assert s.cql == ""
    assert s.page_batch_size == 50
    assert s.max_pages == 0
    assert s.request_timeout_seconds == 30
    assert s.verify_ssl is True
    # Same defaults as rag-pdf
    assert s.ollama_base_url == "http://localhost:11434"
    assert s.ollama_timeout_seconds == 120
    assert s.chat_model == "llama3.1:8b"
    assert s.embedding_model == "nomic-embed-text"
    assert s.embed_document_prefix == "search_document: "
    assert s.embed_query_prefix == "search_query: "
    assert s.embed_batch_size == 32
    assert s.chunk_size == 800
    assert s.chunk_overlap == 120
    assert s.chroma_persist_dir == BASE_DIR / "chroma_db"
    assert s.chroma_collection_name == "confluence_pages"
    assert s.chroma_distance_metric == "cosine"
    assert s.top_k == 4
    assert s.temperature == 0.1
    assert s.context_window == 8192
    assert s.chat_history_turns == 3
    assert s.show_sources is True
    assert "Confluence" in s.system_prompt


def test_env_vars_override_and_are_type_converted(clean_env, monkeypatch):
    monkeypatch.setenv("RAG_CONFLUENCE_URL", "https://x.atlassian.net/wiki/")
    monkeypatch.setenv("RAG_CONFLUENCE_USERNAME", "me@example.com")
    monkeypatch.setenv("RAG_CONFLUENCE_API_TOKEN", "tok")
    monkeypatch.setenv("RAG_CONFLUENCE_TOP_K", "5")
    monkeypatch.setenv("RAG_CONFLUENCE_VERIFY_SSL", "false")

    s = make()

    assert s.url == "https://x.atlassian.net/wiki"  # trailing slash stripped
    assert s.username == "me@example.com"
    assert s.api_token.get_secret_value() == "tok"
    assert s.top_k == 5
    assert s.verify_ssl is False


def test_api_token_is_hidden_in_repr(clean_env, monkeypatch):
    monkeypatch.setenv("RAG_CONFLUENCE_API_TOKEN", "super-secret")
    assert "super-secret" not in repr(make())


def test_lists_accept_comma_separated_strings(clean_env, monkeypatch):
    monkeypatch.setenv("RAG_CONFLUENCE_SPACE_KEYS", "ENG, HR ,,OPS")
    monkeypatch.setenv("RAG_CONFLUENCE_PAGE_IDS", "123,456")

    s = make()

    assert s.space_keys == ["ENG", "HR", "OPS"]
    assert s.page_ids == ["123", "456"]


def test_lists_accept_python_lists():
    assert make(space_keys=["A", "B"]).space_keys == ["A", "B"]


def test_unprefixed_or_other_service_env_vars_are_ignored(clean_env, monkeypatch):
    monkeypatch.setenv("TOP_K", "99")
    monkeypatch.setenv("RAG_TOP_K", "98")  # belongs to rag-pdf
    assert make().top_k == 4


def test_invalid_env_value_fails_fast(clean_env, monkeypatch):
    monkeypatch.setenv("RAG_CONFLUENCE_MAX_PAGES", "lots")
    with pytest.raises(ValidationError):
        make()


def test_dotenv_file_is_read_and_env_var_wins(clean_env, tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("RAG_CONFLUENCE_SPACE_KEYS=DOCS\nRAG_CONFLUENCE_TOP_K=3\nUNRELATED=x\n")
    monkeypatch.setenv("RAG_CONFLUENCE_TOP_K", "5")

    s = Settings(_env_file=env_file)

    assert s.space_keys == ["DOCS"]
    assert s.top_k == 5


def test_relative_chroma_path_resolves_against_service_folder(clean_env, monkeypatch):
    monkeypatch.setenv("RAG_CONFLUENCE_CHROMA_PERSIST_DIR", "db")
    assert make().chroma_persist_dir == BASE_DIR / "db"
    monkeypatch.setenv("RAG_CONFLUENCE_CHROMA_PERSIST_DIR", "/abs/db")
    assert make().chroma_persist_dir == Path("/abs/db")


def test_overlap_not_smaller_than_chunk_size_is_rejected(clean_env):
    with pytest.raises(ValidationError, match="chunk_overlap"):
        make(chunk_size=100, chunk_overlap=100)
