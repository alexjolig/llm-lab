"""Tests for config.py: agent-specific settings, env prefix, paths and validation."""

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from config import BASE_DIR, Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("LLM_TOOLS_"):
            monkeypatch.delenv(name)


def make(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


def test_defaults_point_at_the_rag_services_indexes():
    s = make()
    assert s.pdf_chroma_persist_dir == (BASE_DIR / "../rag-pdf/chroma_db").resolve()
    assert s.pdf_collection_name == "pdf_documents"
    assert s.confluence_chroma_persist_dir == (BASE_DIR / "../rag-confluence/chroma_db").resolve()
    assert s.confluence_collection_name == "confluence_pages"
    # Shared defaults must match the rag services, or the indexes can't be searched.
    assert s.embedding_model == "nomic-embed-text"
    assert s.embed_query_prefix == "search_query: "
    assert s.timezone == ""
    assert s.recursion_limit == 12


def test_env_prefix(monkeypatch):
    monkeypatch.setenv("LLM_TOOLS_CHAT_MODEL", "qwen3:8b")
    monkeypatch.setenv("LLM_TOOLS_SHOW_TOOL_CALLS", "false")
    monkeypatch.setenv("RAG_CHAT_MODEL", "ignored")  # belongs to rag-pdf
    s = make()
    assert s.chat_model == "qwen3:8b"
    assert s.show_tool_calls is False


def test_index_dirs_resolve_relative_to_service(monkeypatch):
    monkeypatch.setenv("LLM_TOOLS_PDF_CHROMA_PERSIST_DIR", "idx")
    monkeypatch.setenv("LLM_TOOLS_CONFLUENCE_CHROMA_PERSIST_DIR", "/abs/idx")
    s = make()
    assert s.pdf_chroma_persist_dir == BASE_DIR / "idx"
    assert s.confluence_chroma_persist_dir == Path("/abs/idx")


def test_valid_timezone_is_accepted():
    assert make(timezone=" Europe/Rome ").timezone == "Europe/Rome"


def test_unknown_timezone_fails_fast():
    with pytest.raises(ValidationError, match="unknown timezone"):
        make(timezone="Europe/Rom")
