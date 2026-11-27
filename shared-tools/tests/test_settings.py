"""Tests for shared_tools/settings.py: common defaults, path resolution and validation."""

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.conftest import DemoSettings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("SHARED_TOOLS_TEST_"):
            monkeypatch.delenv(name)


def test_defaults():
    s = DemoSettings()
    assert s.ollama_base_url == "http://localhost:11434"
    assert s.chat_model == "llama3.1:8b"
    assert s.embedding_model == "nomic-embed-text"
    assert (s.chunk_size, s.chunk_overlap) == (800, 120)
    assert s.chroma_persist_dir == Path("/service/chroma_db")
    assert s.top_k == 4


def test_subclass_env_prefix_is_used(monkeypatch):
    monkeypatch.setenv("SHARED_TOOLS_TEST_TOP_K", "7")
    monkeypatch.setenv("TOP_K", "99")
    assert DemoSettings().top_k == 7


def test_relative_paths_resolve_against_base_dir(monkeypatch):
    monkeypatch.setenv("SHARED_TOOLS_TEST_CHROMA_PERSIST_DIR", "db")
    assert DemoSettings().chroma_persist_dir == Path("/service/db")
    assert DemoSettings(chroma_persist_dir="/abs/db").chroma_persist_dir == Path("/abs/db")


def test_overlap_not_smaller_than_chunk_size_is_rejected():
    with pytest.raises(ValidationError, match="chunk_overlap"):
        DemoSettings(chunk_size=100, chunk_overlap=100)
