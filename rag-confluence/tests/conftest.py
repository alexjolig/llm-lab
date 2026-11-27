"""Shared pytest fixtures.

Unit tests must not depend on a running Ollama server, a real Confluence instance or the
real ./chroma_db folder, so these fixtures:
  - point ChromaDB at a temporary directory and set a fake Confluence configuration,
  - replace the Ollama embedding call with a fast, deterministic fake.
"""

import math
import string

import pytest
from pydantic import SecretStr

from config import settings
from rag import ollama_client, vector_store
from rag.confluence_client import ConfluencePage


def fake_embed(texts: list[str], prefix: str = "") -> list[list[float]]:
    """Deterministic stand-in for the real embedding model.

    Builds a normalised letter-frequency vector (26 dims, one per a-z) for each text.
    Texts sharing many letters get similar vectors, which is enough to test that
    similarity search returns the expected chunk. The prefix is ignored on purpose so
    documents and queries land in the same "space".
    """
    vectors = []
    for text in texts:
        counts = [text.lower().count(ch) for ch in string.ascii_lowercase]
        norm = math.sqrt(sum(c * c for c in counts)) or 1.0
        vectors.append([c / norm + 1e-6 for c in counts])  # +epsilon avoids all-zero vectors
    return vectors


def make_page(page_id="1", title="Page", text="some text", version=1, space="ENG") -> ConfluencePage:
    """Convenience factory for ConfluencePage objects in tests."""
    return ConfluencePage(
        page_id=page_id,
        title=title,
        space=space,
        url=f"https://wiki.example.com/pages/{page_id}",
        version=version,
        text=text,
    )


@pytest.fixture
def tmp_config(tmp_path, monkeypatch):
    """Isolated settings: temp ChromaDB folder and a fake Confluence selection."""
    monkeypatch.setattr(settings, "chroma_persist_dir", tmp_path / "chroma_db")
    monkeypatch.setattr(settings, "chroma_collection_name", "test_collection")
    monkeypatch.setattr(settings, "url", "https://wiki.example.com")
    monkeypatch.setattr(settings, "username", "")
    monkeypatch.setattr(settings, "api_token", SecretStr("secret-token"))
    monkeypatch.setattr(settings, "space_keys", ["ENG"])
    monkeypatch.setattr(settings, "page_ids", [])
    monkeypatch.setattr(settings, "cql", "")
    monkeypatch.setattr(settings, "max_pages", 0)
    return settings


@pytest.fixture
def fake_embeddings(monkeypatch):
    """Replace the embedding call used by the vector store with fake_embed."""
    monkeypatch.setattr(ollama_client.ollama, "embed", fake_embed)
    return fake_embed


@pytest.fixture
def collection(tmp_config, fake_embeddings):
    """An empty ChromaDB collection in a temp dir, with fake embeddings active."""
    return vector_store.get_collection()
