"""Shared pytest fixtures.

Unit tests must not depend on a running Ollama server or on the real ./chroma_db folder,
so these fixtures:
  - point ChromaDB and the data folder at temporary directories, and
  - replace the Ollama embedding call with a fast, deterministic fake.
"""

import math
import string

import pytest

from config import settings
from rag import ollama_client, vector_store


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


@pytest.fixture
def tmp_config(tmp_path, monkeypatch):
    """Redirect all on-disk locations in `settings` to a fresh temporary directory."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(settings, "data_dir", data_dir)
    monkeypatch.setattr(settings, "chroma_persist_dir", tmp_path / "chroma_db")
    monkeypatch.setattr(settings, "chroma_collection_name", "test_collection")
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
