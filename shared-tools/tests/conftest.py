"""Shared pytest fixtures.

Unit tests must not depend on a running Ollama server or on a real chroma_db folder, so
these fixtures build settings pointing at a temporary directory and replace the Ollama
embedding call with a fast, deterministic fake.
"""

import math
import string
from pathlib import Path
from typing import ClassVar

import pytest
from pydantic_settings import SettingsConfigDict

from shared_tools.ollama_client import OllamaClient
from shared_tools.settings import BaseRagSettings
from shared_tools.vector_store import VectorStore


class DemoSettings(BaseRagSettings):
    """A minimal service-style subclass used by the tests."""

    model_config = SettingsConfigDict(env_prefix="SHARED_TOOLS_TEST_")
    base_dir: ClassVar[Path] = Path("/service")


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
def settings(tmp_path):
    return DemoSettings(chroma_persist_dir=tmp_path / "chroma_db", chroma_collection_name="test_collection")


@pytest.fixture
def ollama(settings, monkeypatch):
    client = OllamaClient(settings)
    monkeypatch.setattr(client, "embed", fake_embed)
    return client


@pytest.fixture
def store(settings, ollama):
    return VectorStore(settings, ollama)


@pytest.fixture
def collection(store):
    """An empty ChromaDB collection in a temp dir, with fake embeddings active."""
    return store.get_collection()
