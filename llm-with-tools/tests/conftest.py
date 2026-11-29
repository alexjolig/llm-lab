"""Shared pytest fixtures.

Tests must not need a running Ollama server or the real rag-* indexes, so:
  - FakeToolModel stands in for ChatOllama and replays scripted AI messages (incl. tool calls),
  - knowledge bases use a real ChromaDB in a temp dir with a deterministic fake embedding.
"""

import math
import string

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from pydantic import Field

from agent.knowledge import KnowledgeBase, format_pdf_hit
from config import settings
from shared_tools.ollama_client import OllamaClient
from shared_tools.vector_store import VectorStore


class FakeToolModel(GenericFakeChatModel):
    """Replays `messages` in order and records what it was asked and which tools were bound."""

    seen: list = Field(default_factory=list)   # message lists the model received
    bound: list = Field(default_factory=list)  # names of the tools passed to bind_tools

    def bind_tools(self, tools, **kwargs):
        self.bound = [t.name for t in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def fake_embed(texts: list[str], prefix: str = "") -> list[list[float]]:
    """Normalised letter-frequency vectors: texts sharing letters are similar."""
    vectors = []
    for text in texts:
        counts = [text.lower().count(ch) for ch in string.ascii_lowercase]
        norm = math.sqrt(sum(c * c for c in counts)) or 1.0
        vectors.append([c / norm + 1e-6 for c in counts])
    return vectors


@pytest.fixture
def make_store(tmp_path, monkeypatch):
    """Factory for a VectorStore on a temp chroma dir, with fake embeddings."""
    ollama = OllamaClient(settings)
    monkeypatch.setattr(ollama, "embed", fake_embed)

    def _make(name="docs"):
        source = settings.model_copy(
            update={"chroma_persist_dir": tmp_path / name, "chroma_collection_name": name}
        )
        return VectorStore(source, ollama)

    return _make


@pytest.fixture
def pdf_kb(make_store):
    """A PDF knowledge base with two indexed chunks."""
    store = make_store("pdf")
    store.add(
        store.get_collection(),
        ids=["rules.pdf:p30:c0", "rules.pdf:p50:c0"],
        texts=["match lasts ninety minutes", "offside rule details"],
        metadatas=[
            {"source": "rules.pdf", "page": 30, "chunk_index": 0},
            {"source": "rules.pdf", "page": 50, "chunk_index": 0},
        ],
    )
    return KnowledgeBase("PDF", store, format_pdf_hit, "Run ingest in rag-pdf.")
