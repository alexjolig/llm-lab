"""Tests for agent/knowledge.py using a real ChromaDB in a temp dir and fake embeddings."""

from agent.knowledge import KnowledgeBase, format_confluence_hit, format_pdf_hit


def test_retrieve_returns_labelled_passages_best_first(pdf_kb):
    result = pdf_kb.retrieve("how long does a match last", k=2)

    first, second = result.split("\n\n---\n\n")
    assert first == "[rules.pdf, page 30]\nmatch lasts ninety minutes"
    assert second.startswith("[rules.pdf, page 50]")


def test_retrieve_defaults_to_top_k(pdf_kb, monkeypatch):
    monkeypatch.setattr(pdf_kb.store.settings, "top_k", 1)
    assert "---" not in pdf_kb.retrieve("match")


def test_missing_index_returns_hint_without_creating_it(make_store):
    store = make_store("missing")
    kb = KnowledgeBase("PDF", store, format_pdf_hit, "Run ingest in rag-pdf.")

    assert kb.retrieve("anything") == "The PDF index is empty or missing. Run ingest in rag-pdf."
    assert store.get_collection(create=False) is None  # nothing was created


def test_empty_index_returns_hint(make_store):
    store = make_store("empty")
    store.get_collection()  # exists, but no chunks
    kb = KnowledgeBase("Confluence", store, format_confluence_hit, "Run ingest.")
    assert "Confluence index is empty" in kb.retrieve("anything")


def test_embedding_model_mismatch_is_reported_not_raised(pdf_kb, monkeypatch):
    monkeypatch.setattr(pdf_kb.store.settings, "embedding_model", "another-model")
    assert "can't be searched" in pdf_kb.retrieve("match")


def test_hit_formatters():
    assert format_pdf_hit({"source": "a.pdf", "page": 3}) == "[a.pdf, page 3]"
    assert format_confluence_hit({"title": "Guide", "url": "https://w/1"}) == '[Page: "Guide" - https://w/1]'
