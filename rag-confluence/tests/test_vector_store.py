"""Tests for rag/vector_store.py using a real ChromaDB in a temp dir and fake embeddings."""

import pytest

from config import settings
from rag import vector_store
from rag.chunking import Chunk


def _chunk(page_id, text, title="T", version=1, idx=0):
    return Chunk(
        text=text, page_id=page_id, title=title, space="ENG",
        url=f"https://wiki.example.com/{page_id}", version=version, chunk_index=idx,
    )


def _chunks():
    return [
        _chunk("1", "apple apple apple", title="Fruit", version=2),
        _chunk("2", "zebra zoo zigzag", title="Animals", version=5),
        _chunk("1", "banana bandana", title="Fruit", version=2, idx=1),
    ]


def test_new_collection_records_embedding_model_and_metric(collection):
    assert collection.name == settings.chroma_collection_name
    assert collection.metadata["embedding_model"] == settings.embedding_model
    assert collection.metadata["hnsw:space"] == settings.chroma_distance_metric
    assert collection.count() == 0


def test_get_collection_reopens_existing_without_overwriting_metadata(collection, monkeypatch):
    vector_store.add_chunks(collection, _chunks())
    monkeypatch.setattr(settings, "embedding_model", "another-model")

    reopened = vector_store.get_collection()

    assert reopened.count() == 3
    assert reopened.metadata["embedding_model"] != "another-model"


def test_get_collection_reset_wipes_data(collection):
    vector_store.add_chunks(collection, _chunks())
    assert vector_store.get_collection(reset=True).count() == 0


def test_reset_on_missing_collection_does_not_fail(tmp_config, fake_embeddings):
    assert vector_store.get_collection(reset=True).count() == 0


def test_check_embedding_model_passes_when_matching(collection):
    vector_store.check_embedding_model(collection)


def test_check_embedding_model_raises_on_mismatch(collection, monkeypatch):
    monkeypatch.setattr(settings, "embedding_model", "another-model")
    with pytest.raises(RuntimeError, match="--reset"):
        vector_store.check_embedding_model(collection)


def test_add_chunks_stores_ids_text_and_metadata(collection):
    vector_store.add_chunks(collection, _chunks())

    stored = collection.get(ids=["1:c0"], include=["documents", "metadatas"])
    assert stored["documents"] == ["apple apple apple"]
    assert stored["metadatas"] == [{
        "page_id": "1", "title": "Fruit", "space": "ENG",
        "url": "https://wiki.example.com/1", "version": 2, "chunk_index": 0,
    }]


def test_add_chunks_uses_document_prefix(collection, monkeypatch):
    seen = {}

    def spy(texts, prefix=""):
        seen["prefix"] = prefix
        return [[1.0, 0.0]] * len(texts)

    monkeypatch.setattr(vector_store, "embed", spy)
    vector_store.add_chunks(collection, _chunks()[:1])
    assert seen["prefix"] == settings.embed_document_prefix


def test_add_chunks_is_idempotent(collection):
    vector_store.add_chunks(collection, _chunks())
    vector_store.add_chunks(collection, _chunks())
    assert collection.count() == 3


def test_add_chunks_with_empty_list_does_nothing(collection, monkeypatch):
    monkeypatch.setattr(vector_store, "embed", lambda *a, **k: pytest.fail("embed called"))
    vector_store.add_chunks(collection, [])
    assert collection.count() == 0


def test_indexed_page_versions(collection):
    assert vector_store.indexed_page_versions(collection) == {}
    vector_store.add_chunks(collection, _chunks())
    assert vector_store.indexed_page_versions(collection) == {"1": 2, "2": 5}


def test_delete_page_removes_only_that_page(collection):
    vector_store.add_chunks(collection, _chunks())
    vector_store.delete_page(collection, "1")

    remaining = collection.get(include=["metadatas"])["metadatas"]
    assert [m["page_id"] for m in remaining] == ["2"]


def test_search_returns_most_similar_chunk_first(collection):
    vector_store.add_chunks(collection, _chunks())

    hits = vector_store.search(collection, "zebra zigzag", k=2)

    assert len(hits) == 2
    assert hits[0] == {
        "text": "zebra zoo zigzag", "title": "Animals",
        "url": "https://wiki.example.com/2", "distance": hits[0]["distance"],
    }
    assert hits[0]["distance"] <= hits[1]["distance"]


def test_search_defaults_to_top_k(collection, monkeypatch):
    vector_store.add_chunks(collection, _chunks())
    monkeypatch.setattr(settings, "top_k", 1)
    assert len(vector_store.search(collection, "apple")) == 1


def test_search_uses_query_prefix(collection, monkeypatch):
    vector_store.add_chunks(collection, _chunks())
    seen = {}
    real = vector_store.embed

    def spy(texts, prefix=""):
        seen["prefix"] = prefix
        return real(texts, prefix)

    monkeypatch.setattr(vector_store, "embed", spy)
    vector_store.search(collection, "apple", k=1)
    assert seen["prefix"] == settings.embed_query_prefix
