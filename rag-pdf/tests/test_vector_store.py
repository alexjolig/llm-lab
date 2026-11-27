"""Tests for rag/vector_store.py using a real ChromaDB in a temp dir and fake embeddings."""

import pytest

from config import settings
from rag import vector_store
from rag.chunking import Chunk


def _chunks():
    return [
        Chunk(text="apple apple apple", source="fruit.pdf", page=1, chunk_index=0),
        Chunk(text="zebra zoo zigzag", source="animals.pdf", page=2, chunk_index=0),
        Chunk(text="banana bandana", source="fruit.pdf", page=3, chunk_index=1),
    ]


def test_new_collection_records_embedding_model_and_metric(collection):
    assert collection.name == settings.chroma_collection_name
    assert collection.metadata["embedding_model"] == settings.embedding_model
    assert collection.metadata["hnsw:space"] == settings.chroma_distance_metric
    assert collection.count() == 0


def test_get_collection_reopens_existing_without_overwriting_metadata(collection, monkeypatch):
    vector_store.add_chunks(collection, _chunks())
    # Simulate the user changing the embedding model (e.g. via RAG_EMBEDDING_MODEL).
    monkeypatch.setattr(settings, "embedding_model", "another-model")

    reopened = vector_store.get_collection()

    assert reopened.count() == 3
    # Metadata must still describe the model the index was really built with.
    assert reopened.metadata["embedding_model"] != "another-model"


def test_get_collection_reset_wipes_data(collection):
    vector_store.add_chunks(collection, _chunks())
    assert vector_store.get_collection(reset=True).count() == 0


def test_reset_on_missing_collection_does_not_fail(tmp_config, fake_embeddings):
    assert vector_store.get_collection(reset=True).count() == 0


def test_check_embedding_model_passes_when_matching(collection):
    vector_store.check_embedding_model(collection)  # should not raise


def test_check_embedding_model_raises_on_mismatch(collection, monkeypatch):
    monkeypatch.setattr(settings, "embedding_model", "another-model")
    with pytest.raises(RuntimeError, match="--reset"):
        vector_store.check_embedding_model(collection)


def test_add_chunks_stores_ids_text_and_metadata(collection):
    vector_store.add_chunks(collection, _chunks())

    stored = collection.get(ids=["fruit.pdf:p1:c0"], include=["documents", "metadatas"])
    assert stored["documents"] == ["apple apple apple"]
    assert stored["metadatas"] == [{"source": "fruit.pdf", "page": 1, "chunk_index": 0}]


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
    vector_store.add_chunks(collection, _chunks())  # same ids -> upsert, no duplicates
    assert collection.count() == 3


def test_add_chunks_with_empty_list_does_nothing(collection, monkeypatch):
    monkeypatch.setattr(vector_store, "embed", lambda *a, **k: pytest.fail("embed called"))
    vector_store.add_chunks(collection, [])
    assert collection.count() == 0


def test_delete_source_removes_only_that_file(collection):
    vector_store.add_chunks(collection, _chunks())
    vector_store.delete_source(collection, "fruit.pdf")

    remaining = collection.get(include=["metadatas"])["metadatas"]
    assert [m["source"] for m in remaining] == ["animals.pdf"]


def test_search_returns_most_similar_chunk_first(collection):
    vector_store.add_chunks(collection, _chunks())

    hits = vector_store.search(collection, "zebra zigzag", k=2)

    assert len(hits) == 2
    assert hits[0]["text"] == "zebra zoo zigzag"
    assert hits[0]["source"] == "animals.pdf"
    assert hits[0]["page"] == 2
    assert hits[0]["distance"] <= hits[1]["distance"]
    assert set(hits[0]) == {"text", "source", "page", "distance"}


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
