"""Tests for shared_tools/vector_store.py using a real ChromaDB in a temp dir and fake embeddings."""

import pytest

IDS = ["fruit:c0", "animals:c0", "fruit:c1"]
TEXTS = ["apple apple apple", "zebra zoo zigzag", "banana bandana"]
METAS = [{"doc": "fruit", "n": 0}, {"doc": "animals", "n": 0}, {"doc": "fruit", "n": 1}]


def _add(store, collection):
    store.add(collection, IDS, TEXTS, METAS)


def test_new_collection_records_embedding_model_and_metric(settings, collection):
    assert collection.name == settings.chroma_collection_name
    assert collection.metadata["embedding_model"] == settings.embedding_model
    assert collection.metadata["hnsw:space"] == settings.chroma_distance_metric
    assert collection.count() == 0


def test_get_collection_reopens_existing_without_overwriting_metadata(settings, store, collection):
    _add(store, collection)
    # Simulate the user changing the embedding model.
    settings.embedding_model = "another-model"

    reopened = store.get_collection()

    assert reopened.count() == 3
    # Metadata must still describe the model the index was really built with.
    assert reopened.metadata["embedding_model"] != "another-model"


def test_get_collection_reset_wipes_data(store, collection):
    _add(store, collection)
    assert store.get_collection(reset=True).count() == 0


def test_reset_on_missing_collection_does_not_fail(store):
    assert store.get_collection(reset=True).count() == 0


def test_get_collection_without_create_returns_none_when_missing(store):
    assert store.get_collection(create=False) is None


def test_get_collection_without_create_opens_existing(store, collection):
    _add(store, collection)
    assert store.get_collection(create=False).count() == 3


def test_check_embedding_model_passes_when_matching(store, collection):
    store.check_embedding_model(collection)  # should not raise


def test_check_embedding_model_raises_on_mismatch(settings, store, collection):
    settings.embedding_model = "another-model"
    with pytest.raises(RuntimeError, match="--reset"):
        store.check_embedding_model(collection)


def test_add_stores_ids_text_and_metadata(store, collection):
    _add(store, collection)

    stored = collection.get(ids=["fruit:c0"], include=["documents", "metadatas"])
    assert stored["documents"] == ["apple apple apple"]
    assert stored["metadatas"] == [{"doc": "fruit", "n": 0}]


def test_add_uses_document_prefix(settings, store, collection, monkeypatch):
    seen = {}

    def spy(texts, prefix=""):
        seen["prefix"] = prefix
        return [[1.0, 0.0]] * len(texts)

    monkeypatch.setattr(store.ollama, "embed", spy)
    store.add(collection, IDS[:1], TEXTS[:1], METAS[:1])
    assert seen["prefix"] == settings.embed_document_prefix


def test_add_is_idempotent(store, collection):
    _add(store, collection)
    _add(store, collection)  # same ids -> upsert, no duplicates
    assert collection.count() == 3


def test_add_with_empty_list_does_nothing(store, collection, monkeypatch):
    monkeypatch.setattr(store.ollama, "embed", lambda *a, **k: pytest.fail("embed called"))
    store.add(collection, [], [], [])
    assert collection.count() == 0


def test_search_returns_most_similar_chunk_first_with_metadata(store, collection):
    _add(store, collection)

    hits = store.search(collection, "zebra zigzag", k=2)

    assert len(hits) == 2
    assert hits[0] == {"text": "zebra zoo zigzag", "doc": "animals", "n": 0, "distance": hits[0]["distance"]}
    assert hits[0]["distance"] <= hits[1]["distance"]


def test_search_defaults_to_top_k(settings, store, collection):
    _add(store, collection)
    settings.top_k = 1
    assert len(store.search(collection, "apple")) == 1


def test_search_uses_query_prefix(settings, store, collection, monkeypatch):
    _add(store, collection)
    seen = {}
    real = store.ollama.embed

    def spy(texts, prefix=""):
        seen["prefix"] = prefix
        return real(texts, prefix)

    monkeypatch.setattr(store.ollama, "embed", spy)
    store.search(collection, "apple", k=1)
    assert seen["prefix"] == settings.embed_query_prefix
