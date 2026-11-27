"""Tests for rag/vector_store.py: how PDF chunks are identified, stored and searched.

Generic behaviour (collection handling, prefixes, idempotency) is tested in shared-tools.
"""

from rag import vector_store
from rag.chunking import Chunk


def _chunks():
    return [
        Chunk(text="apple apple apple", source="fruit.pdf", page=1, chunk_index=0),
        Chunk(text="zebra zoo zigzag", source="animals.pdf", page=2, chunk_index=0),
        Chunk(text="banana bandana", source="fruit.pdf", page=3, chunk_index=1),
    ]


def test_add_chunks_stores_ids_text_and_metadata(collection):
    vector_store.add_chunks(collection, _chunks())

    stored = collection.get(ids=["fruit.pdf:p1:c0"], include=["documents", "metadatas"])
    assert stored["documents"] == ["apple apple apple"]
    assert stored["metadatas"] == [{"source": "fruit.pdf", "page": 1, "chunk_index": 0}]


def test_add_chunks_is_idempotent(collection):
    vector_store.add_chunks(collection, _chunks())
    vector_store.add_chunks(collection, _chunks())  # same ids -> upsert, no duplicates
    assert collection.count() == 3


def test_add_chunks_with_empty_list_does_nothing(collection):
    vector_store.add_chunks(collection, [])
    assert collection.count() == 0


def test_delete_source_removes_only_that_file(collection):
    vector_store.add_chunks(collection, _chunks())
    vector_store.delete_source(collection, "fruit.pdf")

    remaining = collection.get(include=["metadatas"])["metadatas"]
    assert [m["source"] for m in remaining] == ["animals.pdf"]


def test_search_returns_most_similar_chunk_with_source_and_page(collection):
    vector_store.add_chunks(collection, _chunks())

    hits = vector_store.search(collection, "zebra zigzag", k=2)

    assert len(hits) == 2
    assert hits[0]["text"] == "zebra zoo zigzag"
    assert hits[0]["source"] == "animals.pdf"
    assert hits[0]["page"] == 2
    assert hits[0]["distance"] <= hits[1]["distance"]
