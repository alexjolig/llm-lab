"""Tests for rag/vector_store.py: how page chunks are identified, stored, tracked and searched.

Generic behaviour (collection handling, prefixes, model checks) is tested in shared-tools.
"""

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


def test_add_chunks_stores_ids_text_and_metadata(collection):
    vector_store.add_chunks(collection, _chunks())

    stored = collection.get(ids=["1:c0"], include=["documents", "metadatas"])
    assert stored["documents"] == ["apple apple apple"]
    assert stored["metadatas"] == [{
        "page_id": "1", "title": "Fruit", "space": "ENG",
        "url": "https://wiki.example.com/1", "version": 2, "chunk_index": 0,
    }]


def test_add_chunks_is_idempotent(collection):
    vector_store.add_chunks(collection, _chunks())
    vector_store.add_chunks(collection, _chunks())
    assert collection.count() == 3


def test_add_chunks_with_empty_list_does_nothing(collection):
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


def test_search_returns_most_similar_chunk_with_title_and_url(collection):
    vector_store.add_chunks(collection, _chunks())

    hits = vector_store.search(collection, "zebra zigzag", k=2)

    assert len(hits) == 2
    assert hits[0]["text"] == "zebra zoo zigzag"
    assert hits[0]["title"] == "Animals"
    assert hits[0]["url"] == "https://wiki.example.com/2"
    assert hits[0]["distance"] <= hits[1]["distance"]
