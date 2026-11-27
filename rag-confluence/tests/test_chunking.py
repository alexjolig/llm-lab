"""Tests for rag/chunking.py: overlapping chunking of Confluence pages."""

import pytest

from rag.chunking import Chunk, chunk_page, split_text
from tests.conftest import make_page


# --- split_text --------------------------------------------------------------

def test_short_text_is_a_single_chunk():
    assert split_text("hello world", chunk_size=50, overlap=5) == ["hello world"]


def test_text_exactly_chunk_size_is_a_single_chunk():
    text = "a" * 20
    assert split_text(text, chunk_size=20, overlap=5) == [text]


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError, match="chunk_overlap"):
        split_text("anything", chunk_size=10, overlap=10)


def test_hard_split_without_separators_uses_exact_overlap():
    assert split_text("abcdefghijklmno", chunk_size=10, overlap=3) == ["abcdefghij", "hijklmno"]


def test_chunks_respect_max_size_and_cover_whole_text():
    words = [f"word{i}" for i in range(300)]
    chunks = split_text(" ".join(words), chunk_size=100, overlap=20)

    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)
    joined = " ".join(chunks)
    assert all(w in joined for w in words)


def test_consecutive_chunks_overlap():
    text = " ".join(f"w{i:03d}" for i in range(200))
    chunks = split_text(text, chunk_size=100, overlap=30)
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.split()[0] in prev


def test_prefers_breaking_at_sentence_boundary():
    text = "A" * 60 + ". " + "B" * 60
    assert split_text(text, chunk_size=100, overlap=10)[0] == "A" * 60 + "."


def test_prefers_paragraph_break_over_sentence_break():
    text = "x" * 55 + "\n\n" + "y" * 20 + ". " + "z" * 60
    assert split_text(text, chunk_size=100, overlap=10)[0] == "x" * 55


def test_ignores_separator_in_first_half_of_window():
    text = "ab " + "c" * 200
    assert len(split_text(text, chunk_size=100, overlap=10)[0]) == 100


# --- chunk_page --------------------------------------------------------------

def test_chunk_page_attaches_page_metadata():
    page = make_page(page_id="42", title="Guide", text="abcdefghijklmno", version=7)

    chunks = chunk_page(page, chunk_size=10, overlap=3)

    common = dict(page_id="42", title="Guide", space="ENG", url=page.url, version=7)
    assert chunks == [
        Chunk(text="abcdefghij", chunk_index=0, **common),
        Chunk(text="hijklmno", chunk_index=1, **common),
    ]


def test_chunk_page_with_empty_text_yields_nothing():
    assert chunk_page(make_page(text="  \n "), chunk_size=10, overlap=3) == []
