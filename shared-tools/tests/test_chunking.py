"""Tests for shared_tools/chunking.py: overlapping chunking."""

import pytest

from shared_tools.chunking import split_text


def test_short_text_is_a_single_chunk():
    assert split_text("hello world", chunk_size=50, overlap=5) == ["hello world"]


def test_text_exactly_chunk_size_is_a_single_chunk():
    text = "a" * 20
    assert split_text(text, chunk_size=20, overlap=5) == [text]


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError, match="chunk_overlap"):
        split_text("anything", chunk_size=10, overlap=10)


def test_hard_split_without_separators_uses_exact_overlap():
    # No spaces/newlines, so the splitter can't find a natural break and cuts at chunk_size.
    assert split_text("abcdefghijklmno", chunk_size=10, overlap=3) == ["abcdefghij", "hijklmno"]


def test_chunks_respect_max_size_and_cover_whole_text():
    words = [f"word{i}" for i in range(300)]
    chunks = split_text(" ".join(words), chunk_size=100, overlap=20)

    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)
    # Every word from the original text must appear in at least one chunk.
    joined = " ".join(chunks)
    assert all(w in joined for w in words)


def test_consecutive_chunks_overlap():
    text = " ".join(f"w{i:03d}" for i in range(200))
    chunks = split_text(text, chunk_size=100, overlap=30)
    for prev, nxt in zip(chunks, chunks[1:]):
        # The first word of the next chunk should already be present in the previous one.
        assert nxt.split()[0] in prev


def test_prefers_breaking_at_sentence_boundary():
    text = "A" * 60 + ". " + "B" * 60
    assert split_text(text, chunk_size=100, overlap=10)[0] == "A" * 60 + "."


def test_prefers_paragraph_break_over_sentence_break():
    text = "x" * 55 + "\n\n" + "y" * 20 + ". " + "z" * 60
    assert split_text(text, chunk_size=100, overlap=10)[0] == "x" * 55


def test_ignores_separator_in_first_half_of_window():
    # The only space is very early, so using it would create a tiny chunk; expect a hard cut.
    text = "ab " + "c" * 200
    assert len(split_text(text, chunk_size=100, overlap=10)[0]) == 100
