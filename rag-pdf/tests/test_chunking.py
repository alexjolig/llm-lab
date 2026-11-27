"""Tests for rag/chunking.py: PDF text extraction and overlapping chunking."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from rag import chunking
from rag.chunking import Chunk, chunk_pdf, load_pdf_pages, split_text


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
    # No spaces/newlines, so the splitter can't find a natural break and cuts at chunk_size.
    assert split_text("abcdefghijklmno", chunk_size=10, overlap=3) == ["abcdefghij", "hijklmno"]


def test_chunks_respect_max_size_and_cover_whole_text():
    words = [f"word{i}" for i in range(300)]
    text = " ".join(words)
    chunks = split_text(text, chunk_size=100, overlap=20)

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
    chunks = split_text(text, chunk_size=100, overlap=10)
    assert chunks[0] == "A" * 60 + "."


def test_prefers_paragraph_break_over_sentence_break():
    text = "x" * 55 + "\n\n" + "y" * 20 + ". " + "z" * 60
    chunks = split_text(text, chunk_size=100, overlap=10)
    assert chunks[0] == "x" * 55


def test_ignores_separator_in_first_half_of_window():
    # The only space is very early, so using it would create a tiny chunk; expect a hard cut.
    text = "ab " + "c" * 200
    chunks = split_text(text, chunk_size=100, overlap=10)
    assert len(chunks[0]) == 100


# --- load_pdf_pages ----------------------------------------------------------

def _fake_reader(page_texts):
    """Build a fake PdfReader whose pages return the given texts."""
    pages = []
    for t in page_texts:
        page = MagicMock()
        page.extract_text.return_value = t
        pages.append(page)
    reader = MagicMock()
    reader.pages = pages
    return reader


def test_load_pdf_pages_numbers_from_one_and_skips_empty_pages(monkeypatch):
    reader = _fake_reader(["First  page\t text", None, "   ", "Fourth page"])
    monkeypatch.setattr(chunking, "PdfReader", lambda path: reader)

    pages = load_pdf_pages(Path("doc.pdf"))

    # Page 2 (None) and page 3 (whitespace) are skipped; whitespace runs are collapsed.
    assert pages == [(1, "First page text"), (4, "Fourth page")]


# --- chunk_pdf ---------------------------------------------------------------

def test_chunk_pdf_attaches_source_page_and_index(monkeypatch):
    monkeypatch.setattr(
        chunking, "load_pdf_pages", lambda path: [(1, "short page"), (3, "abcdefghijklmno")]
    )

    chunks = chunk_pdf(Path("/some/dir/rules.pdf"), chunk_size=10, overlap=3)

    assert chunks == [
        Chunk(text="short page", source="rules.pdf", page=1, chunk_index=0),
        Chunk(text="abcdefghij", source="rules.pdf", page=3, chunk_index=0),
        Chunk(text="hijklmno", source="rules.pdf", page=3, chunk_index=1),
    ]


def test_chunk_pdf_reads_real_pdf_file(tmp_path):
    """End-to-end with a real (tiny) PDF built by pypdf: blank page yields no chunks."""
    from pypdf import PdfWriter

    pdf_path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with open(pdf_path, "wb") as f:
        writer.write(f)

    assert chunk_pdf(pdf_path, chunk_size=100, overlap=10) == []
