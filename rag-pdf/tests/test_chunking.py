"""Tests for rag/chunking.py: PDF text extraction and chunk metadata.

split_text itself is tested in shared-tools."""

from pathlib import Path
from unittest.mock import MagicMock

from rag import chunking
from rag.chunking import Chunk, chunk_pdf, load_pdf_pages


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
