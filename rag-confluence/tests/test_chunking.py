"""Tests for rag/chunking.py: chunk metadata for Confluence pages.

split_text itself is tested in shared-tools."""

from rag.chunking import Chunk, chunk_page
from tests.conftest import make_page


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
