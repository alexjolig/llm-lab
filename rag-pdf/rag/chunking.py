"""PDF loading and character-based chunking with overlap.

Pipeline: PDF file -> text of each page -> overlapping chunks of ~chunk_size characters,
each tagged with the source file and page number it came from.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Chunk:
    """One piece of a PDF that will be embedded and stored in the vector database."""

    text: str          # the chunk's text content
    source: str        # PDF file name it came from (used for citations)
    page: int          # 1-based page number it came from (used for citations)
    chunk_index: int   # position of this chunk within its page (0, 1, 2, ...)


def load_pdf_pages(path: Path) -> list[tuple[int, str]]:
    """Extract the text of every page in a PDF.

    Returns:
        A list of (page_number, text) tuples. Page numbers start at 1 to match
        what a reader sees. Pages with no extractable text (e.g. images) are skipped.
    """
    reader = PdfReader(str(path))
    pages = []

    # Walk through the pages, numbering them from 1.
    for i, page in enumerate(reader.pages, start=1):
        # extract_text() can return None for empty/image-only pages, hence `or ""`.
        # Collapse runs of spaces/tabs (common in PDF extraction) into a single space.
        text = re.sub(r"[ \t]+", " ", page.extract_text() or "").strip()

        # Keep only pages that actually contain text.
        if text:
            pages.append((i, text))
    return pages


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into ~chunk_size character pieces that overlap by `overlap` characters.

    Instead of cutting blindly every N characters, it tries to end each chunk at a
    natural boundary (paragraph, line, sentence, then word) so chunks stay readable.

    Example with chunk_size=10, overlap=3:
        "abcdefghijklmno" -> ["abcdefghij", "hijklmno"]   (the "hij" part is shared)
    """
    # Overlap must be smaller than the chunk, otherwise we'd never move forward.
    if overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    # Short text fits in a single chunk; no splitting needed.
    if len(text) <= chunk_size:
        return [text]

    chunks, start = [], 0
    while start < len(text):
        # Tentative end of this chunk: chunk_size characters ahead (or end of text).
        end = min(start + chunk_size, len(text))

        # If we're not at the end of the text, try to move `end` back to a nicer break point.
        if end < len(text):
            window = text[start:end]
            # Try separators from "best" to "worst" boundary.
            for sep in ("\n\n", "\n", ". ", " "):
                pos = window.rfind(sep)
                # Only accept a break in the second half of the window, so chunks
                # don't become much smaller than chunk_size.
                if pos > chunk_size // 2:
                    end = start + pos + len(sep)
                    break

        # Save the chunk (trimmed of surrounding whitespace) if it isn't empty.
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        # Reached the end of the text: we're done.
        if end >= len(text):
            break

        # Start the next chunk `overlap` characters before this one ended, so
        # context crossing the boundary appears in both chunks.
        # max(..., start + 1) guarantees progress and prevents an infinite loop.
        start = max(end - overlap, start + 1)
    return chunks


def chunk_pdf(path: Path, chunk_size: int, overlap: int) -> list[Chunk]:
    """Turn one PDF into a list of Chunk objects with source/page metadata.

    Chunking is done page by page, so a chunk never spans two pages and its
    page number is always exact.
    """
    chunks = []
    for page_no, text in load_pdf_pages(path):
        # Split this page's text and wrap each piece with its metadata.
        for idx, piece in enumerate(split_text(text, chunk_size, overlap)):
            chunks.append(Chunk(text=piece, source=path.name, page=page_no, chunk_index=idx))
    return chunks
