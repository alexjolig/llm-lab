"""Character-based chunking with overlap for Confluence pages.

Pipeline: ConfluencePage -> overlapping chunks of ~chunk_size characters, each tagged
with the page it came from (id, title, space, url, version).
"""

from dataclasses import dataclass

from rag.confluence_client import ConfluencePage


@dataclass
class Chunk:
    """One piece of a Confluence page that will be embedded and stored in the vector database."""

    text: str          # the chunk's text content
    page_id: str       # Confluence page id (used for ids, updates and deletes)
    title: str         # page title (used for citations)
    space: str         # space key, e.g. "ENG"
    url: str           # link to the page (shown as a source)
    version: int       # page version at indexing time (used to skip unchanged pages)
    chunk_index: int   # position of this chunk within its page (0, 1, 2, ...)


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


def chunk_page(page: ConfluencePage, chunk_size: int, overlap: int) -> list[Chunk]:
    """Turn one Confluence page into a list of Chunk objects with page metadata.

    Pages with no text (e.g. only images or macros) produce no chunks.
    """
    if not page.text.strip():
        return []
    return [
        Chunk(
            text=piece,
            page_id=page.page_id,
            title=page.title,
            space=page.space,
            url=page.url,
            version=page.version,
            chunk_index=idx,
        )
        for idx, piece in enumerate(split_text(page.text, chunk_size, overlap))
    ]
