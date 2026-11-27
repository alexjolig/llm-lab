"""Character-based chunking with overlap for Confluence pages.

Pipeline: ConfluencePage -> overlapping chunks of ~chunk_size characters, each tagged
with the page it came from (id, title, space, url, version).
"""

from dataclasses import dataclass

from rag.confluence_client import ConfluencePage
from shared_tools.chunking import split_text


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
