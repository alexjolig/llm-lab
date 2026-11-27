"""ChromaDB persistence for Confluence page chunks.

Collection handling, embedding and similarity search are shared (`shared_tools.vector_store`);
this module only decides how page chunks are identified, what metadata (page id, title,
space, url, version) is stored with them, and how pages are tracked for incremental sync.
"""

from config import settings
from rag.chunking import Chunk
from rag.ollama_client import ollama
from shared_tools.vector_store import VectorStore

store = VectorStore(settings, ollama)

# Generic operations, re-exported for convenience.
get_collection = store.get_collection
check_embedding_model = store.check_embedding_model
search = store.search  # hits: {"text", "distance", "title", "url", "page_id", ...}


def add_chunks(collection, chunks: list[Chunk]) -> None:
    """Embed the given chunks and store them (text + vector + metadata) in the collection."""
    store.add(
        collection,
        # Deterministic id per chunk, e.g. "123456:c0".
        # Re-indexing the same page therefore overwrites instead of duplicating.
        ids=[f"{c.page_id}:c{c.chunk_index}" for c in chunks],
        texts=[c.text for c in chunks],
        # Metadata used for citations (title, url), for skipping unchanged pages (version)
        # and for deleting a page's chunks (page_id).
        metadatas=[
            {
                "page_id": c.page_id,
                "title": c.title,
                "space": c.space,
                "url": c.url,
                "version": c.version,
                "chunk_index": c.chunk_index,
            }
            for c in chunks
        ],
    )


def indexed_page_versions(collection) -> dict[str, int]:
    """Return {page_id: version} for every page currently in the collection.

    Used by ingest to skip pages that haven't changed and to find pages that were
    deleted (or moved out of scope) in Confluence.
    """
    metadatas = collection.get(include=["metadatas"])["metadatas"] or []
    return {m["page_id"]: m["version"] for m in metadatas}


def delete_page(collection, page_id: str) -> None:
    """Remove every chunk that came from the given Confluence page.

    Called before re-indexing a changed page (it may now have fewer chunks) and for
    pages that no longer exist in Confluence.
    """
    collection.delete(where={"page_id": page_id})

