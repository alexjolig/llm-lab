"""ChromaDB persistence for PDF chunks.

Collection handling, embedding and similarity search are shared (`shared_tools.vector_store`);
this module only decides how PDF chunks are identified and what metadata (source file,
page) is stored with them.
"""

from config import settings
from rag.chunking import Chunk
from rag.ollama_client import ollama
from shared_tools.vector_store import VectorStore

store = VectorStore(settings, ollama)

# Generic operations, re-exported for convenience.
get_collection = store.get_collection
check_embedding_model = store.check_embedding_model
search = store.search  # hits: {"text", "source", "page", "chunk_index", "distance"}


def add_chunks(collection, chunks: list[Chunk]) -> None:
    """Embed the given chunks and store them (text + vector + metadata) in the collection."""
    store.add(
        collection,
        # Deterministic id per chunk, e.g. "footballrules.pdf:p12:c0".
        # Re-indexing the same file therefore overwrites instead of duplicating.
        ids=[f"{c.source}:p{c.page}:c{c.chunk_index}" for c in chunks],
        texts=[c.text for c in chunks],
        # Metadata used for citations ("source file, page") and for filtering/deleting.
        metadatas=[{"source": c.source, "page": c.page, "chunk_index": c.chunk_index} for c in chunks],
    )


def delete_source(collection, source: str) -> None:
    """Remove every chunk that came from the given PDF file name.

    Called before re-indexing a file so chunks from an older version of it
    (e.g. pages that no longer exist) don't linger in the database.
    """
    collection.delete(where={"source": source})
