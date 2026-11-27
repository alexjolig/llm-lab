"""ChromaDB persistence: indexing chunks and similarity search.

ChromaDB is the vector database. For every chunk it stores:
  - an id, the chunk text, its embedding vector, and metadata (page id, title, space, url, version).
At question time it finds the chunks whose vectors are closest to the question's vector.
"""

import chromadb

from config import settings
from rag.chunking import Chunk
from rag.ollama_client import embed


def _client() -> chromadb.PersistentClient:
    """Open (or create) the ChromaDB database stored on disk at chroma_persist_dir.

    A PersistentClient keeps data between runs, so pages only need indexing once
    (later runs only re-embed pages that changed).
    """
    return chromadb.PersistentClient(path=str(settings.chroma_persist_dir))


def get_collection(reset: bool = False):
    """Return the collection that holds our chunks, creating it if needed.

    Args:
        reset: if True, delete the existing collection first (full re-index).
    """
    client = _client()

    # Optional wipe: used by `ingest.py --reset`, e.g. after changing the embedding model.
    if reset:
        try:
            client.delete_collection(settings.chroma_collection_name)
        except Exception:
            pass  # collection didn't exist yet; nothing to delete

    # If the collection already exists, open it as-is. We deliberately don't use
    # get_or_create_collection here, because that could overwrite the stored
    # "embedding_model" metadata and hide a model mismatch.
    existing = {c.name if hasattr(c, "name") else c for c in client.list_collections()}
    if settings.chroma_collection_name in existing:
        return client.get_collection(settings.chroma_collection_name)

    # Otherwise create a new, empty collection.
    return client.create_collection(
        name=settings.chroma_collection_name,
        metadata={
            # Similarity metric used by the HNSW search index.
            "hnsw:space": settings.chroma_distance_metric,
            # Record which embedding model built this index so we can detect mismatches later.
            "embedding_model": settings.embedding_model,
        },
    )


def check_embedding_model(collection) -> None:
    """Fail loudly if the index was built with a different embedding model than config uses.

    Vectors from different embedding models live in different "spaces", so mixing them
    would silently return wrong search results. Raising an error is safer.
    """
    indexed_with = (collection.metadata or {}).get("embedding_model")
    if indexed_with and indexed_with != settings.embedding_model:
        raise RuntimeError(
            f"Index was built with '{indexed_with}' but config uses '{settings.embedding_model}'. "
            "Re-index everything with: uv run python ingest.py --reset"
        )


def add_chunks(collection, chunks: list[Chunk]) -> None:
    """Embed the given chunks and store them (text + vector + metadata) in the collection."""
    if not chunks:
        return

    # Deterministic id per chunk, e.g. "123456:c0".
    # Re-indexing the same page therefore overwrites instead of duplicating.
    ids = [f"{c.page_id}:c{c.chunk_index}" for c in chunks]

    # Raw text that will be returned to the LLM as context.
    texts = [c.text for c in chunks]

    # Metadata used for citations (title, url), for skipping unchanged pages (version)
    # and for deleting a page's chunks (page_id).
    metadatas = [
        {
            "page_id": c.page_id,
            "title": c.title,
            "space": c.space,
            "url": c.url,
            "version": c.version,
            "chunk_index": c.chunk_index,
        }
        for c in chunks
    ]

    # Compute embeddings with the "document" prefix (we are storing, not querying).
    embeddings = embed(texts, prefix=settings.embed_document_prefix)

    # upsert = insert new ids, update existing ones.
    collection.upsert(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)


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


def search(collection, query: str, k: int | None = None) -> list[dict]:
    """Find the k chunks most similar to the question.

    Args:
        k: number of chunks to return; defaults to settings.top_k (read at call time,
           so runtime/env overrides are respected).

    Returns:
        A list of dicts with the chunk text, page title, url and distance
        (lower distance = more similar), best match first.
    """
    # Embed the question with the "query" prefix, using the same model as indexing.
    query_vec = embed([query], prefix=settings.embed_query_prefix)[0]

    # Ask ChromaDB for the nearest k vectors.
    res = collection.query(query_embeddings=[query_vec], n_results=k or settings.top_k)

    # Chroma returns parallel lists per query; we sent one query, hence the [0].
    # Combine them into one easy-to-use dict per hit.
    return [
        {"text": doc, "title": meta["title"], "url": meta["url"], "distance": dist}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]
