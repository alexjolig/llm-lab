"""Index the configured Confluence pages into ChromaDB.

This is the "indexing" half of RAG:
    Confluence page -> plain text -> chunks -> embeddings -> stored in ChromaDB

The index is kept in sync with Confluence:
  - new pages are added,
  - pages whose version changed are re-indexed,
  - unchanged pages are skipped (no re-embedding),
  - pages that no longer exist (or are no longer selected) are removed.

Usage:
    uv run python ingest.py            # sync the index with Confluence
    uv run python ingest.py --reset    # drop the collection first (required after changing EMBEDDING_MODEL)
"""

import argparse

from config import settings
from rag.chunking import chunk_page
from rag.confluence_client import build_cql, fetch_pages
from rag.vector_store import (
    add_chunks,
    check_embedding_model,
    delete_page,
    get_collection,
    indexed_page_versions,
)


def ingest(reset: bool = False) -> None:
    """Fetch, chunk, embed and store every selected Confluence page.

    Args:
        reset: if True, delete the whole collection before indexing.
    """
    # Step 1: make sure something is selected (spaces, page ids or a CQL query).
    if not build_cql():
        print(
            "No Confluence pages selected. Set RAG_CONFLUENCE_SPACE_KEYS, "
            "RAG_CONFLUENCE_PAGE_IDS or RAG_CONFLUENCE_CQL."
        )
        return

    # Step 2: open the vector collection (optionally wiping it first), make sure it was
    # built with the same embedding model, and note which page versions are already indexed.
    collection = get_collection(reset=reset)
    check_embedding_model(collection)
    already_indexed = indexed_page_versions(collection)

    # Step 3: fetch pages from Confluence and index the new/changed ones.
    # If fetching fails (network, auth...), the error propagates *before* step 4, so a
    # failed fetch never deletes the existing index.
    seen: set[str] = set()
    added = updated = unchanged = 0
    for page in fetch_pages():
        seen.add(page.page_id)

        # 3a. Skip pages whose version hasn't changed since the last run.
        if already_indexed.get(page.page_id) == page.version:
            unchanged += 1
            continue

        # 3b. Split the page into overlapping chunks with page metadata.
        chunks = chunk_page(page, settings.chunk_size, settings.chunk_overlap)

        # 3c. Remove the page's old chunks (the new version may have fewer chunks).
        delete_page(collection, page.page_id)

        # 3d. Embed the chunks and store them in ChromaDB.
        print(f"Indexing '{page.title}' (v{page.version}): {len(chunks)} chunks ...", flush=True)
        add_chunks(collection, chunks)
        if page.page_id in already_indexed:
            updated += 1
        else:
            added += 1

    # Step 4: remove pages that were indexed before but are no longer returned by Confluence.
    removed = 0
    for page_id in set(already_indexed) - seen:
        delete_page(collection, page_id)
        removed += 1

    # Step 5: report what happened.
    print(
        f"Done. {added} added, {updated} updated, {unchanged} unchanged, {removed} removed. "
        f"Collection '{settings.chroma_collection_name}' has {collection.count()} chunks."
    )


# Entry point when run as a script (not when imported, e.g. by chat.py).
if __name__ == "__main__":
    # Parse the optional --reset command-line flag.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reset", action="store_true", help="delete and rebuild the vector collection")
    ingest(reset=parser.parse_args().reset)
