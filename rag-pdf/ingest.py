"""Index every PDF in the data folder into ChromaDB.

This is the "indexing" half of RAG:
    PDF -> page text -> chunks -> embeddings -> stored in ChromaDB

Usage:
    python ingest.py            # (re)index all PDFs in data/
    python ingest.py --reset    # drop the collection first (required after changing EMBEDDING_MODEL)
"""

import argparse

from config import settings
from rag.chunking import chunk_pdf
from rag.vector_store import add_chunks, check_embedding_model, delete_source, get_collection


def ingest(reset: bool = False) -> None:
    """Chunk, embed and store every PDF found in DATA_DIR.

    Args:
        reset: if True, delete the whole collection before indexing.
    """
    # Step 1: find all PDF files in the data folder (sorted for a stable order).
    pdfs = sorted(settings.data_dir.glob(settings.pdf_glob))
    if not pdfs:
        print(f"No PDFs found in {settings.data_dir}")
        return

    # Step 2: open the vector collection (optionally wiping it first) and make sure
    # it was built with the same embedding model we're about to use.
    collection = get_collection(reset=reset)
    check_embedding_model(collection)

    # Step 3: process each PDF.
    for pdf in pdfs:
        # 3a. Read the PDF and split it into overlapping chunks with page metadata.
        chunks = chunk_pdf(pdf, settings.chunk_size, settings.chunk_overlap)

        # 3b. Remove any chunks from a previous indexing of this file, so a changed
        #     PDF doesn't leave stale chunks behind.
        delete_source(collection, pdf.name)

        # 3c. Embed the chunks and store them in ChromaDB.
        print(f"Indexing {pdf.name}: {len(chunks)} chunks ...", flush=True)
        add_chunks(collection, chunks)

    # Step 4: report the total number of chunks now stored.
    print(f"Done. Collection '{settings.chroma_collection_name}' has {collection.count()} chunks.")


# Entry point when run as a script (not when imported, e.g. by chat.py).
if __name__ == "__main__":
    # Parse the optional --reset command-line flag.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reset", action="store_true", help="delete and rebuild the vector collection")
    ingest(reset=parser.parse_args().reset)
