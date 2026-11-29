"""ChromaDB persistence: indexing chunks and similarity search.

ChromaDB is the vector database. For every chunk it stores:
  - an id, the chunk text, its embedding vector, and metadata (chosen by each service,
    e.g. source file + page for PDFs, page id + title + url for Confluence).
At question time it finds the chunks whose vectors are closest to the question's vector.
"""

import chromadb

from shared_tools.ollama_client import OllamaClient
from shared_tools.settings import BaseRagSettings


class VectorStore:
    """Collection management, upserts and search on a persistent ChromaDB.

    Settings are read at call time, so runtime overrides (e.g. of the collection name
    or top_k) are respected.
    """

    def __init__(self, settings: BaseRagSettings, ollama: OllamaClient):
        self.settings = settings
        self.ollama = ollama  # used to embed chunks and questions

    def _client(self) -> chromadb.PersistentClient:
        """Open (or create) the ChromaDB database stored on disk at chroma_persist_dir.

        A PersistentClient keeps data between runs, so documents only need indexing once.
        """
        return chromadb.PersistentClient(path=str(self.settings.chroma_persist_dir))

    def get_collection(self, reset: bool = False, create: bool = True):
        """Return the collection that holds our chunks, creating it if needed.

        Args:
            reset:  if True, delete the existing collection first (full re-index).
            create: if False, return None instead of creating a missing collection
                    (for read-only consumers of an index built by another service).
        """
        client = self._client()
        name = self.settings.chroma_collection_name

        # Optional wipe: used by `ingest.py --reset`, e.g. after changing the embedding model.
        if reset:
            try:
                client.delete_collection(name)
            except Exception:
                pass  # collection didn't exist yet; nothing to delete

        # If the collection already exists, open it as-is. We deliberately don't use
        # get_or_create_collection here, because that could overwrite the stored
        # "embedding_model" metadata and hide a model mismatch.
        existing = {c.name if hasattr(c, "name") else c for c in client.list_collections()}
        if name in existing:
            return client.get_collection(name)
        if not create:
            return None

        # Otherwise create a new, empty collection.
        return client.create_collection(
            name=name,
            metadata={
                # Similarity metric used by the HNSW search index.
                "hnsw:space": self.settings.chroma_distance_metric,
                # Record which embedding model built this index so we can detect mismatches later.
                "embedding_model": self.settings.embedding_model,
            },
        )

    def check_embedding_model(self, collection) -> None:
        """Fail loudly if the index was built with a different embedding model than config uses.

        Vectors from different embedding models live in different "spaces", so mixing them
        would silently return wrong search results. Raising an error is safer.
        """
        indexed_with = (collection.metadata or {}).get("embedding_model")
        if indexed_with and indexed_with != self.settings.embedding_model:
            raise RuntimeError(
                f"Index was built with '{indexed_with}' but config uses "
                f"'{self.settings.embedding_model}'. "
                "Re-index everything with: uv run python ingest.py --reset"
            )

    def add(self, collection, ids: list[str], texts: list[str], metadatas: list[dict]) -> None:
        """Embed the texts and store them (id + text + vector + metadata) in the collection.

        Use deterministic ids (e.g. "<document>:c<chunk_index>") so re-indexing the same
        document overwrites its chunks instead of duplicating them.
        """
        if not ids:
            return

        # Compute embeddings with the "document" prefix (we are storing, not querying).
        embeddings = self.ollama.embed(texts, prefix=self.settings.embed_document_prefix)

        # upsert = insert new ids, update existing ones.
        collection.upsert(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)

    def search(self, collection, query: str, k: int | None = None) -> list[dict]:
        """Find the k chunks most similar to the question.

        Args:
            k: number of chunks to return; defaults to settings.top_k (read at call time,
               so runtime/env overrides are respected).

        Returns:
            One dict per hit, best match first, with the chunk's stored metadata plus
            "text" and "distance" (lower distance = more similar).
        """
        # Embed the question with the "query" prefix, using the same model as indexing.
        query_vec = self.ollama.embed([query], prefix=self.settings.embed_query_prefix)[0]

        # Ask ChromaDB for the nearest k vectors.
        res = collection.query(query_embeddings=[query_vec], n_results=k or self.settings.top_k)

        # Chroma returns parallel lists per query; we sent one query, hence the [0].
        # Combine them into one easy-to-use dict per hit.
        return [
            {**meta, "text": doc, "distance": dist}
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]
