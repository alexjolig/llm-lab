"""Read-only access to the document indexes built by the RAG services.

Each KnowledgeBase wraps one ChromaDB collection (via shared_tools.VectorStore) and turns
a question into a block of relevant passages, labelled with their sources, for the LLM.
Search goes through shared_tools so queries are embedded exactly like at indexing time
(same model, same "search_query: " prefix).

Nothing here talks to Confluence or reads PDF files: rag-confluence and rag-pdf do that
in their ingest.py and save the results to their chroma_db folders, which are read here.
"""

from collections.abc import Callable
from dataclasses import dataclass

from shared_tools.vector_store import VectorStore


@dataclass
class KnowledgeBase:
    """One searchable document source (the PDF index or the Confluence index)."""

    name: str                          # human-readable name used in messages, e.g. "PDF"
    store: VectorStore                 # points at the service's chroma_db + collection
    format_hit: Callable[[dict], str]  # source label for one hit, e.g. "[rules.pdf, page 3]"
    ingest_hint: str                   # how to build the index, shown when it's missing

    def retrieve(self, question: str, k: int | None = None) -> str:
        """Return the k passages most relevant to the question, ready for the LLM.

        Called by the search tools (tools.make_search_tool). k defaults to settings.top_k.

        Steps:
          1. Open the existing collection (never create one).
             Missing or empty -> return a hint on how to build the index.
          2. Check it was built with the configured embedding model.
             Different model -> return the error text (vectors wouldn't be comparable).
          3. Embed the question and find the nearest chunks (shared VectorStore.search).
          4. Format them as "<source label>\\n<text>", separated by "---".

        Problems are returned as text instead of raised, so the agent can tell the user
        what to do rather than crash.
        """
        # Step 1. create=False: don't create an empty collection inside another service's folder.
        collection = self.store.get_collection(create=False)
        if collection is None or collection.count() == 0:
            return f"The {self.name} index is empty or missing. {self.ingest_hint}"

        # Step 2.
        try:
            self.store.check_embedding_model(collection)
        except RuntimeError as exc:
            return f"The {self.name} index can't be searched: {exc}"

        # Step 3. Each hit is a dict: {"text", "distance", <metadata stored by the service>}.
        hits = self.store.search(collection, question, k)

        # Step 4. The labels let the model cite its sources in the answer.
        return "\n\n---\n\n".join(f"{self.format_hit(h)}\n{h['text']}" for h in hits)


def format_pdf_hit(hit: dict) -> str:
    """Label for a PDF chunk, using the metadata rag-pdf stores: file name and page."""
    return f"[{hit['source']}, page {hit['page']}]"


def format_confluence_hit(hit: dict) -> str:
    """Label for a Confluence chunk, using the metadata rag-confluence stores: title and link."""
    return f'[Page: "{hit["title"]}" - {hit["url"]}]'
