"""Interactive chat with your Confluence pages.

This is the "retrieval + generation" half of RAG. For every question:
    1. Retrieve: embed the question and find the most similar chunks in ChromaDB.
    2. Augment:  put those chunks into the prompt as context.
    3. Generate: let the LLM answer using that context, and show the source pages.

The loop itself lives in `shared_tools.chat`; this file only defines how page chunks
are labelled in the prompt and how sources are listed.

Usage:
    uv run python chat.py
Type 'exit' or 'quit' to leave, 'clear' to reset the conversation history.
"""

from config import settings
from ingest import ingest
from rag.ollama_client import ollama
from rag.vector_store import store
from shared_tools.chat import run_chat


def build_context(hits: list[dict]) -> str:
    """Format retrieved chunks into one text block for the prompt.

    Each chunk is labelled with its page title so the LLM can cite it,
    and chunks are separated by '---' so the model can tell them apart.
    """
    return "\n\n---\n\n".join(f'[Page: "{h["title"]}"]\n{h["text"]}' for h in hits)


def format_sources(hits: list[dict]) -> str:
    """List each distinct source page once (in retrieval order) with its link."""
    unique = dict.fromkeys((h["title"], h["url"]) for h in hits)  # dedupe, keep order
    return "Sources:\n" + "\n".join(f"  - {title}: {url}" for title, url in unique)


def main() -> None:
    run_chat(
        settings,
        store,
        ingest=ingest,
        generate=ollama.chat_stream,
        build_context=build_context,
        format_sources=format_sources,
        corpus="Confluence pages",
    )


# Run the chat only when this file is executed directly.
if __name__ == "__main__":
    main()
