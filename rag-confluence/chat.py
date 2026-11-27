"""Interactive chat with your Confluence pages.

This is the "retrieval + generation" half of RAG. For every question:
    1. Retrieve: embed the question and find the most similar chunks in ChromaDB.
    2. Augment:  put those chunks into the prompt as context.
    3. Generate: let the LLM answer using that context, and show the source pages.

Usage:
    uv run python chat.py
Type 'exit' or 'quit' to leave, 'clear' to reset the conversation history.
"""

from config import settings
from ingest import ingest
from rag.ollama_client import chat_stream
from rag.vector_store import check_embedding_model, get_collection, search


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
    # --- Setup ---------------------------------------------------------------
    # Open the vector collection and verify the embedding model matches config.
    collection = get_collection()
    check_embedding_model(collection)

    # First run convenience: if nothing has been indexed yet, fetch and index pages now.
    if collection.count() == 0:
        print("Vector store is empty - indexing Confluence pages first.")
        ingest()

    # Conversation memory: alternating user/assistant messages from earlier turns,
    # so follow-up questions like "and who approves it?" make sense.
    history: list[dict] = []
    print(f"Chatting with {settings.chat_model}. Ask about your Confluence pages ('exit' to quit, 'clear' to reset).\n")

    # --- Chat loop -----------------------------------------------------------
    while True:
        # Read the user's question; Ctrl+D / Ctrl+C exits cleanly.
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        # Handle empty input and the special commands.
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        if question.lower() == "clear":
            history.clear()
            print("History cleared.\n")
            continue

        # Step 1 - Retrieve: get the top_k chunks most relevant to the question.
        hits = search(collection, question, k=settings.top_k)

        # Step 2 - Augment: build the prompt = system instructions + past turns
        # + the current question together with the retrieved context.
        user_msg = f"Context:\n{build_context(hits)}\n\nQuestion: {question}"
        messages = [{"role": "system", "content": settings.system_prompt}, *history, {"role": "user", "content": user_msg}]

        # Step 3 - Generate: stream the answer to the terminal as it's produced,
        # while also collecting the full text to store in the history.
        print("Assistant: ", end="", flush=True)
        answer = ""
        for token in chat_stream(messages):
            answer += token
            print(token, end="", flush=True)
        print()

        # Show which Confluence pages the context came from, with links,
        # so the user can verify the answer in Confluence.
        if settings.show_sources and hits:
            print(format_sources(hits))
        print()

        # Update conversation memory. We store the plain question (not the large
        # injected context) to keep the prompt small, then keep only the last
        # chat_history_turns question/answer pairs (2 messages per turn).
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        history = history[-2 * settings.chat_history_turns :] if settings.chat_history_turns else []


# Run the chat only when this file is executed directly.
if __name__ == "__main__":
    main()
