"""The interactive chat loop shared by all RAG services.

This is the "retrieval + generation" half of RAG. For every question:
    1. Retrieve: embed the question and find the most similar chunks in ChromaDB.
    2. Augment:  put those chunks into the prompt as context.
    3. Generate: let the LLM answer using that context, and show the sources.

Services only supply what differs between document sources: how to label chunks in the
prompt (build_context), how to list sources (format_sources) and how to index (ingest).
"""

from collections.abc import Callable, Iterable

from shared_tools.settings import BaseRagSettings
from shared_tools.vector_store import VectorStore


def run_chat(
    settings: BaseRagSettings,
    store: VectorStore,
    *,
    ingest: Callable[[], None],
    generate: Callable[[list[dict]], Iterable[str]],
    build_context: Callable[[list[dict]], str],
    format_sources: Callable[[list[dict]], str],
    corpus: str,
) -> None:
    """Run the interactive question/answer loop until the user exits.

    Args:
        ingest:         indexes the documents; called first if the store is empty.
        generate:       streams the LLM answer for a list of chat messages.
        build_context:  formats retrieved hits into the context block of the prompt.
        format_sources: formats retrieved hits into the "Sources: ..." text shown after answers.
        corpus:         what is being chatted with, for messages (e.g. "PDFs").

    Type 'exit' or 'quit' to leave, 'clear' to reset the conversation history.
    """
    # --- Setup ---------------------------------------------------------------
    # Open the vector collection and verify the embedding model matches config.
    collection = store.get_collection()
    store.check_embedding_model(collection)

    # First run convenience: if nothing has been indexed yet, index the documents now.
    if collection.count() == 0:
        print(f"Vector store is empty - indexing {corpus} first.")
        ingest()

    # Conversation memory: alternating user/assistant messages from earlier turns,
    # so follow-up questions like "and what about the second half?" make sense.
    history: list[dict] = []
    print(f"Chatting with {settings.chat_model}. Ask about your {corpus} ('exit' to quit, 'clear' to reset).\n")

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
        hits = store.search(collection, question, k=settings.top_k)

        # Step 2 - Augment: build the prompt = system instructions + past turns
        # + the current question together with the retrieved context.
        user_msg = f"Context:\n{build_context(hits)}\n\nQuestion: {question}"
        messages = [{"role": "system", "content": settings.system_prompt}, *history, {"role": "user", "content": user_msg}]

        # Step 3 - Generate: stream the answer to the terminal as it's produced,
        # while also collecting the full text to store in the history.
        print("Assistant: ", end="", flush=True)
        answer = ""
        for token in generate(messages):
            answer += token
            print(token, end="", flush=True)
        print()

        # Show where the context came from, so the user can verify the answer.
        if settings.show_sources and hits:
            print(format_sources(hits))
        print()

        # Update conversation memory. We store the plain question (not the large
        # injected context) to keep the prompt small, then keep only the last
        # chat_history_turns question/answer pairs (2 messages per turn).
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        history = history[-2 * settings.chat_history_turns :] if settings.chat_history_turns else []
