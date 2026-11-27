"""Thin wrapper around the Ollama server for embeddings and chat.

Keeping all Ollama calls in one class means the rest of the code doesn't need to
know about the HTTP API, and swapping the backend later only touches this file.
"""

from collections.abc import Iterator

import ollama

from shared_tools.settings import BaseRagSettings


class OllamaClient:
    """Embeddings and streaming chat against one Ollama server.

    Settings are read at call time (not copied in __init__), so runtime overrides of
    models, batch size, temperature, etc. are respected. Only the server URL and
    timeout are fixed when the client is created.
    """

    def __init__(self, settings: BaseRagSettings):
        self.settings = settings
        # One HTTP client reused for every request instead of reconnecting each time.
        self._client = ollama.Client(
            host=settings.ollama_base_url, timeout=settings.ollama_timeout_seconds
        )

    def embed(self, texts: list[str], prefix: str = "") -> list[list[float]]:
        """Convert texts into embedding vectors using the configured embedding model.

        Args:
            texts:  the strings to embed (chunks during indexing, or a single question).
            prefix: task prefix prepended to every text (see embed_*_prefix in settings).

        Returns:
            One vector (list of floats) per input text, in the same order.
        """
        batch_size = self.settings.embed_batch_size
        vectors: list[list[float]] = []

        # Send texts in batches: one request per text would be slow, and one request
        # for hundreds of chunks could be too large / time out.
        for i in range(0, len(texts), batch_size):
            # Take the next slice of texts and add the task prefix to each one.
            batch = [prefix + t for t in texts[i : i + batch_size]]

            # Ask Ollama for the embeddings of the whole batch in a single call.
            resp = self._client.embed(model=self.settings.embedding_model, input=batch)

            # Append this batch's vectors to the overall result.
            vectors.extend(resp["embeddings"])
        return vectors

    def chat_stream(self, messages: list[dict]) -> Iterator[str]:
        """Send a conversation to the chat model and yield the answer piece by piece.

        Args:
            messages: chat history in Ollama format, e.g.
                      [{"role": "system", "content": ...}, {"role": "user", "content": ...}]

        Yields:
            Small pieces of the answer text as soon as the model produces them,
            so the user sees the reply appear live instead of waiting for all of it.
        """
        stream = self._client.chat(
            model=self.settings.chat_model,
            messages=messages,
            stream=True,  # return tokens incrementally rather than one final response
            options={
                "temperature": self.settings.temperature,  # randomness of the answer
                "num_ctx": self.settings.context_window,   # how many tokens the model may read
            },
        )
        # Each streamed part contains a fragment of the assistant's message.
        for part in stream:
            yield part["message"]["content"]
