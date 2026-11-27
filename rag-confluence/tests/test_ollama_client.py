"""Tests for rag/ollama_client.py. The Ollama client is mocked, so no server is needed."""

from unittest.mock import MagicMock

import pytest

from config import settings
from rag import ollama_client


@pytest.fixture
def mock_client(monkeypatch):
    """Replace the module-level Ollama client with a MagicMock."""
    client = MagicMock()
    monkeypatch.setattr(ollama_client, "_client", client)
    return client


def test_client_uses_configured_url():
    # The real client is created at import time from settings.ollama_base_url.
    assert str(ollama_client._client._client.base_url).rstrip("/") == settings.ollama_base_url


def test_embed_batches_requests_and_adds_prefix(monkeypatch, mock_client):
    monkeypatch.setattr(settings, "embed_batch_size", 2)
    # Return one fake vector per input text, encoding the text length.
    mock_client.embed.side_effect = lambda model, input: {"embeddings": [[len(t)] for t in input]}

    vectors = ollama_client.embed(["a", "bb", "ccc"], prefix="p: ")

    # 3 texts with batch size 2 -> 2 requests.
    assert mock_client.embed.call_count == 2
    first, second = mock_client.embed.call_args_list
    assert first.kwargs == {"model": settings.embedding_model, "input": ["p: a", "p: bb"]}
    assert second.kwargs == {"model": settings.embedding_model, "input": ["p: ccc"]}
    # Vectors come back in the original order.
    assert vectors == [[4], [5], [6]]


def test_embed_empty_list_makes_no_requests(mock_client):
    assert ollama_client.embed([]) == []
    mock_client.embed.assert_not_called()


def test_chat_stream_yields_tokens_and_passes_options(mock_client):
    mock_client.chat.return_value = iter(
        [{"message": {"content": "Hel"}}, {"message": {"content": "lo"}}]
    )
    messages = [{"role": "user", "content": "hi"}]

    tokens = list(ollama_client.chat_stream(messages))

    assert tokens == ["Hel", "lo"]
    mock_client.chat.assert_called_once_with(
        model=settings.chat_model,
        messages=messages,
        stream=True,
        options={"temperature": settings.temperature, "num_ctx": settings.context_window},
    )
