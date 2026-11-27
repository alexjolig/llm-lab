"""Tests for shared_tools/ollama_client.py. The Ollama client is mocked, so no server is needed."""

from unittest.mock import MagicMock

import pytest

from shared_tools.ollama_client import OllamaClient
from tests.conftest import DemoSettings


@pytest.fixture
def settings():
    return DemoSettings()


@pytest.fixture
def client(settings):
    c = OllamaClient(settings)
    c._client = MagicMock()
    return c


def test_client_uses_configured_url():
    c = OllamaClient(DemoSettings(ollama_base_url="http://gpu-box:11434"))
    assert str(c._client._client.base_url).rstrip("/") == "http://gpu-box:11434"


def test_embed_batches_requests_and_adds_prefix(settings, client):
    settings.embed_batch_size = 2
    # Return one fake vector per input text, encoding the text length.
    client._client.embed.side_effect = lambda model, input: {"embeddings": [[len(t)] for t in input]}

    vectors = client.embed(["a", "bb", "ccc"], prefix="p: ")

    # 3 texts with batch size 2 -> 2 requests.
    assert client._client.embed.call_count == 2
    first, second = client._client.embed.call_args_list
    assert first.kwargs == {"model": settings.embedding_model, "input": ["p: a", "p: bb"]}
    assert second.kwargs == {"model": settings.embedding_model, "input": ["p: ccc"]}
    # Vectors come back in the original order.
    assert vectors == [[4], [5], [6]]


def test_embed_empty_list_makes_no_requests(client):
    assert client.embed([]) == []
    client._client.embed.assert_not_called()


def test_chat_stream_yields_tokens_and_passes_options(settings, client):
    client._client.chat.return_value = iter(
        [{"message": {"content": "Hel"}}, {"message": {"content": "lo"}}]
    )
    messages = [{"role": "user", "content": "hi"}]

    tokens = list(client.chat_stream(messages))

    assert tokens == ["Hel", "lo"]
    client._client.chat.assert_called_once_with(
        model=settings.chat_model,
        messages=messages,
        stream=True,
        options={"temperature": settings.temperature, "num_ctx": settings.context_window},
    )
