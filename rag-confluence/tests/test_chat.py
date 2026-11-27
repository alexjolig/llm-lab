"""Tests for chat.py: Confluence-specific prompt/source formatting and wiring into the shared loop.

The loop itself (history, commands, exiting) is tested in shared-tools.
"""

import re

import pytest

import chat
from config import settings
from rag import ollama_client, vector_store
from rag.chunking import Chunk


def test_build_context_labels_and_separates_chunks():
    hits = [
        {"text": "first", "title": "Guide", "url": "u1"},
        {"text": "second", "title": "FAQ", "url": "u2"},
    ]
    assert chat.build_context(hits) == '[Page: "Guide"]\nfirst\n\n---\n\n[Page: "FAQ"]\nsecond'


def test_build_context_empty():
    assert chat.build_context([]) == ""


def test_format_sources_dedupes_and_keeps_order():
    hits = [
        {"title": "B", "url": "ub"},
        {"title": "A", "url": "ua"},
        {"title": "B", "url": "ub"},
    ]
    assert chat.format_sources(hits) == "Sources:\n  - B: ub\n  - A: ua"


@pytest.fixture
def indexed(collection):
    """A collection pre-filled with chunks from two pages."""
    vector_store.add_chunks(collection, [
        Chunk(text="vacation policy twenty days", page_id="1", title="Leave Policy", space="HR",
              url="https://wiki.example.com/1", version=1, chunk_index=0),
        Chunk(text="deploy pipeline steps", page_id="2", title="Deploy Guide", space="ENG",
              url="https://wiki.example.com/2", version=1, chunk_index=0),
    ])
    return collection


@pytest.fixture
def run_chat(monkeypatch, capsys):
    """Run chat.main() with scripted user inputs and a fake LLM.

    Returns (stdout, list_of_message_lists_sent_to_the_llm).
    """
    def _run(inputs, reply="You get 20 days."):
        answers = iter(inputs)

        def fake_input(prompt=""):
            try:
                return next(answers)
            except StopIteration:
                raise EOFError  # simulate Ctrl+D when inputs run out

        sent = []

        def fake_chat_stream(messages):
            sent.append(messages)
            yield from re.findall(r"\S+\s*", reply)  # stream word by word, keeping spaces

        monkeypatch.setattr("builtins.input", fake_input)
        monkeypatch.setattr(ollama_client.ollama, "chat_stream", fake_chat_stream)
        chat.main()
        return capsys.readouterr().out, sent

    return _run


def test_question_retrieves_context_and_prints_answer_and_sources(indexed, run_chat, monkeypatch):
    monkeypatch.setattr(settings, "top_k", 2)
    out, sent = run_chat(["How many vacation days?", "exit"])

    messages = sent[0]
    assert messages[0] == {"role": "system", "content": settings.system_prompt}
    assert "Question: How many vacation days?" in messages[-1]["content"]
    assert '[Page: "Leave Policy"]' in messages[-1]["content"]
    assert "Assistant: You get 20 days." in out
    assert "  - Leave Policy: https://wiki.example.com/1" in out


def test_empty_store_triggers_ingest(collection, run_chat, monkeypatch):
    calls = []
    monkeypatch.setattr(chat, "ingest", lambda: calls.append(True))
    out, _ = run_chat(["exit"])
    assert calls == [True]
    assert "Vector store is empty" in out


def test_main_refuses_on_embedding_model_mismatch(indexed, monkeypatch):
    monkeypatch.setattr(settings, "embedding_model", "another-model")
    with pytest.raises(RuntimeError):
        chat.main()
