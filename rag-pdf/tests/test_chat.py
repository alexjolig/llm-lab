"""Tests for chat.py: PDF-specific prompt/source formatting and wiring into the shared loop.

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
        {"text": "first", "source": "a.pdf", "page": 1},
        {"text": "second", "source": "b.pdf", "page": 7},
    ]
    assert chat.build_context(hits) == "[a.pdf, page 1]\nfirst\n\n---\n\n[b.pdf, page 7]\nsecond"


def test_build_context_empty():
    assert chat.build_context([]) == ""


def test_format_sources_dedupes_and_sorts():
    hits = [
        {"source": "b.pdf", "page": 2},
        {"source": "a.pdf", "page": 9},
        {"source": "b.pdf", "page": 2},
        {"source": "a.pdf", "page": 3},
    ]
    assert chat.format_sources(hits) == "Sources: a.pdf p.3, a.pdf p.9, b.pdf p.2"


@pytest.fixture
def indexed(collection):
    """A collection pre-filled with a few chunks."""
    vector_store.add_chunks(collection, [
        Chunk(text="match lasts ninety minutes", source="rules.pdf", page=30, chunk_index=0),
        Chunk(text="offside rule details", source="rules.pdf", page=50, chunk_index=0),
    ])
    return collection


@pytest.fixture
def run_chat(monkeypatch, capsys):
    """Run chat.main() with scripted user inputs and a fake LLM.

    Returns (stdout, list_of_message_lists_sent_to_the_llm).
    """
    def _run(inputs, reply="It lasts 90 minutes."):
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
    out, sent = run_chat(["How long is a match?", "exit"])

    assert len(sent) == 1
    messages = sent[0]
    assert messages[0] == {"role": "system", "content": settings.system_prompt}
    assert "Question: How long is a match?" in messages[-1]["content"]
    assert "[rules.pdf, page 30]" in messages[-1]["content"]
    assert "Ask about your PDFs" in out
    assert "Assistant: It lasts 90 minutes." in out
    assert "Sources: rules.pdf p.30, rules.pdf p.50" in out


def test_empty_store_triggers_ingest(collection, run_chat, monkeypatch):
    calls = []
    monkeypatch.setattr(chat, "ingest", lambda: calls.append(True))
    out, _ = run_chat(["exit"])
    assert calls == [True]
    assert "Vector store is empty - indexing PDFs first." in out


def test_main_refuses_on_embedding_model_mismatch(indexed, monkeypatch):
    monkeypatch.setattr(settings, "embedding_model", "another-model")
    with pytest.raises(RuntimeError):
        chat.main()
