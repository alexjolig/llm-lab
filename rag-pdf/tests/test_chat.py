"""Tests for chat.py: prompt building and the interactive loop (input and LLM are mocked)."""

import re

import pytest

import chat
from config import settings
from rag import vector_store
from rag.chunking import Chunk


def test_build_context_labels_and_separates_chunks():
    hits = [
        {"text": "first", "source": "a.pdf", "page": 1},
        {"text": "second", "source": "b.pdf", "page": 7},
    ]
    assert chat.build_context(hits) == "[a.pdf, page 1]\nfirst\n\n---\n\n[b.pdf, page 7]\nsecond"


def test_build_context_empty():
    assert chat.build_context([]) == ""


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
        monkeypatch.setattr(chat, "chat_stream", fake_chat_stream)
        chat.main()
        return capsys.readouterr().out, sent

    return _run


def test_question_retrieves_context_and_prints_answer_and_sources(indexed, run_chat, monkeypatch):
    monkeypatch.setattr(settings, "top_k", 2)
    out, sent = run_chat(["How long is a match?", "exit"])

    assert len(sent) == 1
    messages = sent[0]
    assert messages[0] == {"role": "system", "content": settings.system_prompt}
    assert messages[-1]["role"] == "user"
    assert "Question: How long is a match?" in messages[-1]["content"]
    assert "[rules.pdf, page 30]" in messages[-1]["content"]
    assert "Assistant: It lasts 90 minutes." in out
    assert "Sources: rules.pdf p.30, rules.pdf p.50" in out


def test_sources_hidden_when_disabled(indexed, run_chat, monkeypatch):
    monkeypatch.setattr(settings, "show_sources", False)
    out, _ = run_chat(["question", "quit"])
    assert "Sources:" not in out


def test_history_carries_plain_questions_and_answers(indexed, run_chat):
    _, sent = run_chat(["first question", "second question"])

    second_call = sent[1]
    # system + previous user + previous assistant + new user
    assert [m["role"] for m in second_call] == ["system", "user", "assistant", "user"]
    assert second_call[1]["content"] == "first question"  # stored without injected context
    assert second_call[2]["content"] == "It lasts 90 minutes."  # full streamed answer


def test_history_is_trimmed_to_configured_turns(indexed, run_chat, monkeypatch):
    monkeypatch.setattr(settings, "chat_history_turns", 1)
    _, sent = run_chat(["q1", "q2", "q3"])
    # Only the last turn (q2 + its answer) is kept when asking q3; q1 is dropped.
    assert [m["role"] for m in sent[2]] == ["system", "user", "assistant", "user"]
    assert sent[2][1]["content"] == "q2"


def test_history_disabled_when_zero_turns(indexed, run_chat, monkeypatch):
    monkeypatch.setattr(settings, "chat_history_turns", 0)
    _, sent = run_chat(["q1", "q2"])
    assert len(sent[1]) == 2  # just system + current question


def test_clear_command_resets_history(indexed, run_chat):
    out, sent = run_chat(["q1", "clear", "q2"])
    assert "History cleared." in out
    assert len(sent) == 2
    assert len(sent[1]) == 2


def test_empty_input_is_ignored(indexed, run_chat):
    _, sent = run_chat(["", "   ", "exit"])
    assert sent == []


def test_keyboard_interrupt_exits_cleanly(indexed, monkeypatch):
    def raise_interrupt(prompt=""):
        raise KeyboardInterrupt
    monkeypatch.setattr("builtins.input", raise_interrupt)
    chat.main()  # must return without raising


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
