"""Tests for shared_tools/chat.py: the interactive loop (input and LLM are mocked)."""

import re

import pytest

from shared_tools.chat import run_chat


def build_context(hits):
    return "\n---\n".join(f"[{h['doc']}]\n{h['text']}" for h in hits)


def format_sources(hits):
    return "Sources: " + ", ".join(sorted({h["doc"] for h in hits}))


@pytest.fixture
def indexed(store, collection):
    store.add(
        collection,
        ["rules:c0", "rules:c1"],
        ["match lasts ninety minutes", "offside rule details"],
        [{"doc": "rules"}, {"doc": "rules"}],
    )
    return collection


@pytest.fixture
def chat(settings, store, monkeypatch, capsys):
    """Run run_chat() with scripted user inputs and a fake LLM.

    Returns (stdout, list_of_message_lists_sent_to_the_llm, ingest_calls).
    """
    def _run(inputs, reply="It lasts 90 minutes."):
        answers = iter(inputs)

        def fake_input(prompt=""):
            try:
                return next(answers)
            except StopIteration:
                raise EOFError  # simulate Ctrl+D when inputs run out

        sent, ingested = [], []

        def fake_generate(messages):
            sent.append(messages)
            yield from re.findall(r"\S+\s*", reply)  # stream word by word, keeping spaces

        monkeypatch.setattr("builtins.input", fake_input)
        run_chat(
            settings, store,
            ingest=lambda: ingested.append(True),
            generate=fake_generate,
            build_context=build_context,
            format_sources=format_sources,
            corpus="docs",
        )
        return capsys.readouterr().out, sent, ingested

    return _run


def test_question_retrieves_context_and_prints_answer_and_sources(settings, indexed, chat):
    settings.top_k = 2
    out, sent, ingested = chat(["How long is a match?", "exit"])

    assert ingested == []
    assert len(sent) == 1
    messages = sent[0]
    assert messages[0] == {"role": "system", "content": settings.system_prompt}
    assert messages[-1]["role"] == "user"
    assert "Question: How long is a match?" in messages[-1]["content"]
    assert "[rules]\nmatch lasts ninety minutes" in messages[-1]["content"]
    assert "Chatting with llama3.1:8b. Ask about your docs" in out
    assert "Assistant: It lasts 90 minutes." in out
    assert "Sources: rules" in out


def test_sources_hidden_when_disabled(settings, indexed, chat):
    settings.show_sources = False
    out, _, _ = chat(["question", "quit"])
    assert "Sources:" not in out


def test_history_carries_plain_questions_and_answers(indexed, chat):
    _, sent, _ = chat(["first question", "second question"])

    second_call = sent[1]
    # system + previous user + previous assistant + new user
    assert [m["role"] for m in second_call] == ["system", "user", "assistant", "user"]
    assert second_call[1]["content"] == "first question"  # stored without injected context
    assert second_call[2]["content"] == "It lasts 90 minutes."  # full streamed answer


def test_history_is_trimmed_to_configured_turns(settings, indexed, chat):
    settings.chat_history_turns = 1
    _, sent, _ = chat(["q1", "q2", "q3"])
    # Only the last turn (q2 + its answer) is kept when asking q3; q1 is dropped.
    assert [m["role"] for m in sent[2]] == ["system", "user", "assistant", "user"]
    assert sent[2][1]["content"] == "q2"


def test_history_disabled_when_zero_turns(settings, indexed, chat):
    settings.chat_history_turns = 0
    _, sent, _ = chat(["q1", "q2"])
    assert len(sent[1]) == 2  # just system + current question


def test_clear_command_resets_history(indexed, chat):
    out, sent, _ = chat(["q1", "clear", "q2"])
    assert "History cleared." in out
    assert len(sent) == 2
    assert len(sent[1]) == 2


def test_empty_input_is_ignored(indexed, chat):
    _, sent, _ = chat(["", "   ", "exit"])
    assert sent == []


def test_keyboard_interrupt_exits_cleanly(settings, store, indexed, monkeypatch):
    def raise_interrupt(prompt=""):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", raise_interrupt)
    run_chat(settings, store, ingest=lambda: None, generate=lambda m: iter(()),
             build_context=build_context, format_sources=format_sources, corpus="docs")


def test_empty_store_triggers_ingest(collection, chat):
    out, _, ingested = chat(["exit"])
    assert ingested == [True]
    assert "Vector store is empty - indexing docs first." in out


def test_refuses_on_embedding_model_mismatch(settings, store, indexed):
    settings.embedding_model = "another-model"
    with pytest.raises(RuntimeError):
        run_chat(settings, store, ingest=lambda: None, generate=lambda m: iter(()),
                 build_context=build_context, format_sources=format_sources, corpus="docs")
