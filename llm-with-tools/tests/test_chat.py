"""Tests for chat.py: printing tool calls, answers and the REPL commands (model is faked)."""

import runpy
import sys

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

import chat
import config
from agent.graph import build_graph
from agent.tools import add_numbers, make_datetime_tool
from config import settings
from tests.conftest import FakeToolModel


def make_agent(*replies):
    model = FakeToolModel(messages=iter(replies))
    return build_graph(model, [add_numbers, make_datetime_tool()], "SYS", checkpointer=InMemorySaver()), model


def scripted_input(monkeypatch, inputs):
    answers = iter(inputs)

    def fake_input(prompt=""):
        try:
            return next(answers)
        except StopIteration:
            raise EOFError

    monkeypatch.setattr("builtins.input", fake_input)


def test_ask_prints_tool_calls_and_returns_answer(capsys):
    agent, _ = make_agent(
        AIMessage("", tool_calls=[{"name": "add_numbers", "args": {"a": 1.5, "b": 2}, "id": "1"}]),
        AIMessage("It's 3.5."),
    )
    answer = chat.ask(agent, "1.5 + 2?", "t1")
    assert answer == "It's 3.5."
    assert "[tool] add_numbers(a=1.5, b=2)" in capsys.readouterr().out


def test_ask_hides_tool_calls_when_disabled(monkeypatch, capsys):
    monkeypatch.setattr(settings, "show_tool_calls", False)
    agent, _ = make_agent(
        AIMessage("", tool_calls=[{"name": "get_current_datetime", "args": {}, "id": "1"}]),
        AIMessage("It's Saturday."),
    )
    assert chat.ask(agent, "day?", "t1") == "It's Saturday."
    assert "[tool]" not in capsys.readouterr().out


def test_main_loop_handles_commands_and_history(monkeypatch, capsys):
    agent, model = make_agent(AIMessage("a1"), AIMessage("a2"), AIMessage("a3"))
    monkeypatch.setattr(chat, "build_agent", lambda s: agent)
    scripted_input(monkeypatch, ["q1", "", "q2", "clear", "q3", "exit", "never asked"])

    chat.main()

    out = capsys.readouterr().out
    assert "Assistant: a1" in out and "Assistant: a3" in out
    assert "History cleared." in out
    assert [m.content for m in model.seen[1][1:]] == ["q1", "a1", "q2"]  # same thread
    assert [m.content for m in model.seen[2][1:]] == ["q3"]              # new thread after clear
    assert len(model.seen) == 3                                          # stopped at exit


def test_recursion_limit_gives_friendly_message(monkeypatch, capsys):
    loop = [AIMessage("", tool_calls=[{"name": "get_current_datetime", "args": {}, "id": str(i)}]) for i in range(50)]
    agent, _ = make_agent(*loop)
    monkeypatch.setattr(chat, "build_agent", lambda s: agent)
    monkeypatch.setattr(settings, "recursion_limit", 4)
    scripted_input(monkeypatch, ["loop forever"])

    chat.main()

    assert "couldn't finish within the step limit" in capsys.readouterr().out


def test_script_entry_point_exits_on_eof(monkeypatch, capsys):
    monkeypatch.setattr("agent.graph.build_agent", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["chat.py"])
    scripted_input(monkeypatch, [])
    runpy.run_path(str(config.BASE_DIR / "chat.py"), run_name="__main__")
    assert f"Chatting with {settings.chat_model} + tools" in capsys.readouterr().out


def test_parse_args():
    assert chat.parse_args([]).graph is False
    assert chat.parse_args(["--graph"]).graph is True


def test_graph_option_prints_mermaid_and_does_not_chat(monkeypatch, capsys):
    # Real build_agent: building the graph needs no Ollama server.
    monkeypatch.setattr("builtins.input", lambda prompt="": pytest.fail("should not prompt"))
    monkeypatch.setattr(sys, "argv", ["chat.py", "--graph"])

    runpy.run_path(str(config.BASE_DIR / "chat.py"), run_name="__main__")

    out = capsys.readouterr().out
    assert "graph TD;" in out
    assert "__start__ --> agent;" in out
    assert "agent -.-> tools;" in out and "agent -.-> __end__;" in out
    assert "tools --> agent;" in out
    for tool in ("search_confluence_pages", "search_pdf_documents", "get_current_datetime", "add_numbers"):
        assert tool in out
    assert "Chatting with" not in out
