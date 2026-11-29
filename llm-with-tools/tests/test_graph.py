"""Tests for agent/graph.py: routing between the model and the tools (model is faked)."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent import graph as graph_module
from agent.graph import build_agent, build_graph, recent_turns
from agent.tools import add_numbers
from config import settings
from tests.conftest import FakeToolModel


def tool_call(name, args, id="call-1"):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": id}])


def test_tool_call_is_executed_and_result_fed_back():
    model = FakeToolModel(messages=iter([tool_call("add_numbers", {"a": 2, "b": 3}), AIMessage("2 + 3 = 5")]))
    agent = build_graph(model, [add_numbers], "SYS")

    result = agent.invoke({"messages": [HumanMessage("what is 2+3?")]})

    assert model.bound == ["add_numbers"]
    assert result["messages"][-1].content == "2 + 3 = 5"
    tool_msg = result["messages"][2]
    assert isinstance(tool_msg, ToolMessage) and tool_msg.content == "5"
    # Second model call saw: system prompt, question, its tool call and the tool result.
    second_input = model.seen[1]
    assert isinstance(second_input[0], SystemMessage) and second_input[0].content == "SYS"
    assert [type(m) for m in second_input[1:]] == [HumanMessage, AIMessage, ToolMessage]


def test_answer_without_tools_ends_immediately():
    model = FakeToolModel(messages=iter([AIMessage("Hello!")]))
    result = build_graph(model, [add_numbers], "SYS").invoke({"messages": [HumanMessage("hi")]})
    assert [m.content for m in result["messages"]] == ["hi", "Hello!"]
    assert len(model.seen) == 1


def test_tool_errors_are_returned_to_the_model():
    model = FakeToolModel(messages=iter([tool_call("add_numbers", {"a": "two", "b": 3}), AIMessage("sorry")]))
    result = build_graph(model, [add_numbers], "SYS").invoke({"messages": [HumanMessage("two plus 3")]})
    assert result["messages"][2].status == "error"
    assert result["messages"][-1].content == "sorry"


def test_checkpointer_keeps_conversation_per_thread():
    model = FakeToolModel(messages=iter([AIMessage("first"), AIMessage("second"), AIMessage("other")]))
    agent = build_graph(model, [add_numbers], "SYS", checkpointer=InMemorySaver())
    a = {"configurable": {"thread_id": "a"}}

    agent.invoke({"messages": [HumanMessage("q1")]}, a)
    agent.invoke({"messages": [HumanMessage("q2")]}, a)
    agent.invoke({"messages": [HumanMessage("q3")]}, {"configurable": {"thread_id": "b"}})

    assert [m.content for m in model.seen[1][1:]] == ["q1", "first", "q2"]
    assert [m.content for m in model.seen[2][1:]] == ["q3"]


def test_recent_turns_cuts_only_at_user_messages():
    msgs = [
        HumanMessage("q1"), AIMessage("a1"),
        HumanMessage("q2"), tool_call("add_numbers", {"a": 1, "b": 2}),
        ToolMessage("3", tool_call_id="call-1"), AIMessage("a2"),
        HumanMessage("q3"),
    ]
    assert recent_turns(msgs, 1) == msgs[2:]  # q2's tool call stays with its result
    assert recent_turns(msgs, 0) == msgs[-1:]
    assert recent_turns(msgs, 10) == msgs
    assert recent_turns([], 3) == []


def test_build_agent_wires_four_tools_and_settings(monkeypatch):
    captured = {}

    def fake_build_graph(llm, tools, system_prompt, history_turns, checkpointer):
        captured.update(llm=llm, tools=tools, system_prompt=system_prompt, history_turns=history_turns)
        return "graph"

    monkeypatch.setattr(graph_module, "build_graph", fake_build_graph)
    assert build_agent(settings) == "graph"

    assert captured["llm"].model == settings.chat_model
    assert captured["llm"].base_url == settings.ollama_base_url
    assert [t.name for t in captured["tools"]] == [
        "search_confluence_pages", "search_pdf_documents", "get_current_datetime", "add_numbers"
    ]
    assert captured["system_prompt"] == settings.system_prompt
    assert captured["history_turns"] == settings.chat_history_turns
