"""Interactive chat with an LLM that can use tools. This is the entry point of the service.

Tools: search the PDF documents, search the Confluence pages, get the current date and
time, add two numbers. The agent decides which (if any) to call for each question.

Flow:
    main()                     -> builds the agent once, then loops reading questions
      ask(agent, question)     -> runs one question through the LangGraph agent
        agent.stream(...)      -> agent/graph.py: model <-> tools loop until an answer
      print the answer

Usage:
    uv run python chat.py            # start chatting
    uv run python chat.py --graph    # print the agent's LangGraph graph (Mermaid) and exit
Type 'exit' or 'quit' to leave, 'clear' to start a new conversation.
"""

import argparse
import uuid

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError

from agent.graph import build_agent
from config import settings


def format_tool_call(call: dict) -> str:
    """Render one tool call for the terminal, e.g. "  [tool] add_numbers(a=1, b=2)".

    `call` is one entry of AIMessage.tool_calls: {"name": ..., "args": {...}, "id": ...}.
    """
    args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
    return f"  [tool] {call['name']}({args})"


def ask(agent, question: str, thread_id: str) -> str:
    """Run one question through the agent, printing tool calls as they happen.

    Args:
        agent:     the compiled LangGraph graph returned by build_agent().
        question:  the user's text.
        thread_id: identifies the conversation; the agent's checkpointer stores the
                   message history under this id, so follow-up questions have context.

    Returns:
        The final answer text (the last AI message that requested no tools).

    Raises:
        GraphRecursionError: if the agent needed more than settings.recursion_limit steps
        (e.g. the model keeps calling tools in a loop). main() turns it into a message.
    """
    # "configurable.thread_id" selects the conversation in the checkpointer;
    # "recursion_limit" caps the number of graph steps (each agent or tools run is a step).
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": settings.recursion_limit}
    answer = ""

    # Only the NEW question is sent: the checkpointer adds the earlier messages of this
    # thread. stream_mode="updates" yields {node_name: {"messages": [...]}} each time a
    # node ("agent" or "tools") finishes, so tool calls can be shown before the answer.
    for update in agent.stream({"messages": [HumanMessage(question)]}, config, stream_mode="updates"):
        # Only the "agent" node produces AI messages; "tools" updates (ToolMessages) are skipped.
        for message in (update.get("agent") or {}).get("messages", []):
            if not isinstance(message, AIMessage):
                continue
            # The model asked for tools: show which ones (the graph runs them next).
            if message.tool_calls and settings.show_tool_calls:
                for call in message.tool_calls:
                    print(format_tool_call(call), flush=True)
            # No tool calls means this is the model's final answer for this question.
            if not message.tool_calls:
                answer = message.content
    return answer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options (argv=None means sys.argv)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--graph",
        action="store_true",
        help="print the agent's graph as Mermaid text and exit (paste it into https://mermaid.live to view it)",
    )
    return parser.parse_args(argv)


def main(show_graph: bool = False) -> None:
    """Build the agent, then read questions until the user exits.

    Args:
        show_graph: print the graph (nodes and edges) as Mermaid text instead of chatting.
    """
    # Build the model, tools and graph once; reused for every question.
    # (Building doesn't contact Ollama, so --graph works without a running server.)
    agent = build_agent(settings)

    # --graph: LangGraph can describe its own structure. draw_mermaid() returns text
    # (dotted arrows = conditional edges chosen by tools_condition, solid = fixed edges).
    if show_graph:
        print(agent.get_graph().draw_mermaid())
        return

    # One conversation = one checkpointer thread. A new id means an empty history.
    thread_id = str(uuid.uuid4())
    print(f"Chatting with {settings.chat_model} + tools ('exit' to quit, 'clear' to reset).\n")

    while True:
        # Ctrl+D (EOFError) or Ctrl+C (KeyboardInterrupt) exits cleanly.
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        # Special inputs: blank lines are ignored, exit/quit leaves, clear starts a new
        # thread (the old history stays in memory but is no longer used).
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        if question.lower() == "clear":
            thread_id = str(uuid.uuid4())
            print("History cleared.\n")
            continue

        # Run the question through the agent. If it hits the step limit, show a friendly
        # message instead of a traceback and keep the chat going.
        try:
            answer = ask(agent, question, thread_id)
        except GraphRecursionError:
            answer = "Sorry, I couldn't finish within the step limit (too many tool calls)."
        print(f"Assistant: {answer}\n")


# Run the chat only when this file is executed directly (not when imported by tests).
if __name__ == "__main__":
    main(show_graph=parse_args().graph)
