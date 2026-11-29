"""The LangGraph agent: an LLM that loops between thinking and calling tools.

    START -> agent --(tool calls?)--> tools -> agent -> ... --(no tool calls)--> END

- "agent" node (call_model): the chat model, with the tools bound, reads the conversation
  and either answers or asks for one or more tool calls.
- "tools" node (ToolNode): runs the requested tools and appends their results as
  ToolMessages; control goes back to the agent, which can call more tools or answer.

A checkpointer stores each conversation (thread_id) so follow-up questions have context.

Two entry points:
- build_agent(settings): used by chat.py; creates the real Ollama model, the two
  knowledge bases and the four tools, then calls build_graph().
- build_graph(llm, tools, ...): only the graph wiring; tests call it with a fake model.
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agent.knowledge import KnowledgeBase, format_confluence_hit, format_pdf_hit
from agent.tools import make_tools
from config import Settings
from shared_tools.ollama_client import OllamaClient
from shared_tools.vector_store import VectorStore


def recent_turns(messages: list[AnyMessage], turns: int) -> list[AnyMessage]:
    """Keep the current question plus the last `turns` earlier question/answer turns.

    A "turn" starts at a user (Human) message and includes everything after it: the AI
    tool calls, the tool results and the final answer. Cutting only at user messages keeps
    every tool call together with its result, which chat models require.

    Example with turns=1:
        [q1, a1, q2, tool_call, tool_result, a2, q3]  ->  [q2, tool_call, tool_result, a2, q3]
    """
    # Positions of all user messages, i.e. where each turn starts.
    starts = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    if not starts:
        return messages
    # The last start is the current question; go back `turns` more (never before the first).
    return messages[starts[max(len(starts) - 1 - turns, 0)] :]


def build_graph(
    llm: BaseChatModel,
    tools: list[BaseTool],
    system_prompt: str,
    history_turns: int = 3,
    checkpointer=None,
):
    """Wire the model and tools into a compiled LangGraph agent.

    Args:
        llm:           any LangChain chat model that supports tool calling.
        tools:         the tools the model may call.
        system_prompt: instructions sent as the first message on every model call.
        history_turns: earlier question/answer turns sent to the model (see recent_turns).
        checkpointer:  stores each thread's messages between questions (None = no memory).

    Returns:
        A compiled graph; run it with .invoke() or .stream().
    """
    # bind_tools sends the tools' names, descriptions and argument schemas to the model
    # with every request, so it can answer with tool calls instead of text.
    llm_with_tools = llm.bind_tools(tools)

    def call_model(state: MessagesState) -> dict:
        """The "agent" node: ask the model what to do next.

        state["messages"] is the whole thread (from the checkpointer) plus this question
        and any tool results so far. Only the recent part is sent, after the system prompt.
        The returned AI message is appended to the state (MessagesState adds, not replaces).
        """
        messages = [SystemMessage(system_prompt), *recent_turns(state["messages"], history_turns)]
        return {"messages": [llm_with_tools.invoke(messages)]}

    # The graph state is just the list of messages.
    graph = StateGraph(MessagesState)

    # Nodes: the model, and LangGraph's ToolNode, which runs every tool call in the last
    # AI message and returns one ToolMessage per call. If a tool raises (e.g. bad
    # arguments), ToolNode returns the error as a ToolMessage so the model can react.
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(tools))

    # Edges: always start with the model.
    graph.add_edge(START, "agent")
    # After the model: tools_condition goes to "tools" if the last AI message has tool
    # calls, otherwise to END (the message is the final answer).
    graph.add_conditional_edges("agent", tools_condition)
    # After tools ran: back to the model, which now sees the tool results.
    graph.add_edge("tools", "agent")

    return graph.compile(checkpointer=checkpointer)


def build_agent(settings: Settings):
    """Build the agent from settings: Ollama chat model, the four tools, in-memory history."""
    # The chat model that decides on tool calls and writes the answers.
    llm = ChatOllama(
        model=settings.chat_model,
        base_url=settings.ollama_base_url,
        temperature=settings.temperature,
        num_ctx=settings.context_window,
        client_kwargs={"timeout": settings.ollama_timeout_seconds},
    )

    # Embedding client used to turn search questions into vectors. One client serves both
    # indexes (same embedding model as the rag services used to build them).
    ollama = OllamaClient(settings)

    def store(persist_dir, collection_name) -> VectorStore:
        """A VectorStore for one existing index: a copy of the settings with
        chroma_persist_dir / chroma_collection_name pointing at that index."""
        source = settings.model_copy(
            update={"chroma_persist_dir": persist_dir, "chroma_collection_name": collection_name}
        )
        return VectorStore(source, ollama)

    # The two document sources, read from the folders where rag-pdf and rag-confluence
    # store their indexes. Each knows how to label its hits and how to build its index.
    pdf = KnowledgeBase(
        name="PDF",
        store=store(settings.pdf_chroma_persist_dir, settings.pdf_collection_name),
        format_hit=format_pdf_hit,
        ingest_hint="Build it with: cd rag-pdf && uv run python ingest.py",
    )
    confluence = KnowledgeBase(
        name="Confluence",
        store=store(settings.confluence_chroma_persist_dir, settings.confluence_collection_name),
        format_hit=format_confluence_hit,
        ingest_hint="Build it with: cd rag-confluence && uv run python ingest.py",
    )

    # search_confluence_pages, search_pdf_documents, get_current_datetime, add_numbers.
    tools = make_tools(
        pdf,
        confluence,
        pdf_description=settings.pdf_tool_description,
        confluence_description=settings.confluence_tool_description,
        timezone=settings.timezone,
    )

    # InMemorySaver keeps conversations in this process only (lost when chat.py exits).
    return build_graph(
        llm, tools, settings.system_prompt, settings.chat_history_turns, InMemorySaver()
    )
