"""The tools the agent can call.

The LLM never runs code itself. It sees each tool's name, description and argument
schema (generated from the Python signature and docstring), and when it wants a tool it
replies with a "tool call" (name + arguments). LangGraph's ToolNode then runs the Python
function below and sends the return value back to the model as a ToolMessage.

So the docstrings and argument descriptions here are prompts for the model: they decide
when it calls each tool and how it fills in the arguments.

Tools:
- search_confluence_pages(question) -> KnowledgeBase.retrieve on the Confluence index
- search_pdf_documents(question)    -> KnowledgeBase.retrieve on the PDF index
- get_current_datetime()            -> now() formatted as text
- add_numbers(a, b)                 -> a + b
"""

from datetime import datetime
from typing import Annotated
from zoneinfo import ZoneInfo

from langchain_core.tools import BaseTool, StructuredTool, tool
from pydantic import Field

from agent.knowledge import KnowledgeBase


def now(timezone: str = "") -> datetime:
    """Current time in the given IANA timezone, or in the system's local timezone.

    Kept as a separate function so tests can replace it with a fixed time.
    """
    return datetime.now(ZoneInfo(timezone)) if timezone else datetime.now().astimezone()


def make_datetime_tool(timezone: str = "") -> BaseTool:
    """Create the date/time tool for the configured timezone ("" = system local time).

    It's built by a factory so the timezone from settings is fixed in, and the model
    doesn't have to (and can't) pass one.
    """

    # @tool turns the function into a LangChain tool: its name becomes the tool name and
    # its docstring the description the model reads.
    @tool
    def get_current_datetime() -> str:
        """Return the current date and time (ISO 8601 with UTC offset, plus weekday and timezone)."""
        current = now(timezone)
        # e.g. "2026-12-01T10:15:00+01:00 (Tuesday, CET)": the weekday saves the model
        # from working it out (small models often get it wrong).
        return f"{current.isoformat(timespec='seconds')} ({current:%A}, {current.tzname()})"

    return get_current_datetime


# Small models (e.g. llama3.1:8b) sometimes drop decimals when several tools are bound;
# spelling out "decimals included" in the argument descriptions fixes that in practice.
# The float type hints also make LangChain convert numbers sent as strings ("1234.5").
@tool
def add_numbers(
    a: Annotated[float, Field(description="First number, exactly as written by the user, decimals included (e.g. 1234.5)")],
    b: Annotated[float, Field(description="Second number, exactly as written by the user, decimals included (e.g. 765.5)")],
) -> float:
    """Return the sum of two numbers, a + b."""
    result = a + b
    # 2 + 3 -> 5 rather than 5.0, which reads better in the answer.
    return int(result) if result.is_integer() else result


def make_search_tool(name: str, description: str, kb: KnowledgeBase) -> BaseTool:
    """Create a document search tool for one knowledge base.

    It answers by retrieval: it returns the relevant passages (with their sources), and
    the agent writes the answer from them and cites the sources.

    Args:
        name:        tool name the model sees, e.g. "search_pdf_documents".
        description: when to use it; comes from settings so it can describe your documents.
        kb:          the index to search.
    """

    def search(question: str) -> str:
        # The model chooses `question`: usually the user's question, sometimes rephrased.
        return kb.retrieve(question)

    # StructuredTool (instead of @tool) because name and description come from arguments.
    return StructuredTool.from_function(func=search, name=name, description=description)


def make_tools(
    pdf: KnowledgeBase,
    confluence: KnowledgeBase,
    *,
    pdf_description: str,
    confluence_description: str,
    timezone: str = "",
) -> list[BaseTool]:
    """Return all tools of the agent, ready to bind to the model (see graph.build_agent)."""
    return [
        make_search_tool("search_confluence_pages", confluence_description, confluence),
        make_search_tool("search_pdf_documents", pdf_description, pdf),
        make_datetime_tool(timezone),
        add_numbers,
    ]
