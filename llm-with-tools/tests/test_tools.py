"""Tests for agent/tools.py."""

from datetime import datetime
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pytest

from agent import tools


@pytest.mark.parametrize(
    "args, expected",
    [
        ({"a": 2, "b": 3}, 5),
        ({"a": 1234.5, "b": 765.5}, 2000),
        ({"a": 0.25, "b": 3.5}, 3.75),
        ({"a": -4, "b": 1.5}, -2.5),
        ({"a": "1234.5", "b": "765.5"}, 2000),  # small models often send numbers as strings
    ],
)
def test_add_numbers(args, expected):
    assert tools.add_numbers.invoke(args) == expected


def test_add_numbers_rejects_non_numbers():
    with pytest.raises(Exception):
        tools.add_numbers.invoke({"a": "two", "b": 3})


def test_add_numbers_schema_has_described_number_args():
    schema = tools.add_numbers.tool_call_schema.model_json_schema()
    assert schema["required"] == ["a", "b"]
    assert schema["properties"]["a"]["type"] == "number"
    assert "decimals" in schema["properties"]["a"]["description"]


def test_datetime_tool_formats_current_time(monkeypatch):
    fixed = datetime(2026, 11, 28, 14, 5, 9, tzinfo=ZoneInfo("Europe/Rome"))
    monkeypatch.setattr(tools, "now", lambda tz="": fixed)
    assert tools.make_datetime_tool().invoke({}) == "2026-11-28T14:05:09+01:00 (Saturday, CET)"


def test_now_uses_configured_timezone():
    assert tools.now("Asia/Tokyo").utcoffset().total_seconds() == 9 * 3600
    assert tools.now().tzinfo is not None  # local time is timezone-aware too


def test_search_tool_delegates_to_knowledge_base():
    kb = MagicMock()
    kb.retrieve.return_value = "[a.pdf, page 1]\ntext"
    tool = tools.make_search_tool("search_x", "Search X.", kb)

    assert tool.name == "search_x"
    assert tool.description == "Search X."
    assert tool.invoke({"question": "q?"}) == "[a.pdf, page 1]\ntext"
    kb.retrieve.assert_called_once_with("q?")


def test_make_tools_returns_the_four_tools():
    names = [t.name for t in tools.make_tools(
        MagicMock(), MagicMock(), pdf_description="p", confluence_description="c"
    )]
    assert names == ["search_confluence_pages", "search_pdf_documents", "get_current_datetime", "add_numbers"]
