"""Tests for the command-line entry points (`python ingest.py`, `python chat.py`)."""

import runpy
import sys

import config
from config import settings


def test_ingest_script_parses_reset_flag(tmp_config, fake_embeddings, monkeypatch, capsys):
    # Run ingest.py as if from the shell with `--reset`; nothing is selected, so no HTTP calls.
    monkeypatch.setattr(settings, "space_keys", [])
    monkeypatch.setattr(sys, "argv", ["ingest.py", "--reset"])
    runpy.run_path(str(config.BASE_DIR / "ingest.py"), run_name="__main__")
    assert "No Confluence pages selected" in capsys.readouterr().out


def test_chat_script_starts_and_exits_on_eof(tmp_config, fake_embeddings, monkeypatch, capsys):
    monkeypatch.setattr(settings, "space_keys", [])

    def eof(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    runpy.run_path(str(config.BASE_DIR / "chat.py"), run_name="__main__")
    assert f"Chatting with {settings.chat_model}" in capsys.readouterr().out
