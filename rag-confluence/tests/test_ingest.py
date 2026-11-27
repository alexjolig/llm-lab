"""Tests for ingest.py: syncing Confluence pages into ChromaDB (Confluence is faked)."""

import pytest

import ingest
from config import settings
from rag.vector_store import get_collection, indexed_page_versions
from tests.conftest import make_page

# Text long enough (with chunk_size=800) to give one chunk per page.
TEXT = "Confluence page content. " * 5


@pytest.fixture
def confluence(tmp_config, fake_embeddings, monkeypatch):
    """Fake Confluence: tests set `confluence.pages` to the pages it should return."""

    class FakeConfluence:
        pages = [make_page("1", "Alpha", TEXT, 1), make_page("2", "Beta", TEXT, 1)]

    monkeypatch.setattr(ingest, "fetch_pages", lambda: iter(FakeConfluence.pages))
    return FakeConfluence


def test_ingest_with_nothing_selected_prints_message(tmp_config, fake_embeddings, monkeypatch, capsys):
    monkeypatch.setattr(settings, "space_keys", [])
    ingest.ingest()
    assert "No Confluence pages selected" in capsys.readouterr().out


def test_ingest_indexes_all_pages(confluence, capsys):
    ingest.ingest()

    assert indexed_page_versions(get_collection()) == {"1": 1, "2": 1}
    assert "2 added, 0 updated, 0 unchanged, 0 removed" in capsys.readouterr().out


def test_unchanged_pages_are_skipped(confluence, monkeypatch, capsys):
    ingest.ingest()
    capsys.readouterr()

    # Second run: same versions -> nothing should be re-embedded.
    monkeypatch.setattr(ingest, "add_chunks", lambda *a: pytest.fail("re-embedded unchanged page"))
    ingest.ingest()

    assert "0 added, 0 updated, 2 unchanged, 0 removed" in capsys.readouterr().out


def test_changed_page_is_reindexed_and_old_chunks_removed(confluence, capsys):
    long_text = "Sentence number one is here. " * 100  # several chunks
    confluence.pages = [make_page("1", "Alpha", long_text, 1)]
    ingest.ingest()
    assert get_collection().count() > 1

    # New version is short: exactly one chunk must remain (no stale chunks).
    confluence.pages = [make_page("1", "Alpha", TEXT, 2)]
    ingest.ingest()

    assert get_collection().count() == 1
    assert indexed_page_versions(get_collection()) == {"1": 2}
    assert "0 added, 1 updated" in capsys.readouterr().out


def test_pages_gone_from_confluence_are_removed(confluence, capsys):
    ingest.ingest()
    confluence.pages = [confluence.pages[0]]  # page 2 deleted in Confluence

    ingest.ingest()

    assert indexed_page_versions(get_collection()) == {"1": 1}
    assert "1 removed" in capsys.readouterr().out


def test_fetch_error_keeps_existing_index(confluence, monkeypatch):
    ingest.ingest()

    def failing_fetch():
        yield from []
        raise ConnectionError("Confluence unreachable")

    monkeypatch.setattr(ingest, "fetch_pages", failing_fetch)
    with pytest.raises(ConnectionError):
        ingest.ingest()

    assert indexed_page_versions(get_collection()) == {"1": 1, "2": 1}


def test_ingest_refuses_on_embedding_model_mismatch(confluence, monkeypatch):
    ingest.ingest()
    monkeypatch.setattr(settings, "embedding_model", "another-model")
    with pytest.raises(RuntimeError):
        ingest.ingest()


def test_ingest_reset_rebuilds_with_new_model(confluence, monkeypatch, capsys):
    ingest.ingest()
    monkeypatch.setattr(settings, "embedding_model", "another-model")

    ingest.ingest(reset=True)

    collection = get_collection()
    assert collection.metadata["embedding_model"] == "another-model"
    assert indexed_page_versions(collection) == {"1": 1, "2": 1}
