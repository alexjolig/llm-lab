"""Tests for ingest.py: indexing every PDF in the data folder."""

import pytest

from config import settings
import ingest
from rag.chunking import Chunk
from rag.vector_store import get_collection


@pytest.fixture
def fake_pdfs(tmp_config, fake_embeddings, monkeypatch):
    """Create two placeholder PDF files and fake their chunking (no real PDF parsing)."""
    (tmp_config.data_dir / "a.pdf").write_bytes(b"%PDF-fake")
    (tmp_config.data_dir / "b.pdf").write_bytes(b"%PDF-fake")
    (tmp_config.data_dir / "notes.txt").write_text("ignored, not a pdf")

    def fake_chunk_pdf(path, chunk_size, overlap):
        return [
            Chunk(text=f"{path.name} text {i}", source=path.name, page=i + 1, chunk_index=0)
            for i in range(2)
        ]

    monkeypatch.setattr(ingest, "chunk_pdf", fake_chunk_pdf)


def test_ingest_with_no_pdfs_prints_message(tmp_config, fake_embeddings, capsys):
    ingest.ingest()
    assert "No PDFs found" in capsys.readouterr().out


def test_ingest_indexes_all_pdfs(fake_pdfs, capsys):
    ingest.ingest()

    collection = get_collection()
    sources = {m["source"] for m in collection.get(include=["metadatas"])["metadatas"]}
    assert collection.count() == 4  # 2 PDFs x 2 chunks; .txt ignored
    assert sources == {"a.pdf", "b.pdf"}
    assert "has 4 chunks" in capsys.readouterr().out


def test_reingest_replaces_stale_chunks(fake_pdfs, monkeypatch):
    ingest.ingest()
    # The PDF "changed" and now produces only one chunk: the old extra chunk must disappear.
    monkeypatch.setattr(
        ingest, "chunk_pdf",
        lambda path, cs, ov: [Chunk(text="new", source=path.name, page=1, chunk_index=0)],
    )
    ingest.ingest()
    assert get_collection().count() == 2


def test_ingest_refuses_on_embedding_model_mismatch(fake_pdfs, monkeypatch):
    ingest.ingest()
    monkeypatch.setattr(settings, "embedding_model", "another-model")
    with pytest.raises(RuntimeError):
        ingest.ingest()


def test_ingest_reset_rebuilds_with_new_model(fake_pdfs, monkeypatch):
    ingest.ingest()
    monkeypatch.setattr(settings, "embedding_model", "another-model")

    ingest.ingest(reset=True)

    collection = get_collection()
    assert collection.metadata["embedding_model"] == "another-model"
    assert collection.count() == 4
