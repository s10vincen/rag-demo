import pytest

from rag_demo.chunking.splitter import TextChunker
from rag_demo.models import Document


def test_chunker_splits_with_overlap() -> None:
    chunker = TextChunker(chunk_size=10, chunk_overlap=2)
    chunks = chunker.split(Document(text="abcdefghijklmnopqrstuvwxyz", metadata={"source": "test.txt"}))
    assert [chunk.text for chunk in chunks] == ["abcdefghij", "ijklmnopqr", "qrstuvwxyz"]
    assert len({chunk.id for chunk in chunks}) == 3


def test_chunker_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        TextChunker(chunk_size=10, chunk_overlap=10)


def test_chunker_empty_document() -> None:
    assert TextChunker().split(Document(text="   ")) == []
