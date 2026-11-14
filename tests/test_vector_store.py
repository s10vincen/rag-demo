from rag_demo.models import Chunk
from rag_demo.vector_store.chroma import ChromaVectorStore


def test_vector_store_add_and_search(tmp_path) -> None:
    store = ChromaVectorStore(tmp_path / "chroma", "test_collection")
    chunks = [Chunk(id="a", text="alpha document", metadata={"filename": "a.txt"}),
              Chunk(id="b", text="beta document", metadata={"filename": "b.txt"})]
    store.add(chunks, [[1.0, 0.0], [0.0, 1.0]])
    results = store.search([0.98, 0.02], top_k=1)
    assert len(results) == 1
    assert results[0].chunk.id == "a"


def test_vector_store_rejects_vector_count_mismatch(tmp_path) -> None:
    store = ChromaVectorStore(tmp_path / "chroma", "test_collection")
    try:
        store.add([Chunk(id="a", text="alpha", metadata={})], [])
    except ValueError as exc:
        assert "exactly one embedding" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
