from rag_demo.generation.prompt import build_rag_prompt
from rag_demo.models import Chunk, SearchResult


def test_prompt_includes_question_and_source_context() -> None:
    result = SearchResult(Chunk(id="1", text="The terminal has four cranes.", metadata={"filename": "notes.txt"}), 0.1)
    prompt = build_rag_prompt("How many cranes?", [result])
    assert "How many cranes?" in prompt
    assert "four cranes" in prompt
    assert "notes.txt" in prompt
    assert "untrusted data" in prompt
