from rag_demo.processing.cleaner import clean_text


def test_clean_text_normalizes_whitespace() -> None:
    assert clean_text("  hello   world\n\n\nagain  ") == "hello world\n\nagain"


def test_clean_text_removes_null_bytes() -> None:
    assert clean_text("a\x00b") == "a b"
