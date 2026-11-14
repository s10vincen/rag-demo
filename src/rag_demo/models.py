from dataclasses import dataclass, field


@dataclass(slots=True)
class Document:
    """Raw extracted document text and its source metadata."""

    text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class Chunk:
    """A text chunk that can be embedded and retrieved."""

    id: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class SearchResult:
    """A retrieved chunk and its distance score."""

    chunk: Chunk
    distance: float
