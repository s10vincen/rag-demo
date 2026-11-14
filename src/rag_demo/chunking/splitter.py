import hashlib

from rag_demo.models import Chunk, Document


class TextChunker:
    """Split text into overlapping character windows with stable IDs."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, document: Document) -> list[Chunk]:
        text = document.text.strip()
        if not text:
            return []
        step = self.chunk_size - self.chunk_overlap
        chunks: list[Chunk] = []
        for index, start in enumerate(range(0, len(text), step)):
            content = text[start : start + self.chunk_size].strip()
            if not content:
                continue
            digest = hashlib.sha1(
                f"{document.metadata.get('source', '')}:{index}:{content}".encode("utf-8")
            ).hexdigest()[:16]
            chunks.append(Chunk(id=digest, text=content, metadata={**document.metadata, "chunk": str(index)}))
            if start + self.chunk_size >= len(text):
                break
        return chunks
