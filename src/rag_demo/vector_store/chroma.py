from pathlib import Path

import chromadb

from rag_demo.models import Chunk, SearchResult


class ChromaVectorStore:
    """Persistent local vector store backed by ChromaDB."""

    def __init__(self, path: Path, collection_name: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("Each chunk must have exactly one embedding")
        if not chunks:
            return 0
        self.collection.upsert(
            ids=[chunk.id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[chunk.metadata for chunk in chunks],
            embeddings=vectors,
        )
        return len(chunks)

    def search(self, vector: list[float], top_k: int = 4) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        result = self.collection.query(query_embeddings=[vector], n_results=top_k)
        ids = (result.get("ids") or [[]])[0]
        texts = (result.get("documents") or [[]])[0]
        metadata = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        return [
            SearchResult(
                chunk=Chunk(id=ids[i], text=texts[i] or "", metadata=metadata[i] or {}),
                distance=float(distances[i]) if distances else 0.0,
            )
            for i in range(len(ids))
        ]
