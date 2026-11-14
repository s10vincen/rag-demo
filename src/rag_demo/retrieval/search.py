from rag_demo.embeddings.encoder import SentenceTransformerEmbedder
from rag_demo.models import SearchResult
from rag_demo.vector_store.chroma import ChromaVectorStore


class Retriever:
    """Embed a question and retrieve its nearest document chunks."""

    def __init__(self, embedder: SentenceTransformerEmbedder, store: ChromaVectorStore, top_k: int = 4) -> None:
        self.embedder = embedder
        self.store = store
        self.top_k = top_k

    def retrieve(self, question: str) -> list[SearchResult]:
        if not question.strip():
            raise ValueError("Question cannot be empty")
        return self.store.search(self.embedder.embed_query(question), self.top_k)
