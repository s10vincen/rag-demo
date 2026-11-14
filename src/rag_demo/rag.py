from rag_demo.chunking.splitter import TextChunker
from rag_demo.embeddings.encoder import SentenceTransformerEmbedder
from rag_demo.generation.generator import OpenAICompatibleGenerator
from rag_demo.generation.prompt import build_rag_prompt
from rag_demo.ingestion.loader import DocumentLoader
from rag_demo.models import SearchResult
from rag_demo.processing.cleaner import clean_text
from rag_demo.retrieval.search import Retriever
from rag_demo.vector_store.chroma import ChromaVectorStore


class RAGPipeline:
    """Coordinates indexing and retrieval-augmented answer generation."""

    def __init__(self, loader: DocumentLoader, chunker: TextChunker,
                 embedder: SentenceTransformerEmbedder, store: ChromaVectorStore,
                 generator: OpenAICompatibleGenerator, top_k: int = 4) -> None:
        self.loader = loader
        self.chunker = chunker
        self.embedder = embedder
        self.store = store
        self.generator = generator
        self.retriever = Retriever(embedder, store, top_k)

    def index_directory(self, directory: str) -> int:
        documents = self.loader.load_directory(__import__("pathlib").Path(directory))
        chunks = []
        for document in documents:
            document.text = clean_text(document.text)
            chunks.extend(self.chunker.split(document))
        vectors = self.embedder.embed_documents([chunk.text for chunk in chunks])
        return self.store.add(chunks, vectors)

    def answer(self, question: str) -> tuple[str, list[SearchResult]]:
        results = self.retriever.retrieve(question)
        prompt = build_rag_prompt(question, results)
        return self.generator.generate(prompt), results
