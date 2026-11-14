from rag_demo.config import get_settings
from rag_demo.embeddings.encoder import SentenceTransformerEmbedder
from rag_demo.generation.generator import OpenAICompatibleGenerator
from rag_demo.ingestion.loader import DocumentLoader
from rag_demo.chunking.splitter import TextChunker
from rag_demo.rag import RAGPipeline
from rag_demo.vector_store.chroma import ChromaVectorStore


def build_pipeline() -> RAGPipeline:
    settings = get_settings()
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    store = ChromaVectorStore(settings.chroma_path, settings.collection_name)
    generator = OpenAICompatibleGenerator(
        api_key=settings.openai_api_key,
        model=settings.llm_model,
        base_url=settings.openai_base_url,
    )
    return RAGPipeline(
        loader=DocumentLoader(),
        chunker=TextChunker(settings.chunk_size, settings.chunk_overlap),
        embedder=embedder,
        store=store,
        generator=generator,
        top_k=settings.top_k,
    )
