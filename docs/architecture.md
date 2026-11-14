# Architecture and data flow

The application uses explicit adapters and small modules so the components can be swapped without rewriting the orchestration layer.

1. **Ingestion** extracts text from TXT, Markdown, PDF, and DOCX files and attaches a source path and filename.
2. **Processing** normalizes Unicode and whitespace while preserving paragraph boundaries.
3. **Chunking** splits the cleaned text into overlapping windows. Each chunk receives a deterministic ID derived from source, position, and content.
4. **Embeddings** maps chunk text and user questions into the same vector space using Sentence Transformers.
5. **Vector storage** persists embeddings, text, and metadata in a local ChromaDB collection.
6. **Retrieval** embeds the question and asks Chroma for the nearest chunks using cosine distance.
7. **Prompt construction** inserts the retrieved text and asks the model to answer only from supplied context. Retrieved text is explicitly treated as untrusted.
8. **Generation** calls an OpenAI-compatible chat completions endpoint.
9. **Orchestration** joins the steps for indexing and question answering; CLI and API call the same pipeline.

## Extension points

- Add web pages or cloud object storage as ingestion adapters.
- Add token-aware or semantic chunkers in place of the character splitter.
- Implement another embedding provider behind `embed_documents` and `embed_query`.
- Implement PostgreSQL/pgvector, Qdrant, or FAISS behind the vector-store interface.
- Add reranking between retrieval and prompt construction.
- Add evaluation, tracing, ingestion queues, document deduplication, and access-control filters before production deployment.
