# RAG Demo

A modular, beginner-friendly Retrieval-Augmented Generation (RAG) application in Python. The project separates document ingestion, text cleaning, chunking, embeddings, vector storage, retrieval, prompt construction, and answer generation so each stage can be understood and replaced independently.

## Architecture

```text
Files (TXT / PDF / DOCX / MD)
        │
        ▼
   Ingestion ──► Text cleaning ──► Chunker
                                      │
                                      ▼
                                  Embedder
                                      │
                                      ▼
                                Vector Store
                                      │
User question ──► Query Embedder ──► Retriever
                                      │
                                      ▼
                              Prompt Builder
                                      │
                                      ▼
                                LLM Generator
                                      │
                                      ▼
                         Answer + source citations
```

## Modules

- `ingestion`: load supported local documents and preserve source metadata.
- `processing`: normalize extracted text.
- `chunking`: split documents into overlapping chunks.
- `embeddings`: create vectors with a configurable Sentence Transformers model.
- `vector_store`: persist vectors locally with ChromaDB.
- `retrieval`: retrieve the most relevant chunks for a question.
- `generation`: build grounded prompts and generate answers with an OpenAI-compatible chat API.
- `rag`: orchestrate indexing and question answering.
- `api`: expose a small FastAPI interface.
- `cli`: index a folder and ask questions from the terminal.

## Requirements

- Python 3.11 or newer
- An API key for an OpenAI-compatible chat completion endpoint when using answer generation
- Internet access for first-time model download and API use

## Quick start

```bash
git clone https://github.com/s10vincen/rag-demo.git
cd rag-demo
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -e '.[dev]'
cp .env.example .env
```

Edit `.env` and set `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL` / `LLM_MODEL`). Put documents in `data/` and index them:

```bash
rag-demo index ./data
rag-demo ask "What are the main topics in these documents?"
```

Run the API:

```bash
uvicorn rag_demo.api:app --reload
```

Then open `http://127.0.0.1:8000/docs`.

## API

- `POST /ingest` — index files from the configured data directory.
- `POST /ask` — ask a question and receive an answer with source metadata.
- `GET /health` — basic health check.

## Configuration

See `.env.example`. The default embedding model is `sentence-transformers/all-MiniLM-L6-v2`; the default vector database is local ChromaDB under `./storage/chroma`. The generator uses an OpenAI-compatible endpoint. No API key is required for ingestion, embedding, or retrieval; the key is needed only for LLM answer generation.

## Tests

```bash
pytest
```

Tests use a deterministic fake embedder and fake generator so the core pipeline can be tested without downloading a model or spending API credits.

## Notes

This is a learning/demo baseline, not a production deployment. Before production use, add authentication, authorization, document-level access controls, malware scanning, upload limits, observability, evaluation datasets, prompt-injection defenses, backup/restore, and deployment secrets management. Never commit `.env` or API keys.

## License

MIT. See `LICENSE`.