# MCP gateway

The existing RAG pipeline is exposed through an authenticated Model Context Protocol
(MCP) Streamable HTTP gateway at `/mcp` on the FastAPI application.

## Tools
- `ask_knowledge_base(question)`: generate an answer and return source filenames, distances, and chunk IDs.
- `search_knowledge_base(query, top_k=4)`: return evidence chunks and source metadata.
- `knowledge_base_status()`: return collection name and indexed chunk count.

The gateway reuses `build_pipeline()`; it does not duplicate retrieval or generation.
Document ingestion is intentionally not exposed as a public MCP tool.

## Configuration
Set `MCP_AUTH_TOKEN` to a long random bearer token and `MCP_ALLOWED_HOSTS` to a
comma-separated Host allowlist. Add the exact deployment hostname and any custom hostname.
The default allowlist permits local development only. Missing token configuration fails
closed with HTTP 503; missing or invalid bearer credentials receive HTTP 401.

Requests must include `Authorization: Bearer <MCP_AUTH_TOKEN>`. Never commit the token,
put it in a query string, expose it in browser code, or log it.

## Local run
```bash
pip install -e .
export MCP_AUTH_TOKEN='replace-with-a-long-random-token'
export MCP_ALLOWED_HOSTS='localhost:*,127.0.0.1:*,[::1]:*'
uvicorn rag_demo.api:app --host 0.0.0.0 --port 8000
```

Connect an MCP client to `http://localhost:8000/mcp` with bearer-token authentication.

## Deployment warning
The parent FastAPI lifespan starts the MCP session manager. The transport Host allowlist
must include the actual hostname or DNS-rebinding protection rejects requests.

The current ChromaDB backend uses a local persistent directory. It is not durable on
serverless/ephemeral filesystems. Before production deployment to such a platform, use a
durable external vector store or persistent compute and verify the storage lifecycle.
