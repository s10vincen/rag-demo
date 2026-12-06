from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from rag_demo.mcp_server import build_mcp_asgi_app, lifespan
from rag_demo.services import build_pipeline

app = FastAPI(title="RAG Demo API", version="0.1.0",
              description="Modular retrieval-augmented generation demo", lifespan=lifespan)

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)

class AskResponse(BaseModel):
    answer: str
    sources: list[dict[str, str | float]]

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

@app.post("/ingest")
def ingest() -> dict[str, int]:
    try:
        return {"indexed_chunks": build_pipeline().index_directory("./data")}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    try:
        answer, results = build_pipeline().answer(request.question)
        sources = [{"filename": str(r.chunk.metadata.get("filename", "unknown")),
                    "distance": r.distance} for r in results]
        return AskResponse(answer=answer, sources=sources)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

# Mount last so the MCP catch-all cannot shadow REST routes.
app.mount("/", build_mcp_asgi_app())
