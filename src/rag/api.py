"""FastAPI service exposing the Hybrid Search RAG pipeline."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from openai import APIConnectionError
from pydantic import BaseModel, Field

from rag.llm import MODEL
from rag.pipeline import RAGPipeline


class QueryRequest(BaseModel):
    """Request payload for POST /query."""

    question: str = Field(..., min_length=1, description="Question about the GitLab Handbook.")
    top_n: int = Field(default=4, ge=1, le=10, description="Number of reranked sources to use.")


class CitationOut(BaseModel):
    """A single source passage linked to an inline [number] citation."""

    number: int
    chunk_id: str
    source: str
    title: str
    section: str
    relevance_score: float
    excerpt: str


class QueryResponse(BaseModel):
    """Response payload containing the grounded answer and validated sources."""

    question: str
    answer: str
    cited_numbers: list[int]
    invalid_citations: list[int]
    sources: list[CitationOut]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize the RAG pipeline once on server startup unless pre-injected (e.g. tests)."""
    if not hasattr(app.state, "pipeline") or app.state.pipeline is None:
        app.state.pipeline = RAGPipeline.from_defaults()
    yield


app = FastAPI(
    title="GitLab Handbook Hybrid RAG API",
    version="0.1.0",
    description="BM25 + Pinecone Vector Search + RRF + Cohere Rerank + local Gemma with citations.",
    lifespan=lifespan,
)


def _get_pipeline(request: Request) -> RAGPipeline:
    pipeline: RAGPipeline | None = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is not initialized.")
    return pipeline


@app.get("/health")
def health(request: Request) -> dict[str, object]:
    """Return service health and active index/model metadata."""
    pipeline = _get_pipeline(request)
    return {
        "status": "ok",
        "indexed_chunks": len(pipeline.hybrid.bm25_index.chunks),
        "llm_model": MODEL,
        "rerank_model": pipeline.reranker.model,
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, request: Request) -> QueryResponse:
    """Run hybrid retrieval, reranking, and cited generation for a question."""
    pipeline = _get_pipeline(request)
    try:
        result = pipeline.ask(req.question, top_n=req.top_n, stream=False)
    except APIConnectionError:
        raise HTTPException(
            status_code=503,
            detail="Local Gemma server is not reachable. Start it with: run-gemma-local",
        ) from None

    return QueryResponse(
        question=result.question,
        answer=result.answer,
        cited_numbers=result.cited_numbers,
        invalid_citations=result.invalid_citations,
        sources=[
            CitationOut(
                number=s.number,
                chunk_id=s.chunk_id,
                source=s.source,
                title=s.title,
                section=s.section,
                relevance_score=s.relevance_score,
                excerpt=s.excerpt,
            )
            for s in result.sources
        ],
    )
