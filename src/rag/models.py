"""Shared data models passed between retrieval, fusion, and reranking stages."""

from dataclasses import dataclass

from rag.chunker import Chunk


@dataclass
class SearchResult:
    """A retrieved chunk paired with its score and the stage that produced it."""

    chunk: Chunk
    score: float
    retriever: str  # e.g. "bm25", "vector", "rrf", "rerank"
