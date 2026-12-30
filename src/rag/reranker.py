"""Cohere cross-encoder reranker for refining hybrid retrieval candidates."""

import os

import cohere
from dotenv import load_dotenv

from rag.bm25 import BM25Index
from rag.chunker import load_and_chunk_handbook
from rag.hybrid import HybridRetriever
from rag.models import SearchResult
from rag.vector_store import PineconeVectorStore

load_dotenv()

COHERE_RERANK_MODEL = os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5")


class CohereReranker:
    """Reranks retrieved candidate chunks jointly against the query using Cohere."""

    def __init__(self, model: str = COHERE_RERANK_MODEL) -> None:
        cohere_key = os.getenv("COHERE_API_KEY")
        if not cohere_key or cohere_key.startswith("your-"):
            raise RuntimeError(
                "Missing required environment variable: COHERE_API_KEY.\n"
                "Copy .env.example to .env and add your Cohere API key."
            )
        self.model = model
        self._co = cohere.ClientV2(api_key=cohere_key)

    def rerank(
        self,
        query: str,
        candidates: list[SearchResult],
        top_n: int = 5,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        """Score (query, chunk) pairs together and return the top_n highest-scoring chunks."""
        if not candidates:
            return []

        response = self._co.rerank(
            model=self.model,
            query=query,
            documents=[c.chunk.enriched_text for c in candidates],
            top_n=min(top_n, len(candidates)),
        )

        reranked: list[SearchResult] = []
        for item in response.results:
            score = float(item.relevance_score)
            if score < min_score:
                continue
            reranked.append(
                SearchResult(
                    chunk=candidates[item.index].chunk,
                    score=score,
                    retriever="rerank",
                )
            )
        return reranked


def _format_provenance(
    rrf_rank: int | None,
    ranks: dict[str, int],
) -> str:
    rrf_str = f"#{rrf_rank}" if rrf_rank is not None else "—"
    bm25_str = f"#{ranks['bm25']}" if "bm25" in ranks else "—"
    vec_str = f"#{ranks['vector']}" if "vector" in ranks else "—"
    return f"rrf={rrf_str}, bm25={bm25_str}, vec={vec_str}"


if __name__ == "__main__":
    chunks = load_and_chunk_handbook()
    bm25_index = BM25Index(chunks)
    try:
        vector_store = PineconeVectorStore()
        reranker = CohereReranker()
    except RuntimeError as exc:
        print(f"Setup needed: {exc}")
        raise SystemExit(1) from None

    hybrid = HybridRetriever(bm25_index, vector_store, rrf_k=60)
    print(f"Reranking top-30 RRF candidates using Cohere '{reranker.model}'.\n")

    test_queries = [
        ("Exact term", "What is the max duration and project limit for Code Purple?"),
        ("Exact acronym", "Is IACV public or internal under confidentiality levels?"),
        (
            "Paraphrased",
            "My new teammate feels isolated working remotely — should we schedule live video calls instead of written threads?",
        ),
        (
            "Synonym",
            "How many vacation days am I allowed if I feel burned out?",
        ),
    ]

    for label, query in test_queries:
        print(f"=== [{label}] {query} ===")
        # Keep top 30 RRF candidates so single-retriever stars survive into reranking.
        candidates, ranks_by_id = hybrid.search_with_breakdown(
            query,
            top_k=30,
            candidate_k=20,
        )
        rrf_rank_by_id = {
            hit.chunk.chunk_id: rank for rank, hit in enumerate(candidates, start=1)
        }
        reranked = reranker.rerank(query, candidates, top_n=4)

        for rank, hit in enumerate(reranked, start=1):
            cid = hit.chunk.chunk_id
            provenance = _format_provenance(
                rrf_rank_by_id.get(cid),
                ranks_by_id.get(cid, {}),
            )
            preview = hit.chunk.text[:130].replace("\n", " ")
            if len(hit.chunk.text) > 130:
                preview += "..."
            print(f"  {rank}. rerank={hit.score:.4f} ({provenance})  [{cid}]")
            print(f"     section: {hit.chunk.section}")
            print(f"     preview: {preview}")
        print()
