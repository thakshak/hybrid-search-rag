"""Hybrid retrieval combining BM25 and Pinecone vector search via Reciprocal Rank Fusion."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from rag.bm25 import BM25Index
from rag.chunker import Chunk, load_and_chunk_handbook
from rag.models import SearchResult
from rag.vector_store import PineconeVectorStore


def reciprocal_rank_fusion(
    ranked_lists: list[list[SearchResult]],
    k: int = 60,
    top_k: int = 10,
) -> list[SearchResult]:
    """Merge multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    Score(d) = sum(1 / (k + rank_i(d))) across all lists where d appears (1-indexed ranks).
    """
    scores: dict[str, float] = defaultdict(float)
    chunk_by_id: dict[str, Chunk] = {}

    for results in ranked_lists:
        seen: set[str] = set()
        for rank, result in enumerate(results, start=1):
            cid = result.chunk.chunk_id
            if cid in seen:
                continue
            seen.add(cid)
            chunk_by_id[cid] = result.chunk
            scores[cid] += 1.0 / (k + rank)

    ranked_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))[:top_k]
    return [
        SearchResult(
            chunk=chunk_by_id[cid],
            score=scores[cid],
            retriever="rrf",
        )
        for cid in ranked_ids
    ]


class HybridRetriever:
    """Runs BM25 and Pinecone vector search in parallel and fuses results with RRF."""

    def __init__(
        self,
        bm25_index: BM25Index,
        vector_store: PineconeVectorStore,
        rrf_k: int = 60,
    ) -> None:
        self.bm25_index = bm25_index
        self.vector_store = vector_store
        self.rrf_k = rrf_k

    def search_with_breakdown(
        self,
        query: str,
        top_k: int = 10,
        candidate_k: int = 20,
    ) -> tuple[list[SearchResult], dict[str, dict[str, int]]]:
        """Return fused results along with each chunk's 1-indexed source ranks."""
        with ThreadPoolExecutor(max_workers=2) as pool:
            bm25_future = pool.submit(self.bm25_index.search, query, candidate_k)
            vector_future = pool.submit(self.vector_store.search, query, candidate_k)
            bm25_hits = bm25_future.result()
            vector_hits = vector_future.result()

        ranks_by_id: dict[str, dict[str, int]] = defaultdict(dict)
        for rank, hit in enumerate(bm25_hits, start=1):
            ranks_by_id[hit.chunk.chunk_id].setdefault("bm25", rank)
        for rank, hit in enumerate(vector_hits, start=1):
            ranks_by_id[hit.chunk.chunk_id].setdefault("vector", rank)

        fused = reciprocal_rank_fusion(
            [bm25_hits, vector_hits],
            k=self.rrf_k,
            top_k=top_k,
        )
        return fused, dict(ranks_by_id)

    def search(
        self,
        query: str,
        top_k: int = 10,
        candidate_k: int = 20,
    ) -> list[SearchResult]:
        """Run hybrid retrieval and return the top_k fused results."""
        fused, _ = self.search_with_breakdown(
            query,
            top_k=top_k,
            candidate_k=candidate_k,
        )
        return fused


def _format_ranks(ranks: dict[str, int]) -> str:
    bm25_rank = f"#{ranks['bm25']}" if "bm25" in ranks else "—"
    vec_rank = f"#{ranks['vector']}" if "vector" in ranks else "—"
    return f"bm25={bm25_rank}, vec={vec_rank}"


if __name__ == "__main__":
    chunks = load_and_chunk_handbook()
    bm25_index = BM25Index(chunks)
    try:
        vector_store = PineconeVectorStore()
    except RuntimeError as exc:
        print(f"Setup needed: {exc}")
        raise SystemExit(1) from None

    retriever = HybridRetriever(bm25_index, vector_store, rrf_k=60)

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
        hits, ranks_by_id = retriever.search_with_breakdown(
            query,
            top_k=5,
            candidate_k=20,
        )
        for rank, hit in enumerate(hits, start=1):
            provenance = _format_ranks(ranks_by_id.get(hit.chunk.chunk_id, {}))
            preview = hit.chunk.text[:130].replace("\n", " ")
            if len(hit.chunk.text) > 130:
                preview += "..."
            print(
                f"  {rank}. rrf={hit.score:.4f} ({provenance})  "
                f"[{hit.chunk.chunk_id}]"
            )
            print(f"     section: {hit.chunk.section}")
            print(f"     preview: {preview}")
        print()
