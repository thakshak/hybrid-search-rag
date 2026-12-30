"""4-stage retrieval benchmark comparing BM25, Vector, Hybrid RRF, and Hybrid + Rerank."""

from dataclasses import dataclass

from rag.bm25 import BM25Index
from rag.chunker import load_and_chunk_handbook
from rag.hybrid import reciprocal_rank_fusion
from rag.models import SearchResult
from rag.reranker import CohereReranker
from rag.vector_store import PineconeVectorStore


@dataclass
class EvalCase:
    """A test query paired with the handbook chunk IDs that answer it."""

    label: str
    query: str
    relevant_ids: set[str]


EVAL_CASES = [
    EvalCase(
        label="Exact (multi-chunk)",
        query="What is the max duration and project limit for Code Purple?",
        relevant_ids={
            "engineering/workflow/strategic-priority-codes.md#000",
            "engineering/workflow/strategic-priority-codes.md#005",
            "engineering/workflow/strategic-priority-codes.md#020",
        },
    ),
    EvalCase(
        label="Exact acronym",
        query="Is IACV public or internal under confidentiality levels?",
        relevant_ids={"communication/confidentiality-levels.md#003"},
    ),
    EvalCase(
        label="Paraphrased",
        query=(
            "My new teammate feels isolated working remotely — should we schedule "
            "live video calls instead of written threads?"
        ),
        relevant_ids={
            "communication/sync-vs-async-culture.md#003",
            "communication/sync-vs-async-culture.md#007",
        },
    ),
    EvalCase(
        label="Policy lookup",
        query="Who has the authority to declare a Strategic Priority Code?",
        relevant_ids={"engineering/workflow/strategic-priority-codes.md#003"},
    ),
    EvalCase(
        label="Paraphrased workflow",
        query=(
            "What should an engineer do with their open merge request reviews "
            "before going on vacation?"
        ),
        relevant_ids={"engineering/workflow/code-review.md#005"},
    ),
    EvalCase(
        label="Acronym & role",
        query="What is a DRI and what are their responsibilities?",
        relevant_ids={
            "people-group/directly-responsible-individuals.md#000",
            "people-group/directly-responsible-individuals.md#003",
        },
    ),
]


def _first_relevant_rank(results: list[SearchResult], relevant_ids: set[str]) -> int | None:
    for rank, hit in enumerate(results, start=1):
        if hit.chunk.chunk_id in relevant_ids:
            return rank
    return None


def _recall_at_k(results: list[SearchResult], relevant_ids: set[str], k: int) -> float:
    retrieved = {hit.chunk.chunk_id for hit in results[:k]}
    return len(retrieved & relevant_ids) / len(relevant_ids)


def run_eval() -> None:
    """Evaluate all 4 retrieval stages once per query (6 embed + 6 rerank calls total)."""
    chunks = load_and_chunk_handbook()
    bm25_index = BM25Index(chunks)
    try:
        vector_store = PineconeVectorStore()
        reranker = CohereReranker()
    except RuntimeError as exc:
        print(f"Setup needed: {exc}")
        raise SystemExit(1) from None

    stages = ["BM25", "Vector", "Hybrid RRF", "Hybrid + Rerank"]
    metrics: dict[str, dict[str, list[float]]] = {
        stage: {"hit1": [], "hit3": [], "recall5": [], "mrr5": []}
        for stage in stages
    }
    per_case_ranks: list[tuple[str, dict[str, str]]] = []

    print(f"Running 4-stage retrieval eval across {len(EVAL_CASES)} queries...\n")

    for case in EVAL_CASES:
        bm25_20 = bm25_index.search(case.query, top_k=20)
        vec_20 = vector_store.search(case.query, top_k=20)
        rrf_30 = reciprocal_rank_fusion([bm25_20, vec_20], k=60, top_k=30)
        reranked_5 = reranker.rerank(case.query, rrf_30, top_n=5)

        stage_outputs = {
            "BM25": bm25_20[:5],
            "Vector": vec_20[:5],
            "Hybrid RRF": rrf_30[:5],
            "Hybrid + Rerank": reranked_5,
        }

        rank_row: dict[str, str] = {}
        for stage in stages:
            results = stage_outputs[stage]
            first_rank = _first_relevant_rank(results, case.relevant_ids)
            rank_row[stage] = f"#{first_rank}" if first_rank is not None else "miss"

            metrics[stage]["hit1"].append(1.0 if first_rank == 1 else 0.0)
            metrics[stage]["hit3"].append(
                1.0 if first_rank is not None and first_rank <= 3 else 0.0
            )
            metrics[stage]["recall5"].append(_recall_at_k(results, case.relevant_ids, k=5))
            metrics[stage]["mrr5"].append(
                (1.0 / first_rank) if first_rank is not None else 0.0
            )

        per_case_ranks.append((case.label, rank_row))

    # Print summary metrics table.
    print("=== Retrieval Metrics (k=5, n=6 queries) ===")
    print(f"{'Stage':<18} {'Hit@1':>8} {'Hit@3':>8} {'Recall@5':>10} {'MRR@5':>8}")
    print("-" * 56)
    for stage in stages:
        m = metrics[stage]
        n = len(EVAL_CASES)
        hit1 = sum(m["hit1"]) / n
        hit3 = sum(m["hit3"]) / n
        recall5 = sum(m["recall5"]) / n
        mrr5 = sum(m["mrr5"]) / n
        print(f"{stage:<18} {hit1:>7.1%} {hit3:>7.1%} {recall5:>9.1%} {mrr5:>8.3f}")

    # Print per-query first relevant rank breakdown.
    print("\n=== First Relevant Chunk Rank per Query ===")
    print(f"{'Query':<22} {'BM25':>8} {'Vector':>8} {'RRF':>8} {'Rerank':>8}")
    print("-" * 58)
    for label, row in per_case_ranks:
        print(
            f"{label:<22} {row['BM25']:>8} {row['Vector']:>8} "
            f"{row['Hybrid RRF']:>8} {row['Hybrid + Rerank']:>8}"
        )


if __name__ == "__main__":
    run_eval()
