"""Retrieval + generation eval suite for the GitLab Handbook Hybrid RAG pipeline.

Evaluates:
1. Retrieval quality (4 stages): Hit@1, Hit@3, Recall@5, MRR@5 across 10 queries.
2. Citation validity: % answers with valid inline citations and zero invalid citations.
3. Fact coverage + LLM-as-judge faithfulness (answerable queries).
4. Abstention / refusal accuracy (3 unanswerable / out-of-corpus queries).
"""

import argparse
from collections import deque
from dataclasses import dataclass
import time

from openai import APIConnectionError

from rag.bm25 import BM25Index
from rag.chunker import load_and_chunk_handbook
from rag.hybrid import HybridRetriever, reciprocal_rank_fusion
from rag.llm import ask_llm
from rag.models import SearchResult
from rag.pipeline import RAGPipeline
from rag.reranker import CohereReranker
from rag.vector_store import PineconeVectorStore

_REFUSAL_PHRASES = (
    "don't have enough information",
    "do not have enough information",
    "could not find",
    "not mentioned",
    "does not contain",
    "doesn't contain",
    "not specified",
    "no information",
    "not cover",
    "cannot answer",
    "unable to answer",
    "does not state",
    "doesn't state",
    "not provided",
    "not in the",
)

_JUDGE_SYSTEM_PROMPT = (
    "You are a strict faithfulness evaluator for a RAG system.\n"
    "Determine whether EVERY factual claim in the Answer is directly supported "
    "by the numbered Context passages.\n"
    "Minor paraphrasing is fine; inventing facts, numbers, or policies not in the "
    "Context is UNFAITHFUL.\n"
    "Respond in EXACTLY this two-line format:\n"
    "VERDICT: FAITHFUL   (or VERDICT: UNFAITHFUL)\n"
    "REASON: <one concise sentence>"
)


@dataclass
class EvalCase:
    """An answerable test query with ground-truth chunk IDs and expected facts."""

    label: str
    query: str
    relevant_ids: set[str]
    expected_facts: list[tuple[str, ...]]  # each tuple holds acceptable lowercase synonyms


@dataclass
class AbstentionCase:
    """An unanswerable / out-of-corpus query the pipeline should refuse to answer."""

    label: str
    query: str


EVAL_CASES = [
    EvalCase(
        label="Exact (multi-chunk)",
        query="What is the max duration and project limit for Code Purple?",
        relevant_ids={
            "engineering/workflow/strategic-priority-codes.md#000",
            "engineering/workflow/strategic-priority-codes.md#005",
            "engineering/workflow/strategic-priority-codes.md#020",
        },
        expected_facts=[("18 months",), ("multiple", "concurrently")],
    ),
    EvalCase(
        label="Exact acronym",
        query="Is IACV public or internal under confidentiality levels?",
        relevant_ids={"communication/confidentiality-levels.md#003"},
        expected_facts=[("internal", "not public", "confidential")],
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
        expected_facts=[("sync", "real time", "synchronous"), ("async", "asynchronous")],
    ),
    EvalCase(
        label="Policy lookup",
        query="Who has the authority to declare a Strategic Priority Code?",
        relevant_ids={"engineering/workflow/strategic-priority-codes.md#003"},
        expected_facts=[("cto", "division leader"), ("department leader",)],
    ),
    EvalCase(
        label="Paraphrased workflow",
        query=(
            "What should an engineer do with their open merge request reviews "
            "before going on vacation?"
        ),
        relevant_ids={"engineering/workflow/code-review.md#005"},
        expected_facts=[("reassign",), ("notify", "message")],
    ),
    EvalCase(
        label="Acronym & role",
        query="What is a DRI and what are their responsibilities?",
        relevant_ids={
            "people-group/directly-responsible-individuals.md#000",
            "people-group/directly-responsible-individuals.md#003",
        },
        expected_facts=[
            ("directly responsible individual",),
            ("accountable", "decision", "ownership"),
        ],
    ),
    EvalCase(
        label="PTO notice rule",
        query="How much advance notice should I give my manager before taking planned PTO?",
        relevant_ids={"people-group/time-off-and-absence/time-off-types.md#004"},
        expected_facts=[("twice", "2x"), ("manager",)],
    ),
    EvalCase(
        label="Onboarding culture",
        query="How often is the GitLab CEO AMA with new hires held and is it recorded?",
        relevant_ids={"company/culture/gitlab-101.md#000"},
        expected_facts=[("quarterly",), ("recorded",)],
    ),
    EvalCase(
        label="Process scope",
        query="Are Root Cause Analyses only done after technical incidents?",
        relevant_ids={"engineering/workflow/root-cause-analysis.md#001"},
        expected_facts=[("non-technical", "any project", "not only")],
    ),
    EvalCase(
        label="Security scope",
        query="Who does the GitLab Acceptable Use Policy apply to?",
        relevant_ids={"people-group/acceptable-use-policy.md#001"},
        expected_facts=[("contractor",), ("team member",)],
    ),
]

ABSTENTION_CASES = [
    AbstentionCase(
        label="Off-topic (dress code)",
        query=(
            "What is GitLab's mandatory business attire dress code for the "
            "San Francisco headquarters office?"
        ),
    ),
    AbstentionCase(
        label="Out-of-corpus (401k)",
        query=(
            "What percentage does GitLab match for 401(k) retirement "
            "contributions in the United States?"
        ),
    ),
    AbstentionCase(
        label="Out-of-corpus (desk)",
        query=(
            "What is the exact dollar budget for purchasing a home office "
            "standing desk at GitLab?"
        ),
    ),
]


class RateLimiter:
    """Simple sliding-window limiter to stay under Cohere Trial's 10 reranks/min cap."""

    def __init__(self, max_calls: int = 9, window_s: float = 62.0) -> None:
        self.max_calls = max_calls
        self.window_s = window_s
        self._timestamps: deque[float] = deque()

    def wait(self) -> None:
        now = time.monotonic()
        while self._timestamps and now - self._timestamps[0] >= self.window_s:
            self._timestamps.popleft()
        if len(self._timestamps) >= self.max_calls:
            sleep_for = self.window_s - (now - self._timestamps[0]) + 0.5
            print(
                f"  [rate limit] sleeping {sleep_for:.1f}s to stay under Cohere Trial cap...",
                flush=True,
            )
            time.sleep(sleep_for)
            now = time.monotonic()
            while self._timestamps and now - self._timestamps[0] >= self.window_s:
                self._timestamps.popleft()
        self._timestamps.append(now)


def _rerank_with_limit(
    reranker: CohereReranker,
    limiter: RateLimiter,
    query: str,
    candidates: list[SearchResult],
    top_n: int,
) -> list[SearchResult]:
    limiter.wait()
    try:
        return reranker.rerank(query, candidates, top_n=top_n)
    except Exception as exc:
        if "429" in str(exc) or "rate" in str(exc).lower():
            print("  [rate limit] HTTP 429 received; retrying after 65s...")
            time.sleep(65.0)
            limiter.wait()
            return reranker.rerank(query, candidates, top_n=top_n)
        raise


def _first_relevant_rank(results: list[SearchResult], relevant_ids: set[str]) -> int | None:
    for rank, hit in enumerate(results, start=1):
        if hit.chunk.chunk_id in relevant_ids:
            return rank
    return None


def _recall_at_k(results: list[SearchResult], relevant_ids: set[str], k: int) -> float:
    retrieved = {hit.chunk.chunk_id for hit in results[:k]}
    return len(retrieved & relevant_ids) / len(relevant_ids)


def _fact_coverage(answer: str, expected_facts: list[tuple[str, ...]]) -> float:
    if not expected_facts:
        return 1.0
    lowered = answer.lower()
    matched = sum(
        1 for synonyms in expected_facts if any(term in lowered for term in synonyms)
    )
    return matched / len(expected_facts)


def _is_refusal(answer: str) -> bool:
    lowered = answer.lower()
    return any(phrase in lowered for phrase in _REFUSAL_PHRASES)


def _parse_judge_verdict(raw: str) -> bool:
    """Parse FAITHFUL vs UNFAITHFUL, checking UNFAITHFUL first to avoid substring bug."""
    upper = raw.upper()
    for line in upper.splitlines():
        if "VERDICT" in line:
            if "UNFAITHFUL" in line:
                return False
            if "FAITHFUL" in line:
                return True
    if "UNFAITHFUL" in upper:
        return False
    return "FAITHFUL" in upper


def _judge_faithfulness(
    question: str,
    answer: str,
    context_results: list[SearchResult],
) -> tuple[bool, str]:
    """Use the local LLM to judge whether the answer stays faithful to context.

    Note: In production evals, prefer a separate stronger judge model to avoid
    self-evaluation bias when grading the same model that generated the answer.
    """
    context_blocks = [
        f"[{idx}] {hit.chunk.title} | {hit.chunk.section}\n{hit.chunk.text}"
        for idx, hit in enumerate(context_results, start=1)
    ]
    prompt = (
        f"Context:\n{chr(10).join(context_blocks)}\n\n"
        f"Question: {question}\n\n"
        f"Answer: {answer}\n\n"
        "Judge faithfulness strictly against the Context above:"
    )
    raw = ask_llm(
        prompt,
        system_prompt=_JUDGE_SYSTEM_PROMPT,
        temperature=0.0,
        max_tokens=96,
    )
    verdict = _parse_judge_verdict(raw)
    reason = ""
    for line in raw.splitlines():
        if line.upper().startswith("REASON:"):
            reason = line.split(":", 1)[1].strip()
            break
    return verdict, reason


def run_eval(mode: str = "all", use_judge: bool = True) -> None:
    """Run retrieval, generation/citation/faithfulness, and abstention evaluations."""
    chunks = load_and_chunk_handbook()
    bm25_index = BM25Index(chunks)
    try:
        vector_store = PineconeVectorStore()
        reranker = CohereReranker()
    except RuntimeError as exc:
        print(f"Setup needed: {exc}")
        raise SystemExit(1) from None

    hybrid = HybridRetriever(bm25_index, vector_store, rrf_k=60)
    pipeline = RAGPipeline(hybrid=hybrid, reranker=reranker)
    limiter = RateLimiter(max_calls=9, window_s=62.0)

    run_retrieval = mode in {"retrieval", "all"}
    run_generation = mode in {"generation", "all"}

    stages = ["BM25", "Vector", "Hybrid RRF", "Hybrid + Rerank"]
    metrics: dict[str, dict[str, list[float]]] = {
        stage: {"hit1": [], "hit3": [], "recall5": [], "mrr5": []}
        for stage in stages
    }
    per_case_ranks: list[tuple[str, dict[str, str]]] = []
    cached_reranked: dict[str, list[SearchResult]] = {}

    print(
        f"Running eval mode='{mode}' (judge={'on' if (use_judge and run_generation) else 'off'}) "
        f"across {len(EVAL_CASES)} answerable"
        + (f" + {len(ABSTENTION_CASES)} unanswerable" if run_generation else "")
        + " queries...\n",
        flush=True,
    )

    # --- Part 1: Retrieve + Rerank (cached once per query to save API calls) ---
    for case in EVAL_CASES:
        bm25_20 = bm25_index.search(case.query, top_k=20)
        vec_20 = vector_store.search(case.query, top_k=20)
        rrf_30 = reciprocal_rank_fusion([bm25_20, vec_20], k=60, top_k=30)
        reranked_5 = _rerank_with_limit(reranker, limiter, case.query, rrf_30, top_n=5)
        cached_reranked[case.label] = reranked_5

        if run_retrieval:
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
                metrics[stage]["recall5"].append(
                    _recall_at_k(results, case.relevant_ids, k=5)
                )
                metrics[stage]["mrr5"].append(
                    (1.0 / first_rank) if first_rank is not None else 0.0
                )
            per_case_ranks.append((case.label, rank_row))

    if run_retrieval:
        n = len(EVAL_CASES)
        print(f"=== 1. Retrieval Metrics (k=5, n={n} queries) ===")
        print(f"{'Stage':<18} {'Hit@1':>8} {'Hit@3':>8} {'Recall@5':>10} {'MRR@5':>8}")
        print("-" * 56)
        for stage in stages:
            m = metrics[stage]
            print(
                f"{stage:<18} {sum(m['hit1']) / n:>7.1%} {sum(m['hit3']) / n:>7.1%} "
                f"{sum(m['recall5']) / n:>9.1%} {sum(m['mrr5']) / n:>8.3f}"
            )

        print("\n=== First Relevant Chunk Rank per Query ===")
        print(f"{'Query':<22} {'BM25':>8} {'Vector':>8} {'RRF':>8} {'Rerank':>8}")
        print("-" * 58)
        for label, row in per_case_ranks:
            print(
                f"{label:<22} {row['BM25']:>8} {row['Vector']:>8} "
                f"{row['Hybrid RRF']:>8} {row['Hybrid + Rerank']:>8}"
            )
        print()

    if not run_generation:
        return

    # --- Part 2: Generation, Citation Validity, Fact Coverage & Faithfulness ---
    gen_rows: list[tuple[str, str, str, str, str, str]] = []
    has_valid_count = 0
    zero_invalid_count = 0
    fact_scores: list[float] = []
    faithful_count = 0

    try:
        print("Running generation & citation checks...", flush=True)
        for idx, case in enumerate(EVAL_CASES, start=1):
            t0 = time.monotonic()
            top_context = cached_reranked[case.label][: pipeline.rerank_top_n]
            resp = pipeline.generate_from_context(case.query, top_context, stream=False)

            has_valid = len(resp.cited_numbers) > 0
            zero_invalid = len(resp.invalid_citations) == 0
            facts = _fact_coverage(resp.answer, case.expected_facts)

            has_valid_count += int(has_valid)
            zero_invalid_count += int(zero_invalid)
            fact_scores.append(facts)

            if use_judge:
                faithful, reason = _judge_faithfulness(case.query, resp.answer, top_context)
                faithful_count += int(faithful)
                faithful_str = "yes" if faithful else "NO"
            else:
                reason = ""
                faithful_str = "skip"

            elapsed = time.monotonic() - t0
            print(
                f"  [{idx}/{len(EVAL_CASES)}] {case.label}: "
                f"cited={resp.cited_numbers}, invalid={resp.invalid_citations}, "
                f"facts={facts:.0%}, faithful={faithful_str} ({elapsed:.1f}s)",
                flush=True,
            )

            gen_rows.append(
                (
                    case.label,
                    str(resp.cited_numbers),
                    str(resp.invalid_citations),
                    f"{facts:.0%}",
                    faithful_str,
                    reason,
                )
            )

        # --- Part 3: Abstention / Refusal Eval (unanswerable queries) ---
        print("\nRunning abstention checks...", flush=True)
        abs_rows: list[tuple[str, float, str]] = []
        abstained_count = 0
        for idx, case in enumerate(ABSTENTION_CASES, start=1):
            t0 = time.monotonic()
            candidates = hybrid.search(
                case.query,
                top_k=pipeline.rrf_top_k,
                candidate_k=pipeline.candidate_k,
            )
            reranked = _rerank_with_limit(
                reranker,
                limiter,
                case.query,
                candidates,
                top_n=pipeline.rerank_top_n,
            )
            top_score = reranked[0].score if reranked else 0.0
            if not reranked or top_score < pipeline.min_rerank_score:
                caught_by = "confidence_gate"
                abstained_count += 1
            else:
                resp = pipeline.generate_from_context(case.query, reranked, stream=False)
                if _is_refusal(resp.answer):
                    caught_by = "llm_refusal"
                    abstained_count += 1
                else:
                    caught_by = "HALLUCINATED"
            elapsed = time.monotonic() - t0
            print(
                f"  [{idx}/{len(ABSTENTION_CASES)}] {case.label}: "
                f"score={top_score:.4f} -> {caught_by} ({elapsed:.1f}s)",
                flush=True,
            )
            abs_rows.append((case.label, top_score, caught_by))
        print(flush=True)

    except APIConnectionError:
        print(
            "Could not connect to local Gemma server at http://127.0.0.1:8080/v1.\n"
            "Start it with `run-gemma-local` or pass `--mode retrieval`."
        )
        raise SystemExit(1) from None

    n_gen = len(EVAL_CASES)
    print(f"=== 2. Generation & Citation Quality (n={n_gen} answerable) ===")
    print(f"  Has valid citations   : {has_valid_count}/{n_gen} ({has_valid_count / n_gen:.1%})")
    print(f"  Zero invalid citations: {zero_invalid_count}/{n_gen} ({zero_invalid_count / n_gen:.1%})")
    print(f"  Avg fact coverage     : {sum(fact_scores) / n_gen:.1%}")
    if use_judge:
        print(f"  Faithful (LLM judge)  : {faithful_count}/{n_gen} ({faithful_count / n_gen:.1%})")

    print(f"\n{'Query':<22} {'Cited':<12} {'Invalid':<9} {'Facts':>6} {'Faithful':>9}")
    print("-" * 62)
    for label, cited_s, invalid_s, facts_s, faithful_s, reason in gen_rows:
        print(f"{label:<22} {cited_s:<12} {invalid_s:<9} {facts_s:>6} {faithful_s:>9}")
        if faithful_s == "NO" and reason:
            print(f"   -> {reason}")

    n_abs = len(ABSTENTION_CASES)
    print(f"\n=== 3. Abstention / Refusal Accuracy (n={n_abs} unanswerable) ===")
    print(f"  Abstained cleanly     : {abstained_count}/{n_abs} ({abstained_count / n_abs:.1%})")
    print(f"\n{'Query':<26} {'Top Score':>10} {'Outcome':>18}")
    print("-" * 58)
    for label, top_score, caught_by in abs_rows:
        print(f"{label:<26} {top_score:>10.4f} {caught_by:>18}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run retrieval, citation, faithfulness, and abstention evals."
    )
    parser.add_argument(
        "--mode",
        choices=["retrieval", "generation", "all"],
        default="all",
        help="Which evaluation sections to run (default: all).",
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="Skip the LLM-as-judge faithfulness call for faster generation checks.",
    )
    args = parser.parse_args()
    run_eval(mode=args.mode, use_judge=not args.no_judge)


if __name__ == "__main__":
    main()
