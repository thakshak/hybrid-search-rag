"""End-to-end grounded RAG pipeline with inline citation extraction and validation."""

import argparse
from dataclasses import dataclass
import re

from openai import APIConnectionError

from rag.bm25 import BM25Index
from rag.chunker import load_and_chunk_handbook
from rag.hybrid import HybridRetriever
from rag.llm import ask_llm
from rag.models import SearchResult
from rag.reranker import CohereReranker
from rag.vector_store import PineconeVectorStore

SYSTEM_PROMPT = (
    "You are an internal GitLab Handbook assistant.\n"
    "Answer the user's question using ONLY the numbered context passages provided.\n"
    "Rules:\n"
    "- Cite every factual claim inline using square brackets like [1] or [2].\n"
    "- Only use citation numbers that actually exist in the provided context.\n"
    "- If the context does not contain enough information to answer, say you do not "
    "have enough information in the retrieved handbook docs.\n"
    "- Be concise, accurate, and do not invent policies or numbers."
)

_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass
class Citation:
    """Source metadata corresponding to an inline [number] citation."""

    number: int
    chunk_id: str
    source: str
    title: str
    section: str
    relevance_score: float
    excerpt: str


@dataclass
class RAGResponse:
    """Structured result returned by the end-to-end RAG pipeline."""

    question: str
    answer: str
    cited_numbers: list[int]
    invalid_citations: list[int]
    sources: list[Citation]


def build_prompt(question: str, results: list[SearchResult]) -> str:
    """Format numbered context passages and the user question for the LLM."""
    context_blocks: list[str] = []
    for idx, hit in enumerate(results, start=1):
        c = hit.chunk
        context_blocks.append(f"[{idx}] {c.title} | {c.section} ({c.source})\n{c.text}")
    context = "\n\n".join(context_blocks)
    return (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above with inline citations like [1], [2]:"
    )


def parse_citations(answer: str, num_sources: int) -> tuple[list[int], list[int]]:
    """Extract ordered unique citation numbers and separate valid vs. out-of-range ones."""
    valid: list[int] = []
    invalid: list[int] = []
    seen_valid: set[int] = set()
    seen_invalid: set[int] = set()

    for group in _CITATION_GROUP_RE.findall(answer):
        for token in group.split(","):
            num = int(token.strip())
            if 1 <= num <= num_sources:
                if num not in seen_valid:
                    seen_valid.add(num)
                    valid.append(num)
            elif num not in seen_invalid:
                seen_invalid.add(num)
                invalid.append(num)

    return valid, invalid


def _to_citations(results: list[SearchResult]) -> list[Citation]:
    citations: list[Citation] = []
    for idx, hit in enumerate(results, start=1):
        c = hit.chunk
        excerpt = c.text[:220].replace("\n", " ")
        if len(c.text) > 220:
            excerpt += "..."
        citations.append(
            Citation(
                number=idx,
                chunk_id=c.chunk_id,
                source=c.source,
                title=c.title,
                section=c.section,
                relevance_score=round(hit.score, 4),
                excerpt=excerpt,
            )
        )
    return citations


class RAGPipeline:
    """Hybrid search -> Cohere rerank -> local Gemma generation with citation checks."""

    def __init__(
        self,
        hybrid: HybridRetriever,
        reranker: CohereReranker,
        candidate_k: int = 20,
        rrf_top_k: int = 30,
        rerank_top_n: int = 4,
        min_rerank_score: float = 0.10,
    ) -> None:
        self.hybrid = hybrid
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.rrf_top_k = rrf_top_k
        self.rerank_top_n = rerank_top_n
        self.min_rerank_score = min_rerank_score

    @classmethod
    def from_defaults(cls) -> "RAGPipeline":
        """Build the full pipeline using the local handbook corpus, Pinecone, and Cohere."""
        chunks = load_and_chunk_handbook()
        bm25_index = BM25Index(chunks)
        vector_store = PineconeVectorStore()
        hybrid = HybridRetriever(bm25_index, vector_store, rrf_k=60)
        reranker = CohereReranker()
        return cls(hybrid=hybrid, reranker=reranker)

    def generate_from_context(
        self,
        question: str,
        reranked: list[SearchResult],
        stream: bool = False,
    ) -> RAGResponse:
        """Apply confidence gating, generate a grounded answer, and validate citations."""
        sources = _to_citations(reranked)

        # Confidence gate: refuse before calling the LLM if nothing looks relevant.
        if not reranked or reranked[0].score < self.min_rerank_score:
            refusal = (
                "I could not find sufficiently relevant information in the indexed "
                "GitLab Handbook documents to answer this question."
            )
            if stream:
                print(refusal)
            return RAGResponse(
                question=question,
                answer=refusal,
                cited_numbers=[],
                invalid_citations=[],
                sources=sources,
            )

        prompt = build_prompt(question, reranked)
        answer = ask_llm(
            prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=300,
            stream=stream,
        )
        cited, invalid = parse_citations(answer, len(reranked))

        return RAGResponse(
            question=question,
            answer=answer,
            cited_numbers=cited,
            invalid_citations=invalid,
            sources=sources,
        )

    def ask(
        self,
        question: str,
        top_n: int | None = None,
        stream: bool = False,
    ) -> RAGResponse:
        """Retrieve, rerank, generate a grounded answer, and validate inline citations."""
        candidates = self.hybrid.search(
            question,
            top_k=self.rrf_top_k,
            candidate_k=self.candidate_k,
        )
        reranked = self.reranker.rerank(
            question,
            candidates,
            top_n=top_n or self.rerank_top_n,
        )
        return self.generate_from_context(question, reranked, stream=stream)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask a question against the GitLab Handbook using Hybrid RAG + Cohere Rerank."
    )
    parser.add_argument(
        "question",
        nargs="?",
        default="What is the max duration and project limit for Code Purple?",
        help="Question to ask the handbook assistant.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=4,
        help="Number of reranked chunks to pass to the LLM.",
    )
    args = parser.parse_args()

    try:
        pipeline = RAGPipeline.from_defaults()
    except RuntimeError as exc:
        print(f"Setup needed: {exc}")
        raise SystemExit(1) from None

    print(f"Question: {args.question}\n")
    print("Answer:")
    try:
        response = pipeline.ask(args.question, top_n=args.top_n, stream=True)
    except APIConnectionError:
        print(
            "\nCould not connect to the local Gemma server at http://127.0.0.1:8080/v1.\n"
            "Start it in another terminal with:\n  run-gemma-local"
        )
        raise SystemExit(1) from None

    print("\nSources:")
    for src in response.sources:
        marker = "*" if src.number in response.cited_numbers else " "
        print(
            f" {marker} [{src.number}] {src.source} § {src.section} "
            f"(score={src.relevance_score:.4f})"
        )
    if response.invalid_citations:
        print(f"\nWarning: invalid citation numbers detected: {response.invalid_citations}")


if __name__ == "__main__":
    main()
