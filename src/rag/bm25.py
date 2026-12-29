"""BM25 keyword retrieval index built over handbook chunks using rank-bm25."""

import re

from rank_bm25 import BM25Okapi

from rag.chunker import Chunk, load_and_chunk_handbook
from rag.models import SearchResult

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase and extract alphanumeric/underscore tokens, stripping punctuation."""
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """In-memory BM25Okapi index over Chunk.enriched_text."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        tokenized_corpus = [tokenize(chunk.enriched_text) for chunk in chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Return the top_k matching chunks with positive BM25 scores."""
        query_tokens = tokenize(query)
        if not query_tokens or not self.chunks:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True,
        )

        results: list[SearchResult] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            results.append(
                SearchResult(
                    chunk=self.chunks[idx],
                    score=score,
                    retriever="bm25",
                )
            )
            if len(results) >= top_k:
                break
        return results


if __name__ == "__main__":
    chunks = load_and_chunk_handbook()
    index = BM25Index(chunks)
    print(f"Indexed {len(chunks)} chunks with BM25Okapi.\n")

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
        hits = index.search(query, top_k=3)
        if not hits:
            print("  (no matches)\n")
            continue
        for rank, hit in enumerate(hits, start=1):
            preview = hit.chunk.text[:140].replace("\n", " ")
            if len(hit.chunk.text) > 140:
                preview += "..."
            print(f"  {rank}. score={hit.score:6.2f}  [{hit.chunk.chunk_id}]")
            print(f"     section: {hit.chunk.section}")
            print(f"     preview: {preview}")
        print()
