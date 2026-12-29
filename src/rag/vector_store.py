"""Pinecone Serverless vector store backed by Cohere embeddings."""

import argparse
import os
import time
from typing import Any

import cohere
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

from rag.chunker import Chunk, load_and_chunk_handbook
from rag.models import SearchResult

load_dotenv()

PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "gitlab-handbook-rag")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")
COHERE_EMBED_MODEL = os.getenv("COHERE_EMBED_MODEL", "embed-v4.0")
# embed-v4.0 supports Matryoshka dimensions: 256, 512, 1024, or 1536 (default).
EMBED_DIMENSION = 1024


class PineconeVectorStore:
    """Stores and queries handbook chunk embeddings in a Pinecone Serverless index."""

    def __init__(
        self,
        index_name: str = PINECONE_INDEX_NAME,
        namespace: str = "handbook",
    ) -> None:
        pinecone_key = os.getenv("PINECONE_API_KEY")
        cohere_key = os.getenv("COHERE_API_KEY")

        missing = [
            name
            for name, val in [
                ("PINECONE_API_KEY", pinecone_key),
                ("COHERE_API_KEY", cohere_key),
            ]
            if not val or val.startswith("your-")
        ]
        if missing:
            raise RuntimeError(
                f"Missing required environment variable(s): {', '.join(missing)}.\n"
                "Copy .env.example to .env and add your free-tier API keys:\n"
                "  cp .env.example .env"
            )

        self.index_name = index_name
        self.namespace = namespace
        self._co = cohere.ClientV2(api_key=cohere_key)
        self._pc = Pinecone(api_key=pinecone_key)
        self._index: Any = None

    def embed_texts(
        self,
        texts: list[str],
        input_type: str,
        batch_size: int = 96,
    ) -> list[list[float]]:
        """Embed texts using Cohere in batches (max 96 texts per request).

        Use input_type="search_document" when indexing chunks and
        input_type="search_query" when embedding user queries.
        """
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = self._co.embed(
                texts=batch,
                model=COHERE_EMBED_MODEL,
                input_type=input_type,
                embedding_types=["float"],
                output_dimension=EMBED_DIMENSION,
            )
            float_embeddings = response.embeddings.float_
            if float_embeddings is None:
                raise RuntimeError("Cohere returned no float embeddings.")
            vectors.extend(float_embeddings)
        return vectors

    def ensure_index(self) -> Any:
        """Create the Serverless index if needed, wait until ready, and cache handle."""
        if self._index is not None:
            return self._index

        existing = self._pc.list_indexes().names()
        if self.index_name not in existing:
            print(
                f"Creating Pinecone Serverless index '{self.index_name}' "
                f"(dim={EMBED_DIMENSION}, metric=cosine, {PINECONE_CLOUD}/{PINECONE_REGION})..."
            )
            self._pc.create_index(
                name=self.index_name,
                dimension=EMBED_DIMENSION,
                metric="cosine",
                spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
            )
            while True:
                status = self._pc.describe_index(self.index_name).status
                ready = (
                    status["ready"]
                    if isinstance(status, dict)
                    else getattr(status, "ready", False)
                )
                if ready:
                    break
                time.sleep(2)
            print(f"Index '{self.index_name}' is ready.")

        self._index = self._pc.Index(self.index_name)
        return self._index

    def upsert_chunks(self, chunks: list[Chunk], batch_size: int = 100) -> int:
        """Embed enriched chunk text and upsert vectors + citation metadata."""
        if not chunks:
            return 0

        index = self.ensure_index()
        print(f"Embedding {len(chunks)} chunks with Cohere '{COHERE_EMBED_MODEL}'...")
        vectors = self.embed_texts(
            [c.enriched_text for c in chunks],
            input_type="search_document",
        )

        # Peek at the first vector so learners can see what an embedding looks like.
        first_preview = [round(v, 4) for v in vectors[0][:5]]
        print(
            f"Generated {len(vectors)} vectors (dim={len(vectors[0])}, "
            f"sample[0][:5]={first_preview})"
        )

        records = [
            (
                chunk.chunk_id,
                vector,
                {
                    "source": chunk.source,
                    "title": chunk.title,
                    "section": chunk.section,
                    "text": chunk.text,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            index.upsert(vectors=batch, namespace=self.namespace)

        print(
            f"Upserted {len(records)} vectors into "
            f"'{self.index_name}' (namespace='{self.namespace}')."
        )
        return len(records)

    def search(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Embed a query and retrieve the top_k nearest chunks by cosine similarity."""
        index = self.ensure_index()
        query_vector = self.embed_texts([query], input_type="search_query")[0]
        response = index.query(
            namespace=self.namespace,
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
            filter=metadata_filter,
        )

        results: list[SearchResult] = []
        for match in response.matches:
            meta = match.metadata or {}
            chunk = Chunk(
                chunk_id=match.id,
                source=str(meta.get("source", "")),
                title=str(meta.get("title", "")),
                section=str(meta.get("section", "")),
                text=str(meta.get("text", "")),
            )
            results.append(
                SearchResult(
                    chunk=chunk,
                    score=float(match.score),
                    retriever="vector",
                )
            )
        return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index handbook chunks in Pinecone and run vector search tests."
    )
    parser.add_argument(
        "--index",
        action="store_true",
        help="Embed and upsert all handbook chunks into Pinecone before querying.",
    )
    args = parser.parse_args()

    try:
        store = PineconeVectorStore()
    except RuntimeError as exc:
        print(f"Setup needed: {exc}")
        raise SystemExit(1) from None

    if args.index:
        chunks = load_and_chunk_handbook()
        store.upsert_chunks(chunks)
        # Wait briefly for Pinecone eventual consistency before querying.
        time.sleep(2)
        print()

    # Exact same 4 queries from src/rag/bm25.py for a fair side-by-side comparison.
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
        hits = store.search(query, top_k=3)
        if not hits:
            print("  (no matches — did you run with --index first?)\n")
            continue
        for rank, hit in enumerate(hits, start=1):
            preview = hit.chunk.text[:140].replace("\n", " ")
            if len(hit.chunk.text) > 140:
                preview += "..."
            print(f"  {rank}. score={hit.score:6.4f}  [{hit.chunk.chunk_id}]")
            print(f"     section: {hit.chunk.section}")
            print(f"     preview: {preview}")
        print()


if __name__ == "__main__":
    main()
