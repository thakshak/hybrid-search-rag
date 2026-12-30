# Hybrid Search RAG (GitLab Handbook Assistant)

An iterative, hands-on learning project that builds a **Hybrid Search RAG** system over a curated subset of the [GitLab Public Handbook](https://gitlab.com/gitlab-com/content-sites/handbook), powered by a local `gemma-4-E2B-it-UD-Q4_K_XL` model (`http://127.0.0.1:8080/v1`).

## Architecture

```text
304 GitLab Handbook Chunks
      ├──► BM25 Keyword Search (rank_bm25)    ──► top 20
      └──► Vector Search (Cohere + Pinecone)  ──► top 20
                                                    │
                                        Reciprocal Rank Fusion (k=60)
                                              top-30 candidate pool
                                                    │
                                        Cohere Rerank (rerank-v3.5)
                                              top 4–5 chunks
                                                    │
                                        Local Gemma 4 E2B (temp=0.0)
                                                    │
                                  Grounded answer + validated [1], [2] citations
```

## Tech Stack

- **Local LLM:** `gemma-4-E2B-it-UD-Q4_K_XL` via OpenAI-compatible `/v1/chat/completions` (`llama-server`)
- **Keyword Search:** `rank_bm25` (`BM25Okapi`)
- **Embeddings & Reranking:** Cohere API (`embed-v4.0`, `dim=1024` + `rerank-v3.5`)
- **Vector Database:** Pinecone Serverless
- **API & Tooling:** Python 3.13, `uv`, FastAPI, `uvicorn`

## Benchmark (`uv run python -m rag.eval`)

Measured across 6 handbook queries spanning exact acronyms, multi-chunk policy questions, and paraphrased workflows (`k=5`, 304 chunks):

| Stage | Hit@1 | Hit@3 | Recall@5 | MRR@5 |
| :--- | ---: | ---: | ---: | ---: |
| **BM25** | 33.3% | 66.7% | 47.2% | 0.472 |
| **Vector** (Cohere + Pinecone) | 83.3% | 100.0% | 86.1% | 0.889 |
| **Hybrid RRF** (top-5, unreranked) | 50.0% | 83.3% | 77.8% | 0.667 |
| **Hybrid + Cohere Rerank** (top-30 pool → top-5) | **100.0%** | **100.0%** | **100.0%** | **1.000** |

> **Key takeaway:** Unreranked RRF (`top-5`) can actually trail dense search alone because it rewards consensus across both lists over strong single-retriever hits. Keeping a wider **top-30 RRF pool** and passing it through **Cohere Rerank** gives the cross-encoder both BM25 exact hits and semantic stars — reaching **100% Hit@1 / Recall@5 / MRR@5** on this eval set. *(Small sample `n=6` — expand `EVAL_CASES` in `src/rag/eval.py` for stricter regression testing.)*

## Quickstart

```bash
# 1. Install dependencies
uv sync

# 2. Configure API keys for Pinecone & Cohere
cp .env.example .env
# Edit .env and set PINECONE_API_KEY and COHERE_API_KEY

# 3. Download the 12 curated GitLab Handbook Markdown files into data/handbook/
uv run python -m rag.fetch_docs

# 4. Inspect section-aware chunking
uv run python -m rag.chunker

# 5. Run BM25 keyword search test queries
uv run python -m rag.bm25

# 6. Embed & upsert chunks into Pinecone (run once with --index)
uv run python -m rag.vector_store --index

# 7. Compare Hybrid RRF and Cohere Reranking
uv run python -m rag.hybrid
uv run python -m rag.reranker

# 8. Run the 4-stage retrieval benchmark
uv run python -m rag.eval

# 9. Ask a question end-to-end with inline citations (requires `run-gemma-local`)
uv run python -m rag.pipeline "What is the max duration and project limit for Code Purple?"

# 10. Serve the FastAPI app (Swagger UI at http://127.0.0.1:8000/docs)
uv run uvicorn rag.api:app --reload
```

## Roadmap

- [x] **Stage 0:** Local Gemma client wrapper with streaming (`src/rag/llm.py`) & no-RAG baseline
- [x] **Stage 1:** Fetch GitLab Handbook corpus (`src/rag/fetch_docs.py`) & section-aware chunker (`src/rag/chunker.py`)
- [x] **Stage 2:** BM25 keyword retrieval (`src/rag/bm25.py`)
- [x] **Stage 3:** Pinecone Serverless vector store with Cohere embeddings (`src/rag/vector_store.py`)
- [x] **Stage 4:** Hybrid Search with Reciprocal Rank Fusion (`src/rag/hybrid.py`)
- [x] **Stage 5:** Cohere Reranking (`src/rag/reranker.py`)
- [x] **Stage 6:** Grounded generation with inline citation validation (`src/rag/pipeline.py`), FastAPI service (`src/rag/api.py`), and 4-stage retrieval benchmark (`src/rag/eval.py`)
