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
                                        Confidence Gate (score >= 0.10)
                                                    │
                              Local Gemma 4 E2B (temp=0.0, enable_thinking=False)
                                                    │
                                  Grounded answer + validated [1], [2] citations
```

## Tech Stack

- **Local LLM:** `gemma-4-E2B-it-UD-Q4_K_XL` via OpenAI-compatible `/v1/chat/completions` (`llama-server`)
- **Keyword Search:** `rank_bm25` (`BM25Okapi`)
- **Embeddings & Reranking:** Cohere API (`embed-v4.0`, `dim=1024` + `rerank-v3.5`)
- **Vector Database:** Pinecone Serverless
- **API & Tooling:** Python 3.13, `uv`, FastAPI, `uvicorn`

## Evals (`uv run python -m rag.eval`)

Run the full 13-query suite (10 answerable + 3 unanswerable) or target a single mode:

```bash
uv run python -m rag.eval --mode all          # retrieval + generation + judge + abstention
uv run python -m rag.eval --mode retrieval    # retrieval only (fast, no local LLM needed)
uv run python -m rag.eval --mode generation --no-judge
```

### 1. 4-Stage Retrieval (`k=5, n=10` answerable queries)

| Stage | Hit@1 | Hit@3 | Recall@5 | MRR@5 |
| :--- | ---: | ---: | ---: | ---: |
| **BM25** | 40.0% | 60.0% | 58.3% | 0.508 |
| **Vector** (Cohere + Pinecone) | 90.0% | 100.0% | 91.7% | 0.933 |
| **Hybrid RRF** (top-5, unreranked) | 50.0% | 80.0% | 86.7% | 0.675 |
| **Hybrid + Cohere Rerank** (top-30 pool → top-5) | **90.0%** | **100.0%** | **100.0%** | **0.950** |

### 2. Generation, Citation & Faithfulness (`n=10` answerable)

| Metric | Score |
| :--- | ---: |
| **Has valid citations** | 10/10 (**100.0%**) |
| **Zero invalid citations** | 10/10 (**100.0%**) |
| **Avg fact coverage** | **95.0%** |
| **Faithful (LLM judge)** *(same-model judge)* | 10/10 (**100.0%**) |

### 3. Abstention / Refusal Accuracy (`n=3` unanswerable)

| Query | Top Rerank Score | Outcome |
| :--- | ---: | :--- |
| Off-topic (dress code) | 0.1143 | `llm_refusal` |
| Out-of-corpus (401k) | 0.1315 | `llm_refusal` |
| Out-of-corpus (desk budget) | 0.0546 | `confidence_gate` |
| **Overall abstained cleanly** | — | **3/3 (100.0%)** |

> **Real-world debugging win:** Running the generation eval caught that `gemma-4-E2B` on `llama-server` emits hidden `reasoning_content` tokens by default, which silently exhausted `max_tokens` before outputting `content` (initially causing `2/10` cited answers and `0/10` judge parses). Setting `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` in `src/rag/llm.py` jumped cited answers from **20% → 100%**, faithfulness from **0% → 100%**, abstention from **66.7% → 100%**, and cut eval runtime roughly in half.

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

# 8. Run the full retrieval + generation + abstention eval suite
uv run python -m rag.eval --mode all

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
- [x] **Stage 6:** Grounded generation with inline citation validation (`src/rag/pipeline.py`), FastAPI service (`src/rag/api.py`), and 13-query retrieval + citation + faithfulness + abstention eval suite (`src/rag/eval.py`)
