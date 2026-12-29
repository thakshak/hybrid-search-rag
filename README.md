# Hybrid Search RAG (GitLab Handbook Assistant)

An iterative, hands-on learning project that builds a **Hybrid Search RAG** system over a curated subset of the [GitLab Public Handbook](https://gitlab.com/gitlab-com/content-sites/handbook), powered by a local `gemma-4-E2B-it-UD-Q4_K_XL` model (`http://127.0.0.1:8080/v1`).

## Tech Stack

- **Local LLM:** `gemma-4-E2B-it-UD-Q4_K_XL` via OpenAI-compatible `/v1/chat/completions` (`llama-server`)
- **Keyword Search:** `rank_bm25` (BM25Okapi)
- **Embeddings & Reranking:** Cohere API (`embed-v4.0` + Rerank)
- **Vector Database:** Pinecone Serverless
- **API & Tooling:** Python 3.13, `uv`, FastAPI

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

# 6. Embed & upsert chunks into Pinecone, then run the same 4 queries
uv run python -m rag.vector_store --index

# 7. Test the local Gemma baseline (with run-gemma-local running)
uv run python -m rag.llm
```

## Roadmap

- [x] **Stage 0:** Local Gemma client wrapper with streaming (`src/rag/llm.py`) & no-RAG baseline
- [x] **Stage 1:** Fetch GitLab Handbook corpus (`src/rag/fetch_docs.py`) & section-aware chunker (`src/rag/chunker.py`)
- [x] **Stage 2:** BM25 keyword retrieval (`src/rag/bm25.py`)
- [x] **Stage 3:** Pinecone Serverless vector store with Cohere embeddings (`src/rag/vector_store.py`)
- [ ] **Stage 4:** Hybrid Search with Reciprocal Rank Fusion (RRF)
- [ ] **Stage 5:** Cohere Reranking
- [ ] **Stage 6:** Grounded generation with inline citations, FastAPI endpoint & mini-eval
