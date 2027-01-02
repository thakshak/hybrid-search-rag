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

#### Per-Query First Relevant Chunk Rank (`n=10`)

| Query | BM25 | Vector | Hybrid RRF | Hybrid + Rerank |
| :--- | :---: | :---: | :---: | :---: |
| Exact (multi-chunk) | `#1` | `#1` | `#2` | **`#1`** |
| Exact acronym | `#3` | `#1` | `#1` | **`#1`** |
| Paraphrased | `miss` | `#3` | `miss` | **`#1`** |
| Policy lookup | `#1` | `#1` | `#1` | **`#1`** |
| Paraphrased workflow | `miss` | `#1` | `#1` | **`#1`** |
| Acronym & role | `#2` | `#1` | `#2` | **`#1`** |
| PTO notice rule | `#4` | `#1` | `#2` | `#2` |
| Onboarding culture | `#1` | `#1` | `#1` | **`#1`** |
| Process scope | `#1` | `#1` | `#1` | **`#1`** |
| Security scope | `miss` | `#1` | `#4` | **`#1`** |

### 2. Generation, Citation & Faithfulness (`n=10` answerable)

| Metric | Before (`enable_thinking=True`) | After (`enable_thinking=False`) |
| :--- | ---: | ---: |
| **Has valid citations** | 2/10 (20.0%) | **10/10 (100.0%)** |
| **Zero invalid citations** | 10/10 (100.0%) | **10/10 (100.0%)** |
| **Avg fact coverage** | 30.0% | **95.0%** |
| **Faithful (LLM judge)** *(same-model judge)* | 0/10 (0.0%) | **10/10 (100.0%)** |
| **Abstention accuracy** (`n=3` unanswerable) | 2/3 (66.7%) | **3/3 (100.0%)** |
| **Full eval runtime** (`--mode all`) | 10m 20s | **5m 45s** |

*(Note: only `PTO notice rule` scored `50%` on exact keyword fact coverage while still passing `faithful=yes`. With `enable_thinking=False` disabled, local `gemma-4-E2B` stopped exhausting `max_tokens` inside hidden `reasoning_content` tokens before outputting `content`.)*

### 3. Abstention / Refusal Accuracy (`n=3` unanswerable)

| Query | Top Rerank Score | Outcome |
| :--- | ---: | :--- |
| Off-topic (dress code) | 0.1143 | `llm_refusal` |
| Out-of-corpus (401k) | 0.1315 | `llm_refusal` |
| Out-of-corpus (desk budget) | 0.0546 | `confidence_gate` |
| **Overall abstained cleanly** | — | **3/3 (100.0%)** |

## Key Learnings

1. **Section-aware chunking & `enriched_text` prevent orphan chunks.** Real Markdown docs contain YAML frontmatter, long lists/tables, fenced code blocks, and Hugo shortcodes (`{{< label ... >}}`). Stripping noise, splitting on headings with `Parent > Child` breadcrumbs, and indexing `"{title} | {section}\n\n{text}"` kept chunks focused (304 chunks, median 665 chars) while preserving full citation metadata.
2. **BM25 and dense vectors solve different halves of retrieval.** On the multi-chunk *Code Purple* question, BM25 found duration (`#000`, 18 months) while Pinecone found project limits (`#005`) — neither alone had both in its top 3. On paraphrased queries (*isolated teammate*, *vacation days before PTO*), BM25 missed completely while Cohere's asymmetric embeddings (`search_document` vs. `search_query`) found the exact policy sections.
3. **RRF is a recall-preserving merger, not a final ranker.** Raw scores aren't comparable (BM25 `10–18` vs. cosine `0.34–0.61`), so RRF merges ranks cleanly. However, unweighted RRF rewards two-list consensus over single-retriever stars — causing unreranked top-5 RRF (`MRR@5 = 0.675`) to trail Vector alone (`0.933`). Passing a wider **top-30 RRF pool** into **Cohere `rerank-v3.5`** lets the cross-encoder read `(query, chunk)` jointly, rescuing single-retriever hits (`Code Purple > Timeline`, `sync-vs-async-culture#003`), kicking out false positives (`Mobile Messaging`), and reaching **100% Recall@5 / 0.950 MRR@5**.
4. **Defense-in-depth abstention cuts both hallucinations and latency.** Combining a calibrated reranker threshold (`min_rerank_score=0.10`) with a strict refusal prompt caught 3/3 unanswerable queries: very low relevance (`0.0546` desk budget) exited early via `confidence_gate` without even calling the LLM, while borderline scores (`0.11–0.13` dress code, 401k) were refused by Gemma.
5. **Local `gemma-4-E2B` needs explicit runtime guardrails.** Use `temperature=0.0` for factual grounding and reproducible evals, cap `max_tokens` (`300` answers / `96` judge) with client timeouts (`120s`) to prevent runaway CPU loops, and pass `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` so hidden `reasoning_content` tokens don't starve `max_tokens` and return empty `content=""`.
6. **Combine deterministic checks with LLM-as-judge — and watch for judge bias.** Deterministic checks (`parse_citations`, keyword fact coverage, `min_rerank_score` gating) give fast, reliable regression signals, while LLM-as-judge checks faithfulness against full context. Using the same 2B model as both generator and judge can be lenient, so production evals should swap in a stronger separate judge model and expand beyond `n=13`.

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
