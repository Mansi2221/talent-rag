# Architecture

This document goes under the README's architecture diagram, explaining how each component works and why.

## Request lifecycle

A query enters at the FastAPI endpoint, flows through the RAG pipeline, and returns an answer with grounded citations and latency metadata. The pipeline is defined in `rag/pipeline.py` and composes the modules below in order.

1. **Embedding** — the query is embedded with the sentence-transformers model loaded by `embeddings/embedding_model.py` (MPNet by default).
2. **Retrieval** — the FAISS index (`vectorstore/`) returns the top-K nearest chunks; the `HybridRetriever` in `retrieval/hybrid.py` layers keyword and metadata signals on top.
3. **Reranking** — `rag/reranker.py` re-scores the candidate set with a cross-encoder for precision at low K.
4. **Generation** — `rag/generator.py` formats the reranked evidence into a prompt built by `rag/prompt_builder.py` and calls the LLM.
5. **(Optional) Ensemble** — `ensemble/ensemble_generator.py` produces N variations with different prompt framings and lets `ensemble/judge.py` pick the best one.
6. **Evaluation** — `rag/evaluator.py` scores the response against the retrieved evidence (faithfulness, relevance) for observability.

Every stage emits a latency measurement; the aggregated `RAGResponse` carries these alongside the citations.

## Hybrid retrieval

Pure vector search misses exact-match requirements (a role asking for `PyTorch` can return a resume that mentions `TensorFlow` with a close embedding). `retrieval/hybrid.py` composes three scores:

- **Semantic** — cosine similarity against the embedded query. Default weight `0.6`.
- **Keyword** — tokenized lexical overlap on the chunk text. Default weight `0.2`.
- **Metadata** — structured match against extracted fields (skills, location, seniority) with per-field boosts. Default weight `0.2`.

The weights live on `HybridSearchConfig` so a caller can shift toward semantic (open-ended queries) or metadata (filter-heavy queries) without touching the retriever code.

## Reranking

The reranker (`rag/reranker.py`) is defined as an abstract `BaseReranker` with a concrete cross-encoder implementation. Keeping it behind the interface lets the pipeline swap in a cheaper hybrid-score reranker for latency-sensitive paths without changing the pipeline.

## Ensemble generation and the judge

For high-value queries the pipeline can fan out to N generators with varied prompts — the `PROMPT_VARIATIONS` list in `ensemble/ensemble_generator.py` nudges the model toward thoroughness, actionable framing, balanced analysis, or structured output. The judge (`ensemble/judge.py`) scores each variant and returns the winner, so the caller sees a single response. This adds latency and cost proportional to N, so it's opt-in per request.

## Grounding and citations

The generator is instructed to cite evidence by chunk ID; `rag/pipeline.py` then intersects the cited IDs with the retrieved set to produce the `evidence_used` and `citations` fields on `RAGResponse`. A response that cites IDs not in the evidence set is a hallucination signal and gets flagged by the evaluator.

## Why these choices

- **FAISS over a managed vector DB** — the index is small (synthetic candidate/role data), local, and reproducible. Swap-in is behind `vectorstore/faiss_store.py` if you grow out of it.
- **Cross-encoder reranker** — a bi-encoder retriever gives recall; a cross-encoder gives precision at the top. Running the cross-encoder only on the top-K keeps cost bounded.
- **Ensemble as a knob, not a default** — most queries don't need N-way generation; the ensemble exists for the queries where confidence matters more than latency.
- **Separate evaluator** — RAG systems degrade silently when the index drifts or the model changes. Scoring every response against its own evidence is the cheapest regression signal you can run in production.
