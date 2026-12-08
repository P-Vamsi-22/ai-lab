# RAG v1 vs v2 - evaluation report

## Retrieval (26 answerable queries, top 5)

| Config | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR@5 | P@5 | R@5 | p50 / p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1 baseline: section chunks, vector | 76 | 0.923 | 1 | 1 | 0.962 | 0.208 | 1.0 | 9.7 / 11.8 |
| fixed 500-char chunks, vector | 37 | 0.692 | 0.808 | 0.885 | 0.763 | 0.177 | 0.865 | 9.0 / 13.1 |
| recursive 800/100 chunks, vector | 22 | 0.923 | 0.962 | 0.962 | 0.942 | 0.2 | 0.962 | 8.9 / 10.7 |
| BM25 only | 76 | 0.654 | 0.808 | 0.885 | 0.744 | 0.185 | 0.885 | 11.0 / 13.4 |
| hybrid: vector + BM25 (RRF) | 76 | 0.846 | 0.962 | 1 | 0.912 | 0.208 | 1.0 | 10.0 / 13.7 |
| vector + cross-encoder rerank | 76 | 0.885 | 0.962 | 1 | 0.933 | 0.208 | 1.0 | 182.4 / 324.0 |
| v2: hybrid + cross-encoder rerank | 76 | 0.885 | 0.962 | 1 | 0.933 | 0.208 | 1.0 | 181.8 / 228.4 |

## Answers (30 queries: 26 answerable + 4 unanswerable, top-4 context)

| Config | Correct | Answerable | Refusals | Citation precision | LLM calls | Avg tokens in/out | Cost / 1k queries | LLM p50 / p95 ms | Retrieval p50 / p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1 baseline: section chunks, vector | 29/30 | 25/26 | 4/4 | 1.0 | 27 | 471 / 52 | $0.2439 | 5581.2 / 10834.7 | 13.3 / 36.1 |
| v2: hybrid + cross-encoder rerank | 29/30 | 25/26 | 4/4 | 1.0 | 27 | 478 / 57 | $0.258 | 5186.5 / 14331.5 | 312.5 / 765.9 |

Cross-encoder model load (once per process): 25.0 s
