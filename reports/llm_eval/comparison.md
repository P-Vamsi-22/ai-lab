| Model | Accuracy | Macro F1 | Critical recall | Cost / 1k tickets | p50 / p95 latency |
| --- | --- | --- | --- | --- | --- |
| ML baseline (TF-IDF + LogReg) | 0.770 | 0.733 | 0.444 | $0.0000 | 2.3 / 3.0 ms |
| LLM zero-shot (gemini-3.5-flash-lite) | 0.795 | 0.763 ± 0.002 | 0.778 | $0.1004 | 1388.0 / 9723.5 ms |
| LLM few-shot (gemini-3.5-flash-lite) | 0.785 | 0.749 ± 0.011 | 0.500 | $0.1722 | 1846.2 / 9883.5 ms |
