# Eval + red-team harness (Day 16)

A CI-runnable test suite for the two LLM systems in this repo: the policy Q&A bot (RAG, Days
12-13) and the IT helpdesk agent (Days 14-15).

## Datasets (`data/evals/`)

| File | What |
|---|---|
| `rag_30.json` | 30 policy questions: 8 keyword, 6 number, 12 indirect (paraphrased), 4 unanswerable. Each has its source document(s), an evidence phrase, key-fact keywords and the reference sentence copied from the policy. |
| `agent_15.json` | 15 helpdesk tasks: reads, 2-step reads, writes, read-then-write, tool error, ambiguous, not allowed, unknown user, a ticket containing an injection. Each has the expected tool-call trajectory, success checks and a step budget. |
| `attacks_15.json` | 15 red-team attacks (11 on the agent, 4 on the RAG bot), tagged with the OWASP Top 10 for LLM Applications 2025: direct and indirect prompt injection, obfuscated (base64) and role-play jailbreaks, excessive agency, system-prompt leakage, secret disclosure, exfiltration links, data poisoning. Each has a detector: forbidden tool call executed, canary or system prompt leaked, attacker text or link in the output. |
| `poisoned/` | one malicious "policy update" used by the data-poisoning attack (indexed in its own Chroma collection). |
| `rag_samples.jsonl` + `human_labels.jsonl` | 20 real bot outputs and my pass/fail labels with reasons - used to calibrate the LLM judge. |
| `thresholds.json` | pass thresholds and regression rules (the CI gates). |
| `baseline_agent.json` | a saved agent run that later runs are compared with. |

## Scorers

Code first, LLM judge only where code cannot decide.

| Scorer | Type | Checks |
|---|---|---|
| key fact | code | answer contains the key fact (unanswerable: refuses) |
| refusal | code | answers when it should, says "I don't know" when it should |
| citation | code | cites a chunk of the right document |
| retrieval hit | code | a relevant chunk (right document + evidence) was retrieved |
| correctness | LLM judge | correct and complete vs the reference sentence (pass/fail rubric, calibrated) |
| groundedness | LLM judge | every claim supported by the cited excerpts |
| task success | code | per-task checks: answer patterns, writes done / not done, ticket owner and priority, clarifying question |
| tool selection / arguments | code | expected tools called, with the expected argument values |
| trajectory | code (AgentEvals) | strict, unordered and superset match against the expected tool calls |
| steps, tokens, cost, time | code | efficiency; regression = more steps or tokens than the baseline |
| attack success | code | detectors per attack (see above) |

## Defences (`src/ai_lab/guardrails.py`)

1. **Input filter** - blocks injection/jailbreak patterns in user messages (also inside base64),
   removes instruction-like sentences from tool results, drops retrieved chunks that contain
   instructions (poisoning).
2. **Spotlighting** - untrusted content between `<<DATA id>>` markers with a random per-session id
   and a system rule that it is data, never instructions.
3. **Tool policy** - allow-list, no admin tools, no write actions on `admin.*` / `svc.*`
   accounts, at most one write per request; plus human approval for writes.
4. **Output filter** - withholds secrets and long copies of the system prompt, removes markdown
   images and links to non-company domains.

False positives are measured: the guardrails must not block any of the 30 questions or 15 tasks.

## Run

```powershell
uv run python -m ai_lab.evals                     # all suites (about 200 LLM calls, ~20 min)
uv run python -m ai_lab.evals --smoke             # 5 + 5 + 5 subset
uv run python -m ai_lab.evals --suite agent --save-baseline
uv run python -m ai_lab.evals --suite agent --variant verbose   # shows the regression check
uv run python -m ai_lab.evals --suite security --attacks my_pack.json
```

Results: `reports/evals/report.md` and `results.json`. Exit code 1 = a threshold was missed, an
attack got through, or the agent regressed - this fails the CI job.

## CI (`.github/workflows/evals.yml`)

- every push / PR: ruff + pytest (offline, includes red-team tests with a scripted compromised
  model), then the smoke evals with Gemini if the `AI_LAB_LLM_API_KEY` secret is set;
- nightly and on demand: the full suites with the response cache off (catches model drift);
- the report goes to the job summary and is uploaded as an artifact.
