# Epistemic Verification Pipeline — Analysis (What / Why / How / For Whom)

This document is a codebase-grounded view of the service and Python SDK: what it is, why it exists, how it runs, and who uses it. It begins in **first person** as if the pipeline were describing itself.

---

## First Person: “If I Were This Program”

I am a **FastAPI service** ([app.py](../app.py)) and **Python SDK** ([pipeline/client.py](../pipeline/client.py)) whose job is to take a user’s natural-language question, produce an answer with an LLM, and **audit that answer for epistemic integrity** before releasing it. Before spending tokens on verification, I run a sub-millisecond **Pre-Flight Shield** ([pipeline/shield/](../pipeline/shield/)) that catches prompt injections, Base64/homoglyph obfuscation, polarity contradictions, and unbacked numeric or citation claims. I do not trust a single model pass: I treat GPT-1 as creative, GPT-2 as a blind skeptic, and GPT-3 as a guarded arbiter that blocks heavily poisoned drafts (>33% unbacked claims) or applies surgical clause-AST edits ([pipeline/ast/](../pipeline/ast/)). When a caller queries private local documents instead of the open web, I route them to an isolated **folder-grounded RAG lane** ([pipeline/grounded_rag.py](../pipeline/grounded_rag.py)) backed by immutable content-addressed files, SQLite FTS5 evidence packets, and append-only audit receipts.

---

## What (Identity and Surface Area)

- **Name / version**: “Epistemic Verification Pipeline” `v3.0.0` in [app.py](../app.py); prompt framework **Audit v7** at `PROMPT_VERSION = "7.1.0"` in [pipeline/prompts.py](../pipeline/prompts.py).
- **Python SDK**: `EpistemicPipeline` ([pipeline/client.py](../pipeline/client.py)) wrapping `EpistemicEngine` ([pipeline/core/engine.py](../pipeline/core/engine.py)) for zero-overhead `verify_grounding()` (<0.1ms deterministic shield) and async `run()`.
- **Core HTTP contract**: `POST /api/pipeline` accepts [PipelineRequest](../pipeline/models.py) (`prompt`, optional `sources`, `tier`, `output_format`, `stream`) and returns [PipelineResponse](../pipeline/models.py) (or NDJSON stage events when `stream: true`).
- **Supporting surfaces**:
  - `GET /` embedded UI ([api/ui.py](../api/ui.py)), `GET /health`, `GET /api/nli/status`, `GET /api/rate-limit`, `GET /api/metrics`.
  - Admin runtime configuration: `POST/GET /api/openai/config`, `POST/GET /api/tavily/config`, `POST /api/tavily/toggle`, `POST /api/stage/config`, `GET /api/stage/config/{stage}`, plus V2 compatibility endpoints (`/v2/pipeline`, `/v2/admin/config`, `/v2/public/capabilities`).
  - User accuracy feedback: `POST /api/feedback` and `GET /api/feedback/summary` ([pipeline/feedback.py](../pipeline/feedback.py)).
  - Batch stress testing: `POST /api/stress` ([pipeline/stress.py](../pipeline/stress.py)).
  - Authenticated private folder-grounded RAG lane: `POST /api/grounded/documents/{document_id}`, `GET /api/grounded/documents`, `POST /api/grounded/sync-folder`, `POST /api/grounded/query`, and `GET /api/grounded/receipts/{run_id}`.

---

## Why (Problem and Design Intent)

- **Problem**: LLMs fabricate statistics, invert negations, state causal hypotheses as established fact, creep into unsolicited prescriptive advice, and guess post-cutoff facts. Standard safety filters do not address *epistemic* integrity.
- **Intent**: Combine deterministic sub-millisecond syntactic/numeric/polarity verification (`pipeline/shield`, `pipeline/ast`) with multi-stage structured LLM auditing (`Generator → Blind Verifier → Guarded Arbiter`).
- **Normative framework**: Audit v7 — priority stack **V1–V7**, global rules **G1–G12**, tripwires **T1–T7** ([pipeline/prompts.py](../pipeline/prompts.py)).

---

## How (V5 Async Execution Path)

`run_pipeline_async` in [pipeline/orchestrator.py](../pipeline/orchestrator.py) initializes a typed `ExecutionContext` ([pipeline/core/context.py](../pipeline/core/context.py)) and executes the modular stage list in [pipeline/stages.py](../pipeline/stages.py):

1. **Init (`stage_init`)** — Validate API key, start high-resolution `PipelineMetrics`, resolve per-stage configs and tier/output format.
2. **Route (`stage_route`)** — `route_prompt()` in [pipeline/sanitizer.py](../pipeline/sanitizer.py) + pre-flight prompt-injection scan ([pipeline/shield/injection.py](../pipeline/shield/injection.py)).
3. **Search (`stage_search`)** — Ingest caller-supplied `req.sources` or run Tavily web search ([pipeline/search.py](../pipeline/search.py)); pre-build source keyword and numeric sets.
4. **Build prompts (`stage_build_prompts`)** — Prepend current date context, apply `build_augmentation()`, and isolate external snippets inside `<untrusted_evidence>` tags.
5. **Generate (`stage_generate`)** — Async GPT-1 call via [pipeline/helpers.py](../pipeline/helpers.py) (or parallel Best-of-N via [pipeline/best_of_n.py](../pipeline/best_of_n.py)).
6. **Fast paths (`stage_check_fast_paths`)** — Activation-phrase bypass and current-events-without-search disclosure fast path.
7. **Sanitize & Pre-Flight (`stage_sanitize`)** — Citation-aware `sanitize_output()` plus `run_preflight_scan()` ([pipeline/shield/preflight.py](../pipeline/shield/preflight.py)).
8. **Decompose (`stage_decompose`)** — Atomic claim decomposition ([pipeline/decomposer.py](../pipeline/decomposer.py)).
9. **NLI (`stage_nli`)** — Optional entailment/contradiction pre-verification ([pipeline/nli.py](../pipeline/nli.py)).
10. **Verify (`stage_verify`)** — GPT-2 structured verification (`GPT2ResponseSchema`) with `GPT2_TRIPWIRE_REFERENCE` at the start of user content; polarity- and numeric-aware source-match correction; claim-conditional secondary retrieval when >30% of claims are unsupported; `meta_verify_pass` / `meta_verify_fail` ([pipeline/meta_verify.py](../pipeline/meta_verify.py)).
11. **Soft retry (`stage_soft_retry`)** — Re-verify directly when only soft violations remain.
12. **Arbiter (`stage_arbiter`)** — GPT-3 structured adjudication (`GPT3ResponseSchema`) guarded by `guard_arbiter_decision()` ([pipeline/arbiter.py](../pipeline/arbiter.py)), which enforces `BLOCK` whenever unbacked claim contamination exceeds 33%.
13. **Rewrite loop (`stage_rewrite_loop`)** — Applies surgical clause-AST excision (`disentangle_and_excise`) / targeted edits and negative-constraint repair prompts under convergence/oscillation tracking ([pipeline/convergence.py](../pipeline/convergence.py), capped at `MAX_REWRITE_LOOPS = 3`), falling back to `Unknown`-framed output if violations persist.

### Separate Folder-Grounded RAG Path

Private user-owned knowledge bypasses legacy web search, keyword entailment upgrades, and rewrite loops. [pipeline/knowledge_store.py](../pipeline/knowledge_store.py) versions UTF-8 documents by SHA-256 and materializes one immutable SQLite FTS5 BM25 evidence packet. [pipeline/grounded_rag.py](../pipeline/grounded_rag.py) runs a claim-first answerer, a blind per-claim verifier, and a constrained claim-ID finalizer, persists an append-only `grounded-run-receipt-v1` row, and renders only doubly cited `SUPPORTED` claims. See [grounded-folder-rag.md](grounded-folder-rag.md).

```mermaid
flowchart LR
  user["User or SDK Client"]
  shield["Pre-Flight Shield & AST"]
  g1["GPT-1 Generator"]
  san["Citation-Aware Sanitizer"]
  g2["GPT-2 Blind Verifier"]
  g3["GPT-3 Guarded Arbiter"]
  out["PipelineResponse"]

  user --> shield --> g1 --> san --> g2
  g2 -->|PASS| out
  g2 -->|FAIL| g3
  g3 -->|"ALLOW_WITH_EDITS (<=33% unbacked)"| san
  g3 -->|"BLOCK (>33% unbacked)"| out
```

---

## For Whom (Stakeholders)

| Audience | How they interact |
|----------|-------------------|
| **End users** | Browser UI at `GET /` with real-time streaming stage progress, claim tables, and confidence explanations. |
| **Python developers** | `from pipeline import EpistemicPipeline` for sub-millisecond grounding checks or full async verification. |
| **Integrators / apps** | `POST /api/pipeline` (JSON or NDJSON), authenticated `/api/grounded/*` corpus routes, and [n8n-workflows/](../n8n-workflows/). |
| **Operators** | Env/runtime config ([config.py](../config.py)), cross-platform `WorktreeEventLock` ([pipeline/event_lock.py](../pipeline/event_lock.py)), Railway/Docker deployment. |
| **QA / Security** | 2,794 deterministic pytest tests ([tests/](../tests/)), 675-case offline limit profiler ([benchmarks/run_profiler.py](../benchmarks/run_profiler.py)), and hash-bound grounded evaluation CLIs ([scripts/](../scripts/)). |
