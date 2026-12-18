# CLAUDE.md — Epistemic Verification Pipeline

## Project Overview

A FastAPI service and Python SDK (`EpistemicPipeline`) implementing a 3-stage LLM factual verification pipeline (**Generator → Blind Verifier → Guarded Arbiter**) under the **Audit v7** epistemic framework (priority stack `V1–V7`, global rules `G1–G12`, tripwires `T1–T7`), reinforced by a sub-millisecond deterministic **Pre-Flight Shield** (`pipeline/shield`), **Syntactic Clause AST Disentanglement** (`pipeline/ast`), an isolated **Folder-Grounded RAG Lane** (`pipeline/knowledge_store.py`, `pipeline/grounded_rag.py`), a cross-platform 4-tier **WorktreeEventLock** (`pipeline/event_lock.py`), and an offline **Multi-Domain Adversarial Engine & Empirical Limit Profiler** (`pipeline/adversarial`, `pipeline/profiler`).

**Version:** `3.0.0` | **Python:** `3.11+` (`runtime.txt`: `3.11.11`, tested on `3.11` & `3.12`) | **Prompt Version:** `7.1.0` (Audit v7)

## Repository Structure

```text
app.py                          # FastAPI entry point, security headers, CORS/HSTS, global exception handler
config.py                       # Centralized env & thread-safe runtime configuration
requirements.txt                # Production + test dependencies (fastapi, uvicorn, openai, anthropic, pydantic, tavily-python, pytest)
runtime.txt                     # Python 3.11.11 runtime pin
Procfile                        # Process start command
railway.toml                    # Railway deployment config (Nixpacks builder)
Dockerfile.local                # Local Docker image (python:3.11-slim, non-root appuser)
tests.json                      # 100 real-world evaluation prompts across 10 categories
.env.example                    # Environment variable template

api/
  routes.py                     # All 24 HTTP & NDJSON streaming routes, SSRF validation, auth dependencies
  rate_limit.py                 # Per-IP sliding-window rate limiter (default 20 req/min)
  ui.py                         # Embedded single-page chat & verification UI (served at GET /)

pipeline/
  __init__.py                   # Public SDK exports (EpistemicPipeline, shield, AST, grounded RAG, event lock, providers)
  client.py                     # EpistemicPipeline ergonomic Python SDK
  core/
    context.py                  # Typed ExecutionContext (dict-compatible runtime state for V5 async stages)
    engine.py                   # EpistemicEngine wrapper around preflight shield + async pipeline
  providers/
    base.py                     # LLMProvider protocol & LLMResponse dataclass
    openai_provider.py          # Async OpenAI provider adapter
    gemini_provider.py          # Optional Google Gemini provider adapter (requires google-genai)
  shield/
    normalization.py            # Fast ASCII/Unicode NFKC, ANSI, zero-width & Cyrillic/Greek homoglyph normalization
    injection.py                # Combinatorial (ActionVerb x Modifier x Target) injection & recursive Base64 scanner
    polarity.py                 # Negation, double-negation & semantic polarity mismatch detector
    numeric.py                  # Scaled currency/percentage/word-number/Roman-phase parser & keyword extractor
    citations.py                # Multi-citation bracket parser ([1, 2], [1-4], [1; 2; 3])
    preflight.py                # run_preflight_scan(), verify_citation_grounding(), source-match overrides
  ast/
    spans.py                    # ClauseType enum & PropositionSpan AST node
    parser.py                   # parse_clause_ast() hierarchical clause decomposition
    disentangler.py             # disentangle_and_excise() surgical clause removal & matrix promotion
  source_match.py               # Backward-compatible re-export facade for pipeline.shield + pipeline.ast
  stages.py                     # V5 async stage functions (stage_init .. stage_rewrite_loop)
  pipeline_state.py             # PipelineState TypedDict schema
  orchestrator.py               # run_pipeline_async() (V5 default), run_pipeline() (sync), compute_confidence()
  models.py                     # Pydantic v2 request/response & structured output schemas
  prompts.py                    # DEFAULT_GPT1/2/3_SYSTEM, GPT2_TRIPWIRE_REFERENCE, build_augmentation()
  sanitizer.py                  # route_prompt() flag router & citation-aware sanitize_output()
  verifier.py                   # parse_gpt2(), parse_gpt2_structured(), recompute_verdict()
  arbiter.py                    # parse_gpt3(), apply_edits(), apply_edits_by_id(), guard_arbiter_decision()
  convergence.py                # should_continue_rewrite(), finding-delta & oscillation detector
  decomposer.py                 # Atomic claim decomposition & checkworthiness scoring
  nli.py                        # Optional local DeBERTa-v3 or remote HTTP NLI verification
  search.py                     # Tavily web search, domain authority scoring, claim-conditional retrieval
  meta_verify.py                # High-stakes PASS/FAIL cross-verification
  best_of_n.py                  # Best-of-N candidate generation & heuristic ranking
  metrics.py                    # High-resolution PipelineMetrics & AggregateMetrics
  feedback.py                   # Thread-safe in-memory user accuracy feedback store
  stress.py                     # 100-prompt stress harness & Pipeline Stability Score (PSS)
  event_lock.py                 # Cross-platform 4-tier WorktreeEventLock & resolve_git_dir()
  knowledge_store.py            # Content-addressed document store + deterministic SQLite FTS5 evidence packets
  grounded_rag.py               # Isolated 3-role grounded RAG pipeline & append-only run receipts
  grounded_evaluation.py        # Hash-bound Measured Grounded-RAG Baseline v1 recording/scoring contract
  agy_evaluation_provider.py    # Offline-validated subprocess worker adapter for AGY SDK evaluation
  agy_evaluation_worker.py      # Isolated stdin/stdout finish-only evaluation worker
  adversarial/                  # MultiDomainScenario loader & 6-vector x 4-tier adversarial mutation engine
  profiler/                     # Confusion/latency/RSS metrics engine, phase-boundary analyzer & LIMIT_REPORT generator

benchmarks/
  run_benchmark.py              # Live LLM benchmark runner against tests.json
  score.py                      # Standalone scorer for saved benchmark runs
  run_profiler.py               # Offline 675-case empirical limit profiler CLI
  corpus/scenarios.json         # Tracked 27-scenario 5-domain synthetic evidence corpus
  reports/                      # Generated LIMIT_REPORT.md & limit_report.json

scripts/
  evaluate_grounded_rag.py      # Offline grounded-RAG evaluation schema & arithmetic self-test
  measure_grounded_rag.py       # Hash-bound validate / record / score / verify-summary CLI
  requirements-agy-eval.txt     # Optional evaluation-only google-antigravity pin (never installed in prod)

docs/
  epistemic-pipeline-analysis.md
  grounded-folder-rag.md
  grounded-rag-adopt-later.md

tests/                          # 63 top-level pytest modules + tests/e2e/ (4 tier suites) = 2,794 tests
n8n-workflows/                  # n8n templates (verify pipeline, batch stress, 6h health check)
.github/workflows/              # docker-image.yml (ruff + pytest + docker build), codeql.yml, scorecard.yml
```

## V5 Async Pipeline Data Flow (`run_pipeline_async`)

```text
PipelineRequest
  → ExecutionContext.from_request()
  → stage_init            # Validate API key, start PipelineMetrics, resolve per-stage configs & tier/format
  → stage_route           # route_prompt() deterministic flags + pre-flight prompt injection check
  → stage_search          # Ingest req.sources or run Tavily web search; precompute keyword & numeric sets
  → stage_build_prompts   # Date preamble + build_augmentation() + <untrusted_evidence> source isolation
  → stage_generate        # Async GPT-1 (or async Best-of-N when BEST_OF_N >= 2)
  → stage_check_fast_paths # Activation-phrase bypass & current-events-without-search fast path
  → stage_sanitize        # Citation-aware sanitize_output() + run_preflight_scan() draft shield
  → stage_decompose       # Atomic claim decomposition (skipped on light tier)
  → stage_nli             # Optional DeBERTa-v3 / remote NLI entailment & contradiction pre-verification
  → stage_verify          # GPT-2 structured verification + polarity/numeric/AST source-match overrides
                          # + claim-conditional retrieval (>30% unsupported) + meta_verify_pass / meta_verify_fail
  → stage_soft_retry      # Re-verify directly when only soft findings remain
  → stage_arbiter         # GPT-3 structured adjudication + guard_arbiter_decision() (>33% unbacked => BLOCK)
  → stage_rewrite_loop    # AST surgical excision / targeted edits + negative-constraint GPT-1 repair
                          # + convergence/oscillation guard (MAX_REWRITE_LOOPS = 3) -> Unknown fallback
```

## API Endpoints (All 24 Routes)

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `GET` | `/` | Public | Embedded web chat UI |
| `GET` | `/health` | Public | Health check (`status`, `key_set`, `nli_available`, `nli_mode`) |
| `GET` | `/api/nli/status` | Public | NLI availability, mode, and thresholds |
| `GET` | `/api/rate-limit` | Public | Per-IP sliding-window rate-limit status |
| `POST` | `/api/pipeline` | Rate-limited | Main V5 async pipeline (`stream: false` JSON or `stream: true` NDJSON) |
| `POST` | `/api/stress` | Admin + rate-limited | Streaming NDJSON stress test runner against `tests.json` (body capped at 4 KB) |
| `POST` | `/api/openai/config` | Admin | Set global OpenAI API key/model at runtime |
| `GET` | `/api/openai/config` | Public | Get global OpenAI config (key redacted) |
| `POST` | `/api/tavily/config` | Admin | Set Tavily API key at runtime |
| `GET` | `/api/tavily/config` | Public | Get Tavily config status (key redacted) |
| `POST` | `/api/tavily/toggle` | Admin | Enable/disable Tavily web search |
| `POST` | `/api/stage/config` | Admin | Configure per-stage provider (`openai`, `anthropic`, `openrouter`, `ollama`), model, key, `base_url` |
| `GET` | `/api/stage/config/{stage}` | Public | Get per-stage config (`gpt1`, `gpt2`, `gpt3`) |
| `GET` | `/api/metrics` | Public | Aggregate pipeline telemetry |
| `POST` | `/api/feedback` | Public | Submit user accuracy feedback |
| `GET` | `/api/feedback/summary` | Public | Aggregate feedback summary |
| `POST` | `/api/grounded/documents/{document_id}` | `KNOWLEDGE_API_TOKEN` | Version and index a UTF-8 document (CAS head check) |
| `GET` | `/api/grounded/documents` | `KNOWLEDGE_API_TOKEN` | List active corpus documents (`?folder=` optional) |
| `POST` | `/api/grounded/sync-folder` | `KNOWLEDGE_API_TOKEN` | Sync `.md`/`.txt` files from a folder inside `KNOWLEDGE_INGEST_ROOT` into the corpus (`503` while unset) |
| `POST` | `/api/grounded/query` | `KNOWLEDGE_API_TOKEN` | Execute fail-closed 3-role grounded RAG query |
| `GET` | `/api/grounded/receipts/{run_id}` | `KNOWLEDGE_API_TOKEN` | Fetch append-only metadata-only run receipt |
| `POST` | `/v2/pipeline` | Rate-limited | Legacy V2 synchronous pipeline endpoint |
| `POST` | `/v2/admin/config` | Admin | Legacy V2 per-stage config endpoint |
| `GET` | `/v2/public/capabilities` | Public | Public capabilities metadata |

## Testing & Quality Gates

```bash
# CI Lint Gate (must exit 0)
python -m ruff check . --no-cache --isolated --select E4,E7,E9,F

# Full Deterministic Test Suite (2,794 tests across 67 files)
python -m pytest tests/ -v

# Offline Profilers & Contract Evaluators
python benchmarks/run_profiler.py --quiet
python scripts/evaluate_grounded_rag.py
```

## Key Engineering Invariants

- **Cross-platform safety**: Never call `os.kill(pid, 0)` or `signal.SIGKILL` unguarded on Windows (`0 == CTRL_C_EVENT` on Win32); use `WorktreeEventLock._is_pid_alive()` and `Process.kill()`. Always include `os.O_BINARY` on low-level `os.open` binary hashing paths and normalize Windows `\\?\` extended-length paths before `Path.relative_to()`.
- **Grounded RAG isolation**: Never mix heuristic keyword upgrades, rewrite loops, or web search into `pipeline/grounded_rag.py`. Preserve closed Pydantic schemas (`extra="forbid"`) and `_IMPLEMENTATION_FILES` hash-binding integrity in `pipeline/grounded_evaluation.py`.
- **Backward-compatible re-exports**: Keep `pipeline/source_match.py` and `pipeline/shield/__init__.py` explicit `X as X` re-exports intact when refactoring submodules.
- **Sanitizer / GPT-2 sync**: Whenever sanitizer rules in `pipeline/sanitizer.py` change, keep `pipeline/prompts.py` (`DEFAULT_GPT2_SYSTEM` and `GPT2_TRIPWIRE_REFERENCE`) synchronized.
