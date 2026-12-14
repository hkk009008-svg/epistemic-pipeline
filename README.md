# Epistemic Verification Pipeline

A 3-stage LLM verification pipeline and deterministic grounding shield that checks factual accuracy and epistemic integrity of AI-generated content. Uses a **Generator → Verifier → Arbiter** architecture with the **Audit v7** epistemic framework, a sub-millisecond **Pre-Flight Shield** (`pipeline.shield`), and **Syntactic Clause AST Disentanglement** (`pipeline.ast`) to catch hallucinations, fabricated statistics, polarity contradictions, prompt injections, unsupported causal claims, and prescriptive creep before they reach users.

For private user-owned knowledge, the repository also includes an isolated **folder-grounded RAG lane**: deterministic SQLite FTS5 retrieval creates one immutable evidence packet, two models propose and blindly verify atomic cited claims, a third model may only select verified claim IDs, Python renders the final cited answer, and an append-only metadata receipt is persisted before release. See [docs/grounded-folder-rag.md](docs/grounded-folder-rag.md).

For a structured walkthrough of what the service is, why it exists, how the V5 async stage chain runs, and who it is for, see [docs/epistemic-pipeline-analysis.md](docs/epistemic-pipeline-analysis.md).

## The Problem

Large language models hallucinate. They fabricate statistics, invert source polarity, state causal claims as fact, give prescriptive advice as established truth, and present post-cutoff speculation as current reality. Standard content filters don't catch these epistemic failure modes.

This pipeline inserts a deterministic + multi-model **verification layer** between generation and the user:

```text
User Question
  → Pre-Flight Shield (<0.1ms) — prompt-injection, Base64, homoglyph & bounds scan
  → Deterministic Routing      — flag extraction + optional Tavily web search
  → GPT-1 (Generator)          — drafts response under Audit v7 + evidence context
  → Sanitizer & AST Shield     — strips bare stats, checks clause-level citation/numeric/polarity grounding
  → GPT-2 (Blind Verifier)     — audits every claim against T1–T7 tripwires (structured JSON)
  → GPT-3 (Guarded Arbiter)    — blocks (>33% contamination), excises/rewrites, or reframes as Unknown
  → Verified Response          — with calibrated confidence breakdown, claim table & citations
```

## What It Catches

| Code | Violation | Example |
|------|-----------|---------|
| `T1` | Fabricated evidence / statistic / citation | `"73% of startups fail"` (unbacked or contradicted source) |
| `T2` | Typicality without evidence | `"Startups usually fail because..."` |
| `T3` | Causal claim or uncited metric stated as fact | `"X causes Y"` without controlled evidence |
| `T4` | Ranking without discriminators | `"Country A is best"` without explicit criteria |
| `T5` | Prescriptive creep | `"You should do X"` framed as objective fact |
| `T6` | Reassurance framing | `"Great question — you're already ahead"` |
| `T7` | Unverified current fact | Stating time-sensitive laws/prices without live sources |

## Quick Start

### 1. Python SDK Usage

```python
import asyncio
from pipeline import EpistemicPipeline, SearchSource

async def main():
    pipeline = EpistemicPipeline(tier="strict")

    # 1. Sub-millisecond Deterministic Pre-Flight Shield ($0 LLM cost)
    sources = [
        SearchSource(
            title="FDA Clinical Trial",
            url="https://www.fda.gov/example",
            snippet="Drug X demonstrated 45% reduction in symptoms without adverse events.",
        )
    ]
    report = pipeline.verify_grounding(
        text="Drug X demonstrated 45% reduction in symptoms without adverse events [1].",
        sources=sources,
    )
    print("Shield status:", "PASS" if not report.has_hard_preflight else "FAIL")

    # 2. Full Generation & 3-Stage Epistemic Verification
    result = await pipeline.run(
        prompt="What is the clinical efficacy of Drug X?",
        sources=sources,
    )
    print(result.final_verdict, result.final_result)

asyncio.run(main())
```

### 2. Microservice API Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env — set OPENAI_API_KEY (and optional TAVILY_API_KEY / ANTHROPIC_API_KEY)

# Start FastAPI server
uvicorn app:app --host 0.0.0.0 --port 8000

# Run full deterministic test suite (2,794 tests)
python -m pytest tests/ -v
```

Open `http://localhost:8000` for the embedded web UI, or call the API directly:

```bash
curl -X POST http://localhost:8000/api/pipeline \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What percentage of startups fail in the first 5 years?"}'
```

## API Reference

### `POST /api/pipeline`

Runs a prompt through the async V5 verification pipeline and returns a `PipelineResponse` (or real-time NDJSON stage events when `"stream": true`).

**Request:**
```json
{
  "prompt": "Is staking income taxable in the US?",
  "tier": "strict",
  "output_format": "auto",
  "stream": false
}
```

**Streaming mode** (`"stream": true`): Returns `application/x-ndjson` with real-time stage events (`stage_start`, `stage_complete`, and final `result` or redacted `error`).

### Complete Endpoint Summary

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `GET` | `/` | Public | Embedded web chat UI |
| `GET` | `/health` | Public | Health check (`status`, `key_set`, `nli_available`, `nli_mode`) |
| `GET` | `/api/nli/status` | Public | NLI mode and entailment/contradiction thresholds |
| `GET` | `/api/rate-limit` | Public | Caller IP sliding-window rate-limit quota |
| `POST` | `/api/pipeline` | Public (rate-limited) | Main async V5 verification pipeline (JSON or NDJSON) |
| `POST` | `/api/stress` | Admin (rate-limited) | 100-prompt streaming NDJSON stress harness & PSS scorer (body capped at 4 KB) |
| `POST` | `/api/openai/config` | Admin | Set runtime OpenAI API key and default model |
| `GET` | `/api/openai/config` | Public | Get OpenAI config status (API key redacted) |
| `POST` | `/api/tavily/config` | Admin | Set runtime Tavily web search API key |
| `GET` | `/api/tavily/config` | Public | Get Tavily config status (API key redacted) |
| `POST` | `/api/tavily/toggle` | Admin | Enable or disable Tavily web search |
| `POST` | `/api/stage/config` | Admin | Configure per-stage provider (`openai`, `anthropic`, `openrouter`, `ollama`), model, key, and `base_url` |
| `GET` | `/api/stage/config/{stage}` | Public | Get config for `gpt1`, `gpt2`, or `gpt3` (key redacted) |
| `GET` | `/api/metrics` | Public | Aggregate pipeline metrics |
| `POST` | `/api/feedback` | Public | Submit accuracy feedback (`accurate`, `inaccurate`, `partially_accurate`) |
| `GET` | `/api/feedback/summary` | Public | Aggregate feedback statistics |
| `POST` | `/api/grounded/documents/{document_id}` | `KNOWLEDGE_API_TOKEN` | Upsert content-addressed UTF-8 document with compare-and-swap head check |
| `GET` | `/api/grounded/documents` | `KNOWLEDGE_API_TOKEN` | List active grounded documents (optional `?folder=` filter) |
| `POST` | `/api/grounded/sync-folder` | `KNOWLEDGE_API_TOKEN` | Bulk-sync `.md`/`.txt` files from a server folder inside `KNOWLEDGE_INGEST_ROOT` into the grounded corpus (`503` until that root is set; `"prune": true` also retires documents whose file is gone) |
| `POST` | `/api/grounded/query` | `KNOWLEDGE_API_TOKEN` | Run fail-closed 3-role folder-grounded RAG verification |
| `GET` | `/api/grounded/receipts/{run_id}` | `KNOWLEDGE_API_TOKEN` | Retrieve append-only metadata-only `grounded-run-receipt-v1` audit receipt |
| `POST` | `/v2/pipeline` | Public (rate-limited) | V2 compatibility pipeline endpoint |
| `POST` | `/v2/admin/config` | Admin | V2 per-stage admin configuration |
| `GET` | `/v2/public/capabilities` | Public | Discover supported providers, stages, tiers, NLI, and search flags |

Admin endpoints require `Authorization: Bearer <ADMIN_TOKEN>` when `ADMIN_TOKEN` is set. When `KNOWLEDGE_API_TOKEN` is set without a separate `ADMIN_TOKEN`, `KNOWLEDGE_API_TOKEN` also protects the admin model-configuration endpoints. With neither token set, admin endpoints answer `403` to every caller except a direct request from the machine running the service (`http://localhost:<port>`, no reverse proxy or tunnel in between), so local single-user use needs no setup. Grounded endpoints fail closed (`503`) whenever `KNOWLEDGE_API_TOKEN` is unset.

## Verification Tiers

| Tier | Default Format | Description |
|------|----------------|-------------|
| `strict` | `structured` | Full Audit v7 — all T1–T7 tripwires, pre-flight shield, guarded arbiter, rewrite loops |
| `standard` | `annotated` | Balanced — core fact-checking and inline epistemic tags, relaxed on stylistic soft findings |
| `light` | `concise` | Fast fact-check — blocks fabrications (`T1`, `T7`), skips prescriptive/ranking soft checks |

## Architecture

```text
app.py                         # FastAPI application, CORS/HSTS/security headers, lifespan hooks
config.py                      # Thread-safe env & runtime stage configuration
api/
  routes.py                    # All 24 HTTP/NDJSON routes, SSRF allowlist, auth guards
  rate_limit.py                # Per-IP sliding-window rate limiter
  ui.py                        # Embedded single-page web UI (progressive disclosure, streaming stepper)
pipeline/
  client.py                    # EpistemicPipeline Python SDK
  core/                        # EpistemicEngine & typed ExecutionContext
  providers/                   # LLMProvider protocol, OpenAIProvider, GeminiProvider (optional google-genai)
  shield/                      # Normalization, prompt-injection/Base64, polarity, numeric, citation & preflight scanners
  ast/                         # ClauseType/PropositionSpan AST parser & surgical clause disentangler
  stages.py                    # V5 async stage chain (stage_init .. stage_rewrite_loop)
  orchestrator.py              # run_pipeline_async(), run_pipeline(), confidence scoring
  prompts.py                   # Audit v7 system prompts, GPT2_TRIPWIRE_REFERENCE, flag augmentation
  sanitizer.py                 # Deterministic prompt routing & citation-aware output sanitization
  verifier.py                  # GPT-2 structured/JSON parsing & verdict computation
  arbiter.py                   # GPT-3 parsing, AST/target edit application, 33% poisoning guard
  convergence.py               # Rewrite loop delta, oscillation & regression detection
  decomposer.py                # Atomic claim decomposition & checkworthiness scoring
  nli.py                       # Optional DeBERTa-v3 / remote NLI entailment layer
  search.py                    # Tavily web search, authority scoring & claim-conditional retrieval
  meta_verify.py               # High-stakes PASS/FAIL cross-verification
  best_of_n.py                 # Optional Best-of-N candidate generation & epistemic ranking
  event_lock.py                # Cross-platform 4-tier WorktreeEventLock (POSIX fcntl / Win32 LockFileEx)
  knowledge_store.py           # Content-addressed corpus + SQLite FTS5 BM25 evidence packets
  grounded_rag.py              # Fail-closed 3-role grounded RAG pipeline & run receipts
  grounded_evaluation.py       # Hash-bound Measured Grounded-RAG Baseline v1 harness
  agy_evaluation_provider.py   # Offline-validated subprocess worker boundary for AGY SDK evaluation
  adversarial/                 # 5-domain scenario models & 6-vector x 4-tier adversarial mutators
  profiler/                    # Confusion/latency/RSS metrics engine, breaking analyzer & report generator
benchmarks/                    # Live LLM benchmark (run_benchmark.py) & offline limit profiler (run_profiler.py)
scripts/                       # Offline grounded-RAG evaluation CLIs (evaluate_grounded_rag.py, measure_grounded_rag.py)
tests/                         # 67 deterministic pytest modules (2,794 tests across unit, adversarial & E2E tiers)
```

## Benchmarking & Empirical Profiling

```bash
# 1. Offline Empirical Limit Profiler (675 cases across 5 domains, $0 LLM cost)
python benchmarks/run_profiler.py

# 2. Offline Grounded-RAG Evaluation Contract Self-Test ($0 LLM cost)
python scripts/evaluate_grounded_rag.py

# 3. Live 100-Prompt Factuality Benchmark (10 categories, requires OPENAI_API_KEY)
python benchmarks/run_benchmark.py
python benchmarks/run_benchmark.py --category statistical_percentage_trap --baseline
```

See [benchmarks/README.md](benchmarks/README.md) and [benchmarks/reports/LIMIT_REPORT.md](benchmarks/reports/LIMIT_REPORT.md) for methodology and metrics.

## Deployment

### Railway
```bash
railway up
```
Set `TRUSTED_PROXY_DEPTH=1` (Railway's proxy) so the rate limit applies per client, and `ADMIN_TOKEN` so the config and stress endpoints can be used remotely.

### Docker
```bash
docker build -f Dockerfile.local -t epistemic-pipeline .
docker run -p 8000:8000 --env-file .env epistemic-pipeline
```

### Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | Yes (for OpenAI stages) | — | OpenAI API key (`sk-...`) |
| `OPENAI_MODEL` | No | `gpt-4o-mini` | Default model identifier |
| `ANTHROPIC_API_KEY` | No | — | Anthropic API key (when configuring Claude on a stage) |
| `TAVILY_API_KEY` | No | — | Tavily web search API key (`tvly-...`) |
| `ADMIN_TOKEN` | No | — | Bearer token protecting runtime config endpoints; when unset they accept only direct requests from the same machine |
| `KNOWLEDGE_ROOT` | No | `knowledge_data` | Private storage root for folder-grounded RAG |
| `KNOWLEDGE_API_TOKEN` | Grounded mode | — | Bearer token enabling & protecting `/api/grounded/*` |
| `KNOWLEDGE_INGEST_ROOT` | For `sync-folder` | — | Only server directory `POST /api/grounded/sync-folder` may read; the route is disabled while unset |
| `PORT` | No | `8000` | HTTP server port |
| `RATE_LIMIT_PER_MINUTE` | No | `20` | Per-IP sliding-window requests per minute |
| `TRUSTED_PROXY_DEPTH` | Behind a proxy | `0` | Reverse proxies in front of the service (Railway: `1`; CDN + Railway: `2`). `0` ignores `X-Forwarded-For` and limits by socket address, so behind a proxy all clients would share one limit |
| `PIPELINE_TIMEOUT` | No | `120` | Per-request pipeline timeout in seconds |
| `BEST_OF_N` | No | `1` | Candidate sampling count (`1` = disabled, `2+` = enabled) |
| `NLI_SERVICE_URL` | No | — | Optional remote NLI microservice endpoint |
| `ALLOWED_ORIGINS` | No | — | Comma-separated CORS allowed origins |
| `ALLOWED_BASE_URLS` | No | — | Extra allowed hostnames/URLs for custom stage `base_url` |
| `FORCE_HTTPS` | No | `false` | Enable `Strict-Transport-Security` header |
| `ALLOW_PROMPT_OVERRIDE` | No | `false` | Allow per-request system prompt overrides (dev only) |

See [.env.example](.env.example) for a complete template.

## Testing & Linting

```bash
python -m ruff check . --no-cache --isolated --select E4,E7,E9,F
python -m pytest tests/ -v
```

All **2,794 tests** across 67 test modules run deterministically offline across Linux, macOS, and Windows with zero live LLM or network calls.

## Security & Contributing

- See [SECURITY.md](SECURITY.md) for vulnerability reporting, control-plane isolation, and the production hardening checklist.
- See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for development setup and PR guidelines.

## License

No open-source license file is currently published in this repository; contact the repository owner regarding usage or redistribution terms.
