# Changelog

All notable changes to the Epistemic Verification Pipeline are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- **Modular Pre-Flight Shield (`pipeline/shield/`)** — sub-millisecond deterministic scanner (`run_preflight_scan`, `verify_citation_grounding`) covering Unicode NFKC/ANSI/zero-width/homoglyph normalization, combinatorial `(ActionVerb x Modifier x Target)` prompt-injection detection, recursive Base64 wrapper decoding, semantic polarity/negation mismatch checks, multi-citation entity-attribute isolation (`[1, 2]`, `[1-4]`, `[1; 2; 3]`), and unbracketed quantitative/authority detection.
- **Syntactic Proposition AST (`pipeline/ast/`)** — deterministic clause decomposition (`parse_clause_ast`) across independent, concessive, conditional, temporal, relative, participial, and coordinate spans, plus surgical unbacked-clause excision and matrix promotion (`disentangle_and_excise`).
- **Ergonomic Python SDK (`EpistemicPipeline`, `pipeline/core/`, `pipeline/providers/`)** — top-level `EpistemicPipeline` client, `EpistemicEngine`, typed `ExecutionContext` (wired directly into V5 `run_pipeline_async`), and `OpenAIProvider` / `GeminiProvider` adapters.
- **Isolated Folder-Grounded RAG Lane (`pipeline/knowledge_store.py`, `pipeline/grounded_rag.py`)** — content-addressed local corpus with compare-and-swap revisions, deterministic SQLite FTS5 BM25 evidence packets, claim-first answerer, blind verifier, constrained claim-ID finalizer, append-only `grounded-run-receipt-v1` audit receipts, and `/api/grounded/*` endpoints (`documents`, `sync-folder`, `query`, `receipts`).
- **Measured Grounded-RAG Baseline v1 & Guarded AGY Evaluation Boundary (`pipeline/grounded_evaluation.py`, `pipeline/agy_evaluation_provider.py`, `scripts/measure_grounded_rag.py`, `scripts/evaluate_grounded_rag.py`)** — hash-bound offline evaluation contracts, observation/adjudication/summary verification CLI, and offline-validated subprocess worker boundary.
- **Multi-Domain Adversarial Engine & Empirical Limit Profiler (`pipeline/adversarial/`, `pipeline/profiler/`, `benchmarks/run_profiler.py`, `benchmarks/corpus/scenarios.json`)** — 27-scenario 5-domain evidence corpus, 6-vector x 4-tier deterministic mutation engine (675 evaluated cases), confusion/latency/memory profiler, and dual Markdown/JSON `LIMIT_REPORT` generator.
- **4-Tier Worktree Event Lock (`pipeline/event_lock.py`)** — cross-platform multi-process/async lock hierarchy (`KERNEL_FLOCK` -> `TEMP_FLOCK` -> `USER_SPACE_ATOMIC` with quarantine dead-PID eviction -> `IN_MEMORY_MUTEX`).
- **V5 Stage-Decomposed Async Orchestrator (`pipeline/stages.py`, `pipeline/pipeline_state.py`)** — modular async pipeline stages with OpenAI structured outputs (`GPT2ResponseSchema`, `GPT3ResponseSchema`), adaptive 33% poisoning guard (`guard_arbiter_decision`), and negative-constraint self-repair loops.

### Changed
- **Pre-flight performance optimization** — precompiled polarity/numeric regexes, added O(1) clean-ASCII normalization short-circuit, and added positive-polarity fast path, cutting 50KB pre-flight scan latency by >3x.
- **Synchronous & async pipeline parity** — aligned `run_pipeline` with `req.sources`, `<untrusted_evidence>` snippet boundaries, numeric citation grounding, and `guard_arbiter_decision`.
- **Expanded deterministic test suite** — grew from 279 tests to **2,794 deterministic tests** across 67 test modules (`tests/` and `tests/e2e/`), enforced in CI alongside Ruff lint checks.

### Security
- **Config routes fail closed without a token (`api/routes.py`)** — with neither `ADMIN_TOKEN` nor `KNOWLEDGE_API_TOKEN` set, `POST /api/openai/config`, `/api/tavily/config`, `/api/tavily/toggle`, `/api/stage/config`, and `/v2/admin/config` now return `403` unless the request comes directly from the machine running the service (loopback peer, local `Host`/`Origin`, no forwarding headers; `X-Forwarded-For` is never trusted for this). The web UI now shows the refusal message instead of failing silently.
- **Folder sync confined to `KNOWLEDGE_INGEST_ROOT` (`api/routes.py`)** — `POST /api/grounded/sync-folder` let a knowledge-token holder ingest any directory the server process could read. It now answers `503` until `KNOWLEDGE_INGEST_ROOT` is set and `400` when the requested folder resolves (after symlinks and `..`) outside that root.
- **Stress runner is operator-only; rate limit no longer trusts `X-Forwarded-For` by default (`api/routes.py`, `api/rate_limit.py`)** — `POST /api/stress` (up to 100 pipelines per call) now needs the same access as the config routes and refuses bodies over 4 KB (`413`). The rate limiter keys on the socket peer address unless `TRUSTED_PROXY_DEPTH` is set (default changed from `1` to `0`); deployments behind a proxy such as Railway must set `TRUSTED_PROXY_DEPTH=1`.
- **Public config routes return no key characters (`api/routes.py`, `api/ui.py`)** — `GET /api/openai/config` and `GET /api/tavily/config` need no token but returned a `key_preview` with part of the configured key (the last four characters; for Tavily the first eight and last four). The `key_preview` field is removed; the routes report `key_set` with the model or the enabled flag, and the web UI shows "Key set".
- **UI escaping covers quoted attributes (`api/ui.py`)** — the web UI's `esc()` escaped `&`, `<` and `>` but not quotes, and its result is placed inside `href="..."` for web-search result URLs, so a URL containing `"` could close the attribute and add an event handler. `esc()` now also escapes `"` and `'`.

### Fixed
- **Cross-platform Windows compatibility** — added Win32 `LockFileEx` kernel flock adapter, safe `OpenProcess`/`GetExitCodeProcess` PID liveness checks (avoiding `os.kill(pid, 0)` sending `CTRL_C_EVENT` on Windows), Tier 3 Windows file-sharing release retries, `KnowledgeStore` extended-length (`\\?\`) path normalization and concurrent `EXDEV` `os.replace` handling, `PipelineMetrics` `perf_counter()` high-resolution timing, Win32 `K32GetProcessMemoryInfo` peak RSS reporting, binary `O_BINARY` hashing, and Windows process-tree termination in `agy_evaluation_provider`.
- **Streaming security & lifecycle hardening (`api/routes.py`)** — redacted unhandled exception details in sync/async streaming NDJSON responses, ensured `pipeline_task` cancellation/cleanup on client disconnect or timeout, and fixed bare-hostname parsing in `ALLOWED_BASE_URLS`.
- **Pipeline timeouts stop paid work and never rerun the pipeline (`api/routes.py`)** — `POST /api/pipeline` no longer reruns the whole sync pipeline after an unexpected async failure (it returns `500`), so a failed request is not paid for twice. On `/v2/pipeline` (JSON and NDJSON) a timeout or client disconnect now stops the worker thread at its next stage boundary instead of letting it finish every remaining LLM call.
- **Folder re-sync (`pipeline/knowledge_store.py`, `api/routes.py`)** — re-running `POST /api/grounded/sync-folder` failed as soon as a synced file had been edited, aborted half-way on sub-folders with spaces or other characters that are not allowed in ids, and never removed documents whose file was deleted. Edited files now become `content_update` revisions, names are mapped to valid stable ids, every file is checked before anything is written, and the new opt-in `"prune": true` retires documents under the target folder whose file is gone (history is kept).
- **Shield source filter keeps hard findings that only overlap a source (`pipeline/shield/preflight.py`)** — the filter clears only "uncited" T1/T7 complaints whose quoted statement is fully contained in one source; findings that merely share words with a source (for example a contradiction that quotes it) are kept, so a real FAIL no longer becomes PASS.
- **Verifier output fails closed (`pipeline/verifier.py`, `pipeline/helpers.py`)** — empty, truncated or verdict-less verifier output and explicit verifier FAILs no longer come out as PASS.
- **Meta-verify hedging judged from the answer (`pipeline/meta_verify.py`)** — hedging is judged only from answer text the finding quotes, not from the critic's own wording.
- **Activation bypass limited to exact status lines (`pipeline/helpers.py`)** — only an output that is exactly one of the pipeline's status lines skips verification; a short factual answer that merely mentions one is verified.
- **Untrusted evidence in verifier prompts (`pipeline/stages.py`, `pipeline/orchestrator.py`, `pipeline/helpers.py`)** — the async verifier prompt gains the untrusted-evidence rule, and source titles, URLs and snippets are escaped in both prompts so they cannot close the evidence block.
- **No PASS without verification (`pipeline/stages.py`, `pipeline/orchestrator.py`)** — current-events questions without web search used to return GPT-1's draft as PASS without calling the verifier, and the arbiter's `ALLOW_AS_UNKNOWN_ONLY` rewrite was returned as PASS unchecked. Both now go through the verifier and fail closed (with the existing "enable web search" message for current events) when it does not pass them; a verified current-events answer still carries the training-data note.
- **Tier 3 stale-lock eviction cannot create two holders (`pipeline/event_lock.py`)** — eviction is compare-and-delete: only the exact stale record (same bytes and mtime) is removed, and a live lock written by another contender in the meantime is left in place or put back.
- **Web UI fixes (`api/ui.py`)** — added `Observed` category badge styling in `catCls()`, updated `T2`/`T4` tripwire labels to Audit v7 names, sanitized source links to `http(s)://` schemes only, and eliminated JS regex escape `SyntaxWarning`s.
- **Semicolon multi-citation AST parsing** — prevented `_DELIMITER_PATTERN` from splitting clauses on `;` inside bracketed citations like `[1; 2; 3]` and added `;` support to `_CITATION_PATTERN`.

## [3.0.0] - 2025-03-04

### Added
- **Benchmark harness** (`benchmarks/`) — reproducible factuality evaluation with claim-level scoring, baseline comparison, and cost/latency tracking.
- **SECURITY.md** — vulnerability reporting policy and security design documentation.
- **CONTRIBUTING.md** — contributor guide with development setup, testing, and architecture notes.
- **CODE_OF_CONDUCT.md** — Contributor Covenant v2.1.
- **GitHub issue/PR templates** — structured bug reports, feature requests, and PR checklists.
- **CodeQL scanning** — automated code security analysis on push/PR.
- **OpenSSF Scorecard** — automated supply chain security checks.
- **Dependabot** — automated dependency and GitHub Actions updates.
- **CHANGELOG.md** — this file.

### Changed
- Bumped version to 3.0.0 in `app.py`.

## [2.0.0] - 2025-03-04

### Added
- **True streaming** — NDJSON stage events from orchestrator via thread-safe queue (replaces fake progress ticks).
- **V2 API** — `/v2/pipeline` with verdict labels, `/v2/admin/config`, `/v2/public/capabilities`.
- **Evidence semantics** — NLI verification layer, source-aware claim recategorization, unsupported span detection.
- **Security hardening** — SSRF protection on `base_url`, admin token auth, CORS/HSTS/security headers, input sanitization.
- **Confidence breakdown** — evidence-tier scoring with grounding rate and confidence reasoning.
- **Convergence detection** — finding-delta tracking, oscillation/regression detection for rewrite loops.
- **Atomic claim decomposition** — pre-GPT-2 claim splitting for granular verification.
- **Multi-provider support** — per-stage provider/model/key config (OpenAI, Anthropic, OpenRouter, Ollama).
- **Pipeline metrics** — aggregate run statistics via `/api/metrics`.
- **User feedback** — `/api/feedback` endpoint for rating pipeline accuracy.
- **Meta-verification** — high-stakes cross-check for PASS/FAIL verdicts.
- **Stress test improvements** — heartbeat keepalives, resume from index, retry on transient errors.
- **Rate limit info** — `/api/rate-limit` endpoint.

## [1.0.0] - 2024-12-01

### Added
- Initial 3-stage pipeline: Generator (GPT-1) → Verifier (GPT-2) → Arbiter (GPT-3).
- Audit v7 epistemic framework (V1-V7 priority stack, G1-G12 global rules, T1-T7 tripwire violations).
- Tavily web search integration.
- Deterministic routing and sanitization.
- Embedded web chat UI.
- 100 real-world test cases across 10 categories.
- Pipeline Stability Score (PSS) computation.
- Docker and Railway deployment support.
