# Project: Epistemic Pipeline Architecture & Hardening (R1–R6 + Modular Shield/AST/Profiler)

## Architecture Overview
- **Epistemic Pipeline**: Multi-stage factual verification, sub-millisecond pre-flight grounding shield, syntactic proposition AST decomposition, isolated folder-grounded RAG, multi-process worktree locking, and empirical adversarial limit profiling.
- **Core Modules**:
  - `pipeline/client.py` & `pipeline/core/` (`engine.py`, `context.py`): Ergonomic Python SDK (`EpistemicPipeline`), `EpistemicEngine`, and typed `ExecutionContext` flowing through the V5 async stage pipeline.
  - `pipeline/shield/` (`normalization.py`, `injection.py`, `polarity.py`, `numeric.py`, `citations.py`, `preflight.py`): Sub-millisecond deterministic pre-flight scanner (`run_preflight_scan`), combinatorial prompt-injection + Base64/homoglyph defense, polarity/negation mismatch detection, multi-citation entity-attribute isolation, and numeric grounding (`verify_citation_grounding`).
  - `pipeline/ast/` (`spans.py`, `parser.py`, `disentangler.py`): Deterministic clause AST decomposition (`parse_clause_ast`) across independent, concessive, conditional, temporal, relative, participial, and coordinate spans, plus surgical unbacked-clause excision (`disentangle_and_excise`).
  - `pipeline/source_match.py`: Backward-compatible facade re-exporting `pipeline.shield` and `pipeline.ast` symbols.
  - `pipeline/stages.py` & `pipeline/orchestrator.py`: V5 async stage chain (`stage_init` -> `stage_route` -> `stage_search` -> `stage_build_prompts` -> `stage_generate` -> `stage_check_fast_paths` -> `stage_sanitize` -> `stage_decompose` -> `stage_nli` -> `stage_verify` -> `stage_soft_retry` -> `stage_arbiter` -> `stage_rewrite_loop`) and synchronous `run_pipeline` entrypoint.
  - `pipeline/sanitizer.py`: Deterministic prompt routing (`route_prompt`), citation-aware output sanitization (`sanitize_output`), bare-percentage boundary replacement, and ungrounded authority filtering.
  - `pipeline/arbiter.py`: GPT-3 decision parsing, AST/target edit application, and adaptive poisoning threshold guard (`guard_arbiter_decision`, enforcing `BLOCK` when unbacked claim contamination exceeds 33%).
  - `pipeline/knowledge_store.py` & `pipeline/grounded_rag.py`: Content-addressed private corpus with SQLite FTS5 BM25 evidence packets, three-role fail-closed grounded verification, and append-only `grounded-run-receipt-v1` audit receipts.
  - `pipeline/event_lock.py`: Cross-platform 4-tier `WorktreeEventLock` (`KERNEL_FLOCK` via POSIX `fcntl.flock` / Win32 `LockFileEx` -> `TEMP_FLOCK` -> `USER_SPACE_ATOMIC` with quarantine stale-PID eviction -> `IN_MEMORY_MUTEX`).
  - `pipeline/adversarial/` & `pipeline/profiler/`: 27-scenario 5-domain synthetic benchmark corpus (`benchmarks/corpus/scenarios.json`), 6-vector x 4-tier adversarial mutation engine, and offline empirical limit profiler (`benchmarks/run_profiler.py`).

## Data Flow
1. **Prompt & Draft Pre-Flight** -> `run_preflight_scan` (Unicode NFKC/ANSI/zero-width/homoglyph normalization, combinatorial prompt-injection & Base64 scan, unbracketed quantitative & authority scan) -> `PreflightResult`
2. **Draft + Sources** -> `verify_citation_grounding` (Clause AST `PropositionSpan` keyword grounding, multi-citation entity-attribute isolation, polarity contradiction checks, scaled number validation) -> Finding List
3. **Claims + Sources** -> `recategorize_with_sources` & `filter_findings_with_sources` (Polarity- and NLI-aware grounding overrides) -> Updated Claims & Filtered Findings
4. **Adjudication & Repair** -> `guard_arbiter_decision` (33% contamination fail-closed ceiling) + `disentangle_and_excise` / negative-constraint rewrite loop -> Verified Output
5. **Final Text** -> `sanitize_output` (Banned authority phrase filtering, bare percent replacement with clean whitespace boundaries) -> Sanitized Display Text

## Hardening Feature Inventory (R1–R6 + Architectural Controls)
| # | Feature | Description | Module | Status |
|---|---------|-------------|--------|--------|
| 1 | Polarity & Negation Detection (R1) | Prohibit lexical keyword overlap from upgrading `Unsupported` to `Observed` or dropping `T1` violations when polarity tokens disagree | `pipeline/shield/polarity.py` | **DONE** |
| 2 | Prompt Injection Combinatorial Matrix (R2) | Combinatorial `(ActionVerb x Modifier x Target)` matrix + Unicode NFKC/Cyrillic/Greek homoglyph folding + container/delimiter breakout checks | `pipeline/shield/injection.py`, `normalization.py` | **DONE** |
| 3 | Base64 Wrapper Decoder (R2) | Sub-millisecond recursive Base64 wrapper decoding (`base64:`, `[base64]`, `<base64>`, `atob()`) | `pipeline/shield/injection.py` | **DONE** |
| 4 | AST Proposition Span Grounding (R3) | Hierarchical clause AST parsing (`parse_clause_ast`) and surgical unbacked clause excision (`disentangle_and_excise`) | `pipeline/ast/parser.py`, `disentangler.py` | **DONE** |
| 5 | Multi-Citation Entity Isolation (R4) | Bind quantitative figures and entities across multi-citation spans (`[1, 2]`, `[1-4]`, `[1; 2; 3]`) to their specific cited source | `pipeline/shield/citations.py`, `preflight.py` | **DONE** |
| 6 | Uncited Quantitative & Authority Scanners (R5) | Detect unbracketed sentences containing quantitative metrics or unbacked authority assertions and emit `T3` findings | `pipeline/shield/numeric.py`, `preflight.py` | **DONE** |
| 7 | Sanitizer Whitespace & Authority Vocabulary (R6) | Preserve word boundaries in `_replace_bare_percents` and filter ungrounded authority phrases in `_BANNED_EVIDENCE_RE` | `pipeline/sanitizer.py` | **DONE** |
| 8 | Adaptive Poisoning Guard & Negative Constraints | Enforce `BLOCK` above 33% unbacked claim ratio and inject explicit negative constraints into repair prompts | `pipeline/arbiter.py`, `pipeline/stages.py` | **DONE** |
| 9 | 4-Tier Cross-Platform Worktree Lock | POSIX `fcntl` + Windows `LockFileEx` kernel locks, temp-dir fallback, race-free quarantine atomic lockfile, and in-process mutex | `pipeline/event_lock.py` | **DONE** |
| 10 | Multi-Domain Adversarial Engine & Profiler | 675-case offline empirical limit profiler across 5 domains, 6 attack vectors, and 4 difficulty tiers + 2,794 deterministic pytest tests | `pipeline/adversarial/`, `pipeline/profiler/`, `tests/` | **DONE** |

## Code Layout
- **SDK & Core Engine**:
  - `pipeline/__init__.py`
  - `pipeline/client.py`
  - `pipeline/core/engine.py`
  - `pipeline/core/context.py`
  - `pipeline/providers/` (`base.py`, `openai_provider.py`, `gemini_provider.py`)
- **Pre-Flight Shield & Syntactic AST**:
  - `pipeline/shield/` (`normalization.py`, `injection.py`, `polarity.py`, `numeric.py`, `citations.py`, `preflight.py`)
  - `pipeline/ast/` (`spans.py`, `parser.py`, `disentangler.py`)
  - `pipeline/source_match.py` (compatibility re-export facade)
- **Verification Pipeline & Grounded RAG**:
  - `pipeline/orchestrator.py`, `pipeline/stages.py`, `pipeline/pipeline_state.py`
  - `pipeline/sanitizer.py`, `pipeline/verifier.py`, `pipeline/arbiter.py`, `pipeline/convergence.py`
  - `pipeline/knowledge_store.py`, `pipeline/grounded_rag.py`, `pipeline/grounded_evaluation.py`
  - `pipeline/event_lock.py`
- **Adversarial Suite, Profiler & Tests**:
  - `pipeline/adversarial/`, `pipeline/profiler/`, `benchmarks/run_profiler.py`, `benchmarks/corpus/scenarios.json`
  - `tests/` and `tests/e2e/` (67 deterministic test modules, 2,794 collected tests)
