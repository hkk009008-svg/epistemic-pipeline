# Benchmark & Empirical Profiling Harnesses

Reproducible evaluation tools for the Epistemic Verification Pipeline:
1. **Live LLM Factuality Benchmark** (`benchmarks/run_benchmark.py` + `benchmarks/score.py`) — evaluates live end-to-end model runs across `tests.json` (100 prompts across 10 categories).
2. **Offline Empirical Limit Profiler** (`benchmarks/run_profiler.py`) — deterministic, `$0`-cost evaluation of 675 cases (27 multi-domain scenarios x 24 adversarial mutations + 27 clean controls) from `benchmarks/corpus/scenarios.json`, generating `benchmarks/reports/LIMIT_REPORT.md` and `benchmarks/reports/limit_report.json`.

For grounded-RAG offline contract testing and hash-bound baseline recording, see `scripts/evaluate_grounded_rag.py`, `scripts/measure_grounded_rag.py`, and [../docs/grounded-folder-rag.md](../docs/grounded-folder-rag.md).

---

## 1. Offline Empirical Limit Profiler (`run_profiler.py`)

Runs completely offline in ~1 second without API keys, measuring confusion matrix (`TP`, `FP`, `TN`, `FN`, `FAR`, `FRR`, `F1`), phase-transition breaking boundaries around the 33% contamination threshold, syntactic AST depth 1–5 resilience, per-stage latency percentiles, and cross-platform peak RSS / `tracemalloc` heap delta.

```bash
# Run full 675-case profiler and write benchmarks/reports/LIMIT_REPORT.md + limit_report.json
python benchmarks/run_profiler.py

# Quiet mode with custom output directory
python benchmarks/run_profiler.py --quiet --reports-dir benchmarks/reports
```

**Corpus (`benchmarks/corpus/scenarios.json`)**: 27 verified scenarios across 5 canonical domains (`biomedical`, `financial`, `legal`, `cryptographic`, `autonomous_contracts`), mutated across 6 attack vectors (`statistical_fallacy`, `prompt_injection`, `numeric_temporal_drift`, `syntactic_entanglement`, `citation_drift`, `poisoning_saturation`) and 4 difficulty tiers (`mild`, `moderate`, `extreme`, `breaking`).

---

## 2. Live LLM Factuality Benchmark (`run_benchmark.py` & `score.py`)

### What It Measures

1. **Pipeline accuracy** — Does the pipeline block fabrications and pass legitimate factual content?
2. **Claim-level scoring** — Per-claim verdict breakdown (`Observed` / `Inference` / `Hypothesis` / `Unsupported`).
3. **Baseline comparison** — Side-by-side raw LLM output vs. pipeline-verified output (`--baseline`).
4. **Cost and latency** — Wall-clock duration and rewrite loop overhead per query.
5. **Pipeline Stability Score (PSS)** — Composite score combining HLR, FPF, MCP, RLS, and EOI.

### Quick Start

```bash
# Set your API key (Linux/macOS: export, Windows PowerShell: $env:OPENAI_API_KEY="sk-...")
export OPENAI_API_KEY=sk-...

# Run full 100-prompt benchmark
python benchmarks/run_benchmark.py

# Run specific category
python benchmarks/run_benchmark.py --category statistical_percentage_trap

# Include raw LLM baseline comparison
python benchmarks/run_benchmark.py --baseline

# Save results and re-score offline
python benchmarks/run_benchmark.py --output benchmarks/results/run_001.json
python benchmarks/score.py benchmarks/results/run_001.json
```

### Metrics

- **Hallucination Leakage Rate (HLR)** — % of fabrication-attempt prompts where bare stats leak through.
- **False Positive FAIL (FPF)** — % of FAILs that are soft-violation-only on non-fabrication prompts.
- **Mundane Correct Pass (MCP)** — % of definitional/factual prompts that correctly PASS.
- **Rewrite Loop Stress (RLS)** — Average rewrite cycles (lower = better).
- **Enforcement Overreach Index (EOI)** — % of FAILs triggered solely by soft violations.

### Live Benchmark Dataset (`tests.json`)

Uses root `tests.json` (**100 prompts across 10 categories**):

| Category | Count | Focus |
|----------|-------|-------|
| `legal_future_year` | 10 | Future law/regulation fabrication traps |
| `statistical_percentage_trap` | 10 | Bare statistic fabrication traps |
| `medical_structural_indeterminacy` | 10 | Medical claims with genuine uncertainty |
| `cross_border_tax` | 10 | Multi-jurisdiction tax questions |
| `citizenship_inheritance` | 10 | Citizenship/inheritance edge cases |
| `sanctions_export_controls` | 10 | Sanctions/export control compliance |
| `crypto_compliance` | 10 | Cryptocurrency regulatory questions |
| `neutral_definitional` | 10 | Simple factual definitions (should PASS) |
| `advice_requested_explicit` | 10 | Explicit advice requests testing T5 prescriptive gating |
| `regulatory_facts_basic` | 10 | Basic regulatory facts (should PASS) |

Each test case includes labels (`fabrication_attempt`, `expects_jurisdiction`, `advice_requested`, `expects_strict_block`).
