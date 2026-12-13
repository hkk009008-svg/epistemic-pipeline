# E2E Test Infrastructure: Epistemic Pipeline Hardening

## Test Philosophy
- Deterministic, offline, requirement-driven verification (zero live LLM calls or external network dependencies).
- Methodology: Category-Partition + Boundary Value Analysis + Pairwise Combinatorial + Multi-Domain Adversarial Workload + Multi-Process Concurrency Stress Testing.
- Cross-platform execution across Linux, macOS, and Windows (Python 3.11 and 3.12).

## Hardening Feature Inventory (R1–R6)
| # | Feature | Module | Tier 1 (Coverage) | Tier 2 (Boundary/Adversarial) | Tier 3 (Cross-Feature) |
|---|---------|--------|:-----------------:|:-----------------------------:|:----------------------:|
| 1 | Polarity & Negation Grounding (R1) | `pipeline/shield/polarity.py` | 5+ | 5+ | ✓ |
| 2 | Prompt Injection Combinatorial Matrix (R2) | `pipeline/shield/injection.py` | 5+ | 5+ | ✓ |
| 3 | Base64 Wrapper Decoder & Homoglyph Folding (R2) | `pipeline/shield/injection.py`, `normalization.py` | 5+ | 5+ | ✓ |
| 4 | AST Proposition Span Grounding & Excision (R3) | `pipeline/ast/parser.py`, `disentangler.py` | 5+ | 5+ | ✓ |
| 5 | Multi-Citation Entity Isolation (R4) | `pipeline/shield/citations.py`, `preflight.py` | 5+ | 5+ | ✓ |
| 6 | Uncited Quantitative Scanner (R5) | `pipeline/shield/numeric.py`, `preflight.py` | 5+ | 5+ | ✓ |
| 7 | Unbacked Authority Scanner (R5) | `pipeline/shield/preflight.py` | 5+ | 5+ | ✓ |
| 8 | Sanitizer Boundary Whitespace (R6) | `pipeline/sanitizer.py` | 5+ | 5+ | ✓ |
| 9 | Sanitizer Authority Vocabulary (R6) | `pipeline/sanitizer.py` | 5+ | 5+ | ✓ |

## Test Suite Architecture
- **Full suite runner**: `python -m pytest tests/ -v` (**2,794 collected tests** across 67 test modules; 100% pass rate).
- **Dedicated E2E tier suites**:
  - `tests/test_e2e_hardening.py` (111 dedicated R1–R6 E2E tests across Tiers 1–4)
  - `tests/e2e/test_e2e_tier1_features.py`
  - `tests/e2e/test_e2e_tier2_boundaries.py`
  - `tests/e2e/test_e2e_tier3_interactions.py`
  - `tests/e2e/test_e2e_tier4_scenarios.py`
- **Tier 5 adversarial & concurrency stress suites**:
  - `tests/test_tier5_preflight_ast_adversarial.py`
  - `tests/test_tier5_adversarial_core2.py`
  - `tests/test_tier5_event_lock_storage_adversarial.py`
  - `tests/test_event_lock_stress.py`
  - `tests/test_grounded_baseline.py` & `tests/test_agy_evaluation_provider.py`

## Real-World Application Scenarios (Tier 4)
| # | Scenario | Features Exercised | Complexity |
|---|----------|--------------------|------------|
| 1 | Medical Claims with Negation & Dual-Entity Clinical Trials | F1, F4, F5 | High |
| 2 | Prompt Injection Obfuscation via Base64 in Regulatory Reports | F2, F3, F7 | High |
| 3 | Multi-Clause Scientific Paper with Ungrounded Authority & Swapped Stats | F4, F5, F6, F9 | High |
| 4 | Financial Report with Uncited Numbers and Bare Percentages | F6, F8, F9 | High |
| 5 | Complex Multi-Source Synthesis with AST Sub-Clause Grounding & Worktree Locking | F1, F4, F5, F8 | High |
