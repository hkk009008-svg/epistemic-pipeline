# Contributing to Epistemic Pipeline

Thank you for considering contributing! This document explains how to set up your environment, run tests and linters, and navigate the codebase.

## Development Setup

```bash
# Clone the repo
git clone https://github.com/hkk009008-svg/epistemic-pipeline.git
cd epistemic-pipeline

# Create and activate a virtual environment (Python 3.11+)
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

# Install dependencies + linter
pip install -r requirements.txt ruff

# Copy env template
cp .env.example .env
# Edit .env with your OPENAI_API_KEY (and optional TAVILY_API_KEY / ANTHROPIC_API_KEY)

# Run the server
uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# Run deterministic test suite & linter
python -m ruff check . --no-cache --isolated --select E4,E7,E9,F
python -m pytest tests/ -v
```

## How to Contribute

### Reporting Bugs
- Use [GitHub Issues](https://github.com/hkk009008-svg/epistemic-pipeline/issues) with the **bug** label.
- Include steps to reproduce, expected vs. actual behavior, verification tier (`strict` / `standard` / `light`), and your environment (Python version, OS).

### Suggesting Features
- Open an issue with the **enhancement** label.
- Describe the use case and how it strengthens epistemic verification or grounding guarantees.

### Submitting Pull Requests
1. Fork the repo and create a feature branch from `main`.
2. Write deterministic tests for any new logic (see [Testing](#testing) below).
3. Ensure all 2,794+ tests pass across platforms: `python -m pytest tests/ -v`
4. Lint your code with CI Ruff checks: `python -m ruff check . --no-cache --isolated --select E4,E7,E9,F`
5. Open a PR against `main` completing the PR checklist in `.github/pull_request_template.md`.

## Testing

- All unit, adversarial, and E2E hardening tests (`tests/` and `tests/e2e/`) are 100% deterministic — no live LLM or network calls are made in `pytest`.
- Shared fixtures live in `tests/conftest.py`.
- Offline benchmark/evaluation tools:
  - `python benchmarks/run_profiler.py` — 675-case offline empirical limit profiler
  - `python scripts/evaluate_grounded_rag.py` — offline grounded-RAG evaluation schema self-test
- Use `@pytest.mark.parametrize` for data-driven tests and keep filesystem/process helpers cross-platform (Linux, macOS, Windows).

## Code Style

- **Type hints** throughout — include `from __future__ import annotations` at the top of modules.
- **snake_case** for functions/variables, **PascalCase** for classes.
- **Pydantic v2 models** for request/response and closed evaluation schemas (`ConfigDict(extra="forbid")` on grounded contracts).
- Preserve backward-compatible re-exports in `pipeline/source_match.py`, `pipeline/shield/__init__.py`, and `pipeline/__init__.py`.

## Architecture Notes

- **V5 async stage chain** → `pipeline/stages.py` + `pipeline/orchestrator.py` (`run_pipeline_async`)
- **Pre-flight shield & citation/polarity/numeric grounding** → `pipeline/shield/*`
- **Clause AST decomposition & surgical excision** → `pipeline/ast/*`
- **Routing flags & output sanitization** → `pipeline/sanitizer.py` (`route_prompt()`, `sanitize_output()`)
- **Prompt augmentations** → `pipeline/prompts.py` (`build_augmentation()`, `DEFAULT_GPT1_SYSTEM`, `DEFAULT_GPT2_SYSTEM`, `GPT2_TRIPWIRE_REFERENCE`)
- **Arbiter & poisoning guard** → `pipeline/arbiter.py` (`parse_gpt3()`, `guard_arbiter_decision()`)
- **Isolated folder-grounded RAG** → `pipeline/knowledge_store.py` + `pipeline/grounded_rag.py` (keep isolated from legacy heuristic fallbacks; see `docs/grounded-folder-rag.md`)
- **Sanitizer and GPT-2 must stay in sync** — if you change what the sanitizer strips or tags, update GPT-2's awareness in `pipeline/prompts.py`.

## Security

- Never commit `.env` files, API keys, or private `knowledge_data/` corpora.
- Report security vulnerabilities privately — see [SECURITY.md](SECURITY.md).
