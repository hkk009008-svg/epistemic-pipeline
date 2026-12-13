## Summary

<!-- What does this PR do? 1-3 bullet points. -->

## Changes

<!-- List key files changed and why. -->

## Test Plan

- [ ] All existing tests pass (`python -m pytest tests/ -v`)
- [ ] New tests added for new logic
- [ ] Linted with `python -m ruff check . --no-cache --isolated --select E4,E7,E9,F`
- [ ] Manually tested with representative prompts (if pipeline logic changed)

## Checklist

- [ ] Sanitizer and GPT-2 awareness are in sync (if sanitizer rules changed)
- [ ] No API keys or secrets committed
- [ ] CHANGELOG.md updated (if user-facing change)
