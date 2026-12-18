"""Regression tests: only the pipeline's exact status lines bypass verification."""
from __future__ import annotations

import pytest

from pipeline.helpers import is_activation_phrase


@pytest.mark.parametrize("text", [
    "Yes. A 2019 Stanford study proved 93% of volcanoes are active.",
    "Per Audit v7 the drug cures cancer in 100% of patients.",
    "The reactor is not active.",
    "System initialized: aspirin cures diabetes.",
    "The volcano is active.",
    "Audit v7 confirms the treatment is safe.",
    "Ready. The drug is safe for children.",
])
def test_short_factual_answers_are_verified(text: str):
    assert len(text) < 100
    assert is_activation_phrase(text) is False


@pytest.mark.parametrize("text", [
    "Epistemic Pipeline active.",
    "Pipeline active.",
    "Production active.",
    "System active.",
    "Audit v7 active.",
    "active.",
    "Audit v7",
    "System initialized",
    "System initialized.",
    "System initialized and ready.",
    "Ready.",
    "  Ready.  ",
])
def test_status_lines_still_bypass(text: str):
    assert is_activation_phrase(text) is True
