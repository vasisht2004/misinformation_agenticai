"""Display-only checks for the six-stage row and the rumour-pattern tiles."""

import time

from app.components import stepper_html, verdict_html, warning_html
from app.pipeline_stream import display_hold


def test_repeat_rumour_greys_search_and_names_the_stages():
    html = stepper_html(
        [("ingest", 0.1), ("extract", 0.1), ("memory", 0.1), ("prior_match", 0.1), ("output", 0.1)],
        {"route": "reuse_prior", "match_type": "exact", "claim": "A repeated claim", "verdict": "False"},
        settled=True,
    )
    for title in (
        "Read the forward",
        "Past fact-checks",
        "Search sources",
        "Read the evidence",
        "Rules check",
        "Verdict",
    ):
        assert title in html
    assert html.count("Not needed") == 3
    assert "Exact past fact-check" in html
    assert "False" in html


def test_rules_line_counts_refute_groups_and_tier():
    evidence = []
    for index, tier in enumerate((1, 2, 3, 1), start=1):
        evidence.append({
            "group_id": f"g{index}",
            "stance": "refutes",
            "tier": tier,
        })
    html = stepper_html(
        [("investigate", 1), ("gate", 0.1)],
        {"evidence": evidence, "investigate_stats": {"searches": 5, "n_passages": 6}, "gate": "refuted"},
        reveal=4,
    )
    assert "5 searches" in html
    assert "6 passages, 4 groups" in html
    assert "4 groups refute, 3 tier 1-2" in html


def test_pattern_tiles_dedupe_and_hide_the_old_lines():
    html = warning_html({
        "verdict": "False",
        "warning": {
            "level": "Medium",
            "reasons": [
                "Uses miracle or absolute claim",
                "On the same topic as a claim fact-checked as false by factly in 2020",
            ],
        },
        "red_flags": ["Miracle or absolute claim", "Urgency"],
        "vague_authority": False,
    })
    assert html.count("Miracle or absolute claim") == 1
    assert "Uses miracle or absolute claim" not in html
    assert "Promises a simple fix for a serious problem." in html
    assert "Pushes you to act or forward before you can check." not in html
    assert "factly in 2020" in html
    assert "Warning level: Medium" in html
    assert "Medium priority" not in html
    assert "This is not the verdict." not in html
    assert "Warning signs don't decide" not in html
    hidden = warning_html({"verdict": "True", "warning": {"level": "High", "reasons": ["Uses urgency"]}})
    assert hidden == ""
    card = verdict_html({"verdict": "False", "claim": "A claim", "priority": "Medium", "confidence": 0.8})
    # The old "Medium priority" wording is gone; the card uses the labelled form.
    assert "Medium priority" not in card
    assert "Priority: Medium" in card
    assert "fl-claim" in card


def test_display_hold_is_only_for_cache_only(monkeypatch):
    slept = []
    monkeypatch.setattr("app.pipeline_stream.time.sleep", lambda seconds: slept.append(seconds))
    display_hold(False, time.perf_counter())
    assert slept == []
    display_hold(True, time.perf_counter())
    assert slept and 0 < slept[0] <= 0.4
