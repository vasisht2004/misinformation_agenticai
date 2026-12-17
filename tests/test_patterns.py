"""The pattern layer does not decide a verdict.

No archive file is required for the decision tests: they pass a tiny
index. The missing-file test points the loader at an empty directory.
A model is a fake, so the photo hint never calls the trick model on disk.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

import misinfo_agent.config as config
from misinfo_agent.assess import _confidence, _verdict
from misinfo_agent.gate import gate
from misinfo_agent.ingest import ingest
from misinfo_agent.output import PHOTO_TIP, SUSPICIOUS_FOOTER, render
from misinfo_agent.patterns import _Index, _match_family, _match_photo, family_for, photo_hint, reset_cache
from misinfo_agent.priority import priority


def _index(*, tight, threshold=0.5):
    # Two axes. Family 7 sits on the first, family 8 on the second.
    centroids = np.zeros((2, 4), dtype=np.float64)
    centroids[0, 0] = 1.0
    centroids[1, 1] = 1.0
    summary = {
        7: {
            "name": "mixed airspace story",
            "size": 30,
            "first_year": 2019,
            "n_distinct_years": 4,
            "manipulation_type": "Other",
            "share": 0.4,
        },
        8: {
            "name": "garlic cure rumour",
            "size": 18,
            "first_year": 2016,
            "n_distinct_years": 5,
            "manipulation_type": "Out of context",
            "share": 0.72,
        },
    }
    return _Index(
        centroids=centroids,
        family_ids=np.asarray([7, 8]),
        match_threshold=threshold,
        tightness_cutoff=0.8,
        tight=set(tight),
        summary=summary,
        labels=np.asarray([-1]),
        model=None,
        classes=[],
        photo_threshold=0.65,
    )


def _evidence():
    rows = []
    for n, host in enumerate(("a.example", "b.example"), start=1):
        rows.append(
            {
                "id": f"E{n}",
                "url": f"https://{host}/story",
                "netloc": host,
                "stance": "refutes",
                "tier": 2,
                "group_id": host,
                "atomic_id": "A1",
                "group_conflict": False,
                "after_claim": False,
                "quote": "no",
            }
        )
    return rows


def _claim_state(**extra):
    state = {
        "claim": "A checkable claim.",
        "checkable": True,
        "route": "investigate",
        "input_type": "text",
        "rounds": 1,
        "atomic_claims": [
            {"id": "A1", "text": "A checkable claim.", "core": True, "checkable": True}
        ],
        "evidence": _evidence(),
        "investigate_stats": {"stance_failed": False},
        "domain": "Health",
        "style_signals": {},
        "submission_count": 1,
    }
    state.update(extra)
    return state


def _decided(state):
    judged = gate(state)
    merged = {**state, **judged}
    notes: list[str] = []
    verdict, _caveats, _human = _verdict(merged, {}, notes)
    status = str((judged.get("atomic_status") or {}).get("A1") or "insufficient")
    confidence = _confidence(merged, verdict, "A1", status)
    return verdict, judged.get("gate"), confidence


def test_verdict_gate_and_confidence_ignore_the_pattern_flag(monkeypatch):
    base = _claim_state()
    monkeypatch.setattr(config, "PATTERNS_ENABLED", True)
    on_state = _claim_state(patterns={"family": {"family_id": 8, "name": "garlic cure rumour", "size": 18}})
    on = _decided(on_state)
    monkeypatch.setattr(config, "PATTERNS_ENABLED", False)
    off = _decided(dict(base))
    assert on == off
    assert on[0] is not None
    assert on[1] is not None


def test_missing_pattern_files_return_none_and_the_card_still_renders(monkeypatch, tmp_path, caplog):
    reset_cache()
    monkeypatch.setattr(config, "PATTERNS_ENABLED", True)
    missing = tuple(tmp_path / f"absent-{n}" for n in range(8))
    monkeypatch.setattr("misinfo_agent.patterns._FILES", missing)
    with caplog.at_level(logging.WARNING):
        assert family_for(np.ones(4)) is None
        assert photo_hint(np.ones(4)) is None
    assert any("pattern layer off" in record.message for record in caplog.records)
    card = render({"verdict": "Unverifiable", "claim": "hello", "confidence": 0.2, "gate": "insufficient"})
    assert card["result"]["verdict"] == "Unverifiable"
    assert card["result"]["confidence"] == 0.2
    assert card["result"]["suspicious"] is None
    reset_cache()


def test_a_loose_family_is_never_shown(monkeypatch):
    import misinfo_agent.memory as memory

    monkeypatch.setattr(memory, "get_memory", lambda: (_ for _ in ()).throw(RuntimeError("no archive")))
    # Family 7 is the nearest centroid and clears the cosine bar. It is
    # not in `tight`, so the card must not see it.
    loose = _index(tight={8})
    along_loose = np.array([1.0, 0.0, 0.0, 0.0])
    assert _match_family(along_loose, loose) is None
    along_tight = np.array([0.0, 1.0, 0.0, 0.0])
    found = _match_family(along_tight, loose)
    assert found["family_id"] == 8
    assert found["name"] == "garlic cure rumour"
    # Below the match threshold even a tight family stays hidden.
    quiet = _index(tight={7, 8}, threshold=0.99)
    angled = np.array([0.2, 0.2, 0.0, 0.0])
    assert _match_family(angled, quiet) is None


class _Model:
    def __init__(self, row, classes):
        self.classes_ = np.asarray(classes)
        self.row = np.asarray(row, dtype=np.float64)

    def predict_proba(self, _matrix):
        return self.row.reshape(1, -1)


def _photo_index(row):
    classes = ["Fabricated", "Out of context", "Other"]
    index = _index(tight=set())
    index.model = _Model(row, classes)
    index.classes = classes
    index.photo_threshold = 0.65
    return index


def test_photo_hint_only_for_out_of_context_above_threshold():
    shown = _match_photo(np.ones(4), _photo_index([0.1, 0.80, 0.1]))
    assert shown["manipulation_type"] == "Out of context"
    assert shown["probability"] == pytest.approx(0.80)
    # Top class is right, probability is under the stored 0.65.
    assert _match_photo(np.ones(4), _photo_index([0.20, 0.64, 0.16])) is None
    # A confident other class is never shown.
    assert _match_photo(np.ones(4), _photo_index([0.91, 0.05, 0.04])) is None


def test_style_spans_quote_the_submitted_words():
    out = ingest("BREAKING: RBI says send this to 10 groups!!!")
    spans = out["style_signals"]["matched_spans"]
    texts = [span["text"] for span in spans]
    assert "BREAKING" in texts
    # RBI is a named office. It is not a warning-sign span.
    assert "RBI" not in texts
    assert "send this to 10 groups" in texts
    assert "!!!" in texts


def test_suspicious_section_escapes_and_speaks_as_a_rumour():
    from app import components

    card = render(
        {
            "verdict": "Unverifiable",
            "claim": "x",
            "confidence": 0.2,
            "red_flags": ["Urgency"],
            "style_signals": {
                "matched_spans": [{"kind": "urgency", "label": "breaking", "text": "<script>alert</script>"}]
            },
            "patterns": {
                "family": {
                    "family_id": 8,
                    "name": "Tom & Jerry",
                    "name_source": "gemini",
                    "size": 12,
                    "first_year": 2014,
                    "n_distinct_years": 3,
                    "manipulation_type": "Out of context",
                    "share": 0.5,
                    "examples": [
                        {
                            "site": "Alt News",
                            "date": "2014-02-01",
                            "url": "https://www.altnews.in/example",
                            "true_version": "not shown as fact",
                        }
                    ],
                },
                "photo_hint": {"manipulation_type": "Out of context", "probability": 0.8},
                "warning": {"level": "Medium", "points": 2, "reasons": ["Uses Urgency"]},
            },
        }
    )
    block = card["result"]["suspicious"]
    assert block["footer"] == SUSPICIOUS_FOOTER
    assert block["photo_tip"] == PHOTO_TIP
    html = components.warning_html(card["result"])
    assert "Warning level: Medium" in html
    assert "Why this looks suspicious" not in html
    assert "What it portrays" in html
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "Tom &amp; Jerry" in html
    assert "Recurring rumour:" in html
    assert "fact-checked 12 times since 2014" in html
    assert "Past cases were mostly Out of context (50%)" in html
    assert 'target="_blank"' in html
    assert PHOTO_TIP in html
    assert SUSPICIOUS_FOOTER not in html
    assert "This is not the verdict." not in html
    assert "not shown as fact" not in html
    empty = components.suspicious_html({})
    assert empty == ""


def test_family_reach_is_capped_and_absent_when_there_is_no_family():
    quiet = priority(_claim_state())
    loud = priority(
        _claim_state(patterns={"family": {"family_id": 8, "name": "garlic cure rumour", "size": 400}})
    )
    assert loud["priority_score"] > quiet["priority_score"]
    assert loud["priority_score"] <= 1.0
    # The archived size is 400. The bonus is the fixed 4, so the score
    # cannot jump to the cap from the family alone.
    assert loud["priority_score"] < 1.0
    assert any("rumour family" in line for line in loud["priority_reasons"])
