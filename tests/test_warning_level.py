"""The warning band is not a verdict.

Points are fixed. True and Other hide the band. A named office is not
a sign. A keyword family quotes a member claim. The verdict, the gate,
the confidence score, and decide stay the same when the band is present.
"""

from __future__ import annotations

import logging

import pytest

import misinfo_agent.config as config
from app import components
from misinfo_agent.assess import _confidence, _verdict
from misinfo_agent.decide import decide
from misinfo_agent.gate import gate
from misinfo_agent.ingest import ingest
from misinfo_agent.output import render
from misinfo_agent.patterns import family_for, photo_hint, reset_cache
from misinfo_agent.priority import priority
from misinfo_agent.reporting import report_markdown
from misinfo_agent.warning_level import attach, level_for, score, storyline_line


def _best(kind, verdict="False", cosine=0.9, site="boom", date="2019-04-02"):
    return {
        "match_type": kind,
        "best_match": {
            "verdict_norm": verdict,
            "dense_cos": cosine,
            "site": site,
            "date": date,
        },
    }


def test_level_thresholds():
    assert level_for(0) == "Low"
    assert level_for(1) == "Low"
    assert level_for(2) == "Medium"
    assert level_for(4) == "Medium"
    assert level_for(5) == "High"
    assert level_for(9) == "High"
    quiet = score({})
    assert quiet == {"level": "Low", "points": 0, "reasons": []}
    one = score({"red_flags": ["Urgency"]})
    assert one["level"] == "Low"
    assert one["points"] == 1
    family = score({"patterns": {"family": {"size": 4, "first_year": 2018, "n_distinct_years": 1}}})
    assert family["points"] == config.WARN_FAMILY
    assert family["level"] == "Medium"
    long = score({"patterns": {"family": {"size": 12, "first_year": 2014, "n_distinct_years": 3}}})
    assert long["points"] == config.WARN_FAMILY + config.WARN_FAMILY_LONG
    exact = score(_best("exact"))
    assert exact["points"] == config.WARN_EXACT_FALSE
    assert exact["level"] == "Medium"
    assert exact["reasons"] == ["Very similar to a claim fact-checked as false by boom in 2019"]
    high = score({**_best("exact"), "red_flags": ["Urgency"]})
    assert high["points"] == 5
    assert high["level"] == "High"
    # Similar below the bar, or a true archive row, adds nothing.
    assert score(_best("similar", cosine=config.TAU_LOW - 0.01))["points"] == 0
    assert score(_best("similar", verdict="True"))["points"] == 0
    similar = score(_best("similar", cosine=config.TAU_LOW))
    assert similar["points"] == config.WARN_SIMILAR_FALSE
    assert similar["reasons"] == ["On the same topic as a claim fact-checked as false by boom in 2019"]
    photo = score({"patterns": {"photo_hint": {"manipulation_type": "Out of context"}}})
    assert photo["points"] == config.WARN_PHOTO
    assert photo["reasons"] == ["Looks like an old photo or video reused"]
    # f13, the true Chandrayaan-3 landing: similar false hit plus a long
    # family. The year bonus is not stacked on the archive points, so
    # this stays Medium.
    landing = score(
        {
            **_best("similar", cosine=0.8, site="newschecker", date="2023-08-08"),
            "patterns": {"family": {"size": 91, "first_year": 2019, "n_distinct_years": 5}},
        }
    )
    assert landing["level"] == "Medium"
    assert landing["points"] == config.WARN_SIMILAR_FALSE + config.WARN_FAMILY


def test_wording_points_are_capped_and_name_two_signs():
    heavy = score(
        {
            "red_flags": [
                "Free money or guaranteed returns",
                "Request for personal data or payment",
                "Urgency",
                "Sensational style",
            ]
        }
    )
    assert heavy["points"] == config.WARN_WORDING_CAP
    assert heavy["reasons"] == [
        "Uses free money or guaranteed returns and request for personal data or payment"
    ]
    # Four ordinary signs still stop at the cap, and the reason names two.
    ordinary = score(
        {"red_flags": ["Urgency", "Fear or outrage", "Sensational style", "Emotional appeal"]}
    )
    assert ordinary["points"] == config.WARN_WORDING_CAP
    assert ordinary["reasons"] == ["Uses urgency and fear or outrage"]
    # Memory outranks the family, which outranks the photo. The fourth
    # group is dropped: at most three reasons.
    piled = score(
        {
            **_best("exact"),
            "red_flags": ["Urgency"],
            "patterns": {
                "family": {"size": 9, "first_year": 2011, "n_distinct_years": 4},
                "photo_hint": {"manipulation_type": "Out of context"},
            },
        }
    )
    # Exact already scored, so the family's year bonus is not added.
    assert piled["points"] == 4 + config.WARN_FAMILY + config.WARN_PHOTO + 1
    assert len(piled["reasons"]) == 3
    assert piled["reasons"][0].startswith("Very similar")
    assert piled["reasons"][1].startswith("Part of a rumour storyline fact-checked 9 times since 2011")
    assert piled["reasons"][2] == "Looks like an old photo or video reused"


def test_named_authority_is_not_a_sign_and_a_vague_phrase_is(tmp_path):
    named = ingest(
        "RBI announced that the ₹500 note remains legal tender this year.",
        db_path=tmp_path / "named.db",
    )
    assert named["style_signals"]["authority_mentions"] == []
    assert all(span.get("kind") != "authority" for span in named["style_signals"]["matched_spans"])
    vague = ingest(
        "Doctors say a hidden cure was confirmed by government sources yesterday morning.",
        db_path=tmp_path / "vague.db",
    )
    assert vague["style_signals"]["authority_mentions"] == ["doctors say", "government sources"]
    texts = [span["text"] for span in vague["style_signals"]["matched_spans"]]
    assert any(text.casefold().startswith("doctors say") for text in texts)
    # The model label stays on the stored list. The card prints it only
    # when the phrase is in the message.
    stored = ["Fake or vague authority", "Urgency"]
    hidden = render(
        {
            "verdict": "False",
            "red_flags": stored,
            "text": "RBI announced a circular.",
            "style_signals": {
                "authority_mentions": ["RBI"],
                "matched_spans": [{"kind": "authority", "label": "RBI", "text": "RBI"}],
            },
            "patterns": {"warning": {"level": "Low", "points": 0, "reasons": []}},
        }
    )["result"]
    assert hidden["warning_signs"] == stored
    hidden_html = components.card_html(components.view_model(hidden))
    assert "Fake or vague authority" not in hidden_html
    assert "RBI" not in hidden_html
    shown = render(
        {
            "verdict": "False",
            "claim": "Doctors say the cure is real.",
            "red_flags": stored,
            "text": "Doctors say the cure is real.",
            "style_signals": vague["style_signals"],
            "patterns": {"warning": {"level": "Low", "points": 1, "reasons": ["Uses Fake or vague authority"]}},
        }
    )["result"]
    assert "Fake or vague authority" in shown["warning_signs"]
    shown_html = components.card_html(components.view_model(shown))
    assert "Fake or vague authority" in shown_html
    assert "doctors say" in shown_html.casefold()
    # The score ignores the stored label when no phrase is present.
    assert score({"red_flags": ["Fake or vague authority"], "text": "RBI announced it."})["points"] == 0
    flagged = score(
        {
            "red_flags": ["Fake or vague authority"],
            "text": "Doctors say it.",
        }
    )
    assert flagged["points"] == 1
    assert flagged["reasons"] == ["Uses fake or vague authority"]


def test_keyword_family_shows_the_closest_claim():
    family = {
        "name": "rbi bans note",
        "name_source": "keywords",
        "closest_claim": "RBI will ban the ₹2000 note next week",
        "size": 8,
        "first_year": 2016,
        "n_distinct_years": 2,
        "examples": [
            {"site": "BOOM", "date": "2016-11-01", "url": "https://www.boomlive.in/example", "claim": "RBI will ban the ₹2000 note next week"}
        ],
    }
    assert storyline_line(family) == 'Recurring rumour like: "RBI will ban the ₹2000 note next week"'
    card = render(
        {
            "verdict": "Unverifiable",
            "claim": "A rumour.",
            "patterns": {
                "family": family,
                "warning": {
                    "level": "Medium",
                    "points": 2,
                    "reasons": ["Part of a rumour storyline fact-checked 8 times since 2016"],
                },
            },
        }
    )["result"]
    html = components.warning_html(components.view_model(card))
    assert "Recurring rumour like:" in html
    assert "RBI will ban the ₹2000 note next week" in html
    assert "rbi bans note" not in html
    assert "See the warning signs" in html
    assert 'target="_blank"' in html
    named = storyline_line({**family, "name_source": "gemini", "name": "Currency withdrawal rumour"})
    assert named.startswith("Recurring rumour: 'Currency withdrawal rumour'")


def test_true_and_other_hide_the_band_and_the_signs():
    warning = {"level": "High", "points": 6, "reasons": ["Uses Urgency"]}
    patterns = {
        "warning": warning,
        "family": {
            "name": "secret cure",
            "name_source": "gemini",
            "size": 3,
            "first_year": 2020,
            "examples": [{"site": "Alt News", "date": "2020-01-01", "url": "https://www.altnews.in/x"}],
        },
    }
    signals = {"matched_spans": [{"kind": "urgency", "label": "breaking", "text": "BREAKING"}]}
    for verdict in ("True", "Other"):
        card = render(
            {
                "verdict": verdict,
                "claim": "A settled sentence.",
                "red_flags": ["Urgency", "Fake or vague authority"],
                "style_signals": signals,
                "patterns": patterns,
                "text": "Doctors say this is fine.",
            }
        )["result"]
        html = components.card_html(components.view_model(card))
        assert "Warning level" not in html
        assert "See the warning signs" not in html
        assert "BREAKING" not in html
        assert "secret cure" not in html
        assert "Fake or vague authority" not in html
        report = report_markdown(card)
        assert "Warning level" not in report
    false = render(
        {
            "verdict": "False",
            "claim": "A rejected sentence.",
            "red_flags": ["Urgency"],
            "style_signals": signals,
            "patterns": patterns,
        }
    )["result"]
    html = components.card_html(components.view_model(false))
    assert "Warning level: High" in html
    assert "fl-warn-pill high" in html
    assert "BREAKING" in html
    report = report_markdown(false)
    assert "Warning level" in report
    assert "This is not the verdict." in report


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
    action = decide({**merged, "verdict": verdict, "confidence": confidence})
    return verdict, judged.get("gate"), confidence, action


def test_verdict_gate_confidence_and_decide_ignore_the_warning():
    # Same family either way. The band is the only difference. A family
    # can still move priority; that is the reach term, and it is not
    # this band.
    family = {"family_id": 8, "name": "garlic cure rumour", "size": 18}
    off = _decided(_claim_state(patterns={"family": family}))
    on = _decided(
        _claim_state(
            patterns={
                "family": family,
                "warning": {"level": "High", "points": 8, "reasons": ["Uses Urgency"]},
            }
        )
    )
    assert on == off
    assert on[0] is not None
    with_band = priority(_claim_state(patterns={"family": family, "warning": {"level": "High", "points": 9}}))
    without = priority(_claim_state(patterns={"family": dict(family)}))
    assert with_band["priority_score"] == without["priority_score"]
    assert with_band["priority"] == without["priority"]


def test_missing_pattern_files_still_score_memory_and_wording(monkeypatch, tmp_path, caplog):
    reset_cache()
    monkeypatch.setattr(config, "PATTERNS_ENABLED", True)
    missing = tuple(tmp_path / f"absent-{n}" for n in range(8))
    monkeypatch.setattr("misinfo_agent.patterns._FILES", missing)
    with caplog.at_level(logging.WARNING):
        assert family_for([1.0, 0.0, 0.0, 0.0]) is None
        assert photo_hint([1.0, 0.0, 0.0, 0.0]) is None
    state = {
        **_best("similar", cosine=0.8),
        "red_flags": ["Urgency"],
        "patterns": {},
    }
    scored = score(state)
    assert scored["level"] == "Medium"
    assert scored["points"] == config.WARN_SIMILAR_FALSE + config.WARN_SIGN
    assert "rumour storyline" not in " ".join(scored["reasons"])
    attached = attach({"patterns": {}, "red_flags": ["Urgency"]}, _best("similar", cosine=0.8))
    assert "family" not in attached
    assert attached["warning"]["points"] == scored["points"]
    reset_cache()


def test_queue_label_includes_the_level():
    row = {"priority": "High", "claim": "A rumour", "thread_id": "t1"}
    assert components.queue_case_label(row, "Medium") == "High · Warning Medium · A rumour"
    assert components.queue_case_label(row, "") == "High · A rumour"
