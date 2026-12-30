"""The fraud alert box and the priority badge on the result card.

Both are drawn from a finished run. Neither may change the verdict.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

import misinfo_agent.config as config
from app import components
from app.demo_replay import load_pinned_run
from app.examples import LINK, PHOTO, TEXT
from misinfo_agent.output import render
from misinfo_agent.warning_level import attach

ROOT = Path(__file__).resolve().parents[1]
ALERT = (
    "This looks like a scam. Do not pay or share details. "
    "If you lost money, call 1930 or report at cybercrime.gov.in."
)
SCAM_SIGNS = (
    "Free money or guaranteed returns",
    "Request for personal data or payment",
    "Suspicious link or contact",
)


def _state(claim: str, flags: list[str], verdict: str = "False", **extra) -> dict:
    """A finished run, with the warning band scored the way box 6 scores it."""
    state = {
        "claim": claim,
        "text": claim,
        "input_type": "text",
        "checkable": True,
        "red_flags": flags,
        "verdict": verdict,
        "confidence": 0.8,
        "priority": "High",
    }
    state.update(extra)
    state["patterns"] = attach(state)
    return state


def _scam(verdict: str = "False") -> dict:
    return _state(
        "Invest ₹21,000 today and earn ₹5 lakh in a week. Pay the fee at this link.",
        ["Free money or guaranteed returns", "Request for personal data or payment"],
        verdict,
    )


def _model(state: dict) -> dict:
    # Same path the page takes: box 14–15 builds the card, then the view.
    return components.view_model(state, render(state)["result"])


def test_scam_claim_shows_the_fraud_box():
    html = components.card_html(_model(_scam()))
    assert ALERT in html
    assert html.count("fl-fraud") == 1


def test_normal_claim_does_not_show_the_fraud_box():
    # Other warning signs fire here, and none of them is about money.
    state = _state(
        "Drinking hot lemon water kills coronavirus. Share this now.",
        ["Urgency", "Miracle or absolute claim", "Call to forward"],
    )
    html = components.card_html(_model(state))
    assert "Warning level" in html
    assert ALERT not in html
    assert "fl-fraud" not in html


@pytest.mark.parametrize("flag", config.RED_FLAGS)
def test_only_the_scam_signs_fire(flag):
    html = components.fraud_alert_html(_model(_state("A claim.", [flag])))
    assert (ALERT in html) == (flag in SCAM_SIGNS)


@pytest.mark.parametrize("verdict", ["False", "Misleading", "Unverifiable", "Other"])
def test_box_shows_for_verdicts_other_than_true(verdict):
    assert ALERT in components.verdict_html(_model(_scam(verdict)))


def test_true_verdict_hides_the_box():
    assert ALERT not in components.card_html(_model(_scam("True")))
    assert components.fraud_alert_html({"verdict": " true ", "red_flags": list(SCAM_SIGNS)}) == ""


def test_box_does_not_need_a_warning_band():
    # A run that failed before box 6 still carries extract's signs.
    html = components.verdict_html({"verdict": "Unverifiable", "red_flags": ["Suspicious link or contact"]})
    assert ALERT in html


def test_drawing_the_box_leaves_the_verdict_alone():
    state = _scam("Unverifiable")
    card = render(state)["result"]
    model = components.view_model(state, card)
    before = copy.deepcopy((state, card, model))
    html = components.verdict_html(model)
    assert ALERT in html
    assert (state, card, model) == before
    assert ">Unverifiable</h2>" in html


@pytest.mark.parametrize("verdict", ["False", "Misleading", "Unverifiable"])
@pytest.mark.parametrize("level", ["High", "Medium", "Low"])
def test_priority_is_separate_from_the_warning_level(verdict, level):
    state = _state("A claim.", ["Urgency"], verdict, priority=level)
    model = _model(state)
    html = components.verdict_html(model)
    badge = f"Priority: {level}"
    assert html.count(badge) == 1
    assert "Warning level: Low" in html
    # Priority is outside the rumour-pattern section that holds the badge.
    assert html.index(badge) < html.index("fl-pattern")
    assert "Priority" not in components.warning_html(model)


@pytest.mark.parametrize("verdict", ["True", "Other", None])
def test_priority_is_hidden_on_other_cards(verdict):
    assert components.priority_html({"verdict": verdict, "priority": "High"}) == ""


def test_unknown_priority_is_not_printed():
    assert components.priority_html({"verdict": "False", "priority": "<b>x</b>"}) == ""
    assert components.priority_html({"verdict": "False", "priority": ""}) == ""


def test_empty_card_priority_falls_back_to_the_state():
    model = components.view_model({"priority": "Low"}, {"verdict": "False", "priority": ""})
    assert "Priority: Low" in components.verdict_html(model)


def test_page_card_draws_both():
    # The Streamlit page, which is what a reader actually sees.
    from streamlit.testing.v1 import AppTest

    script = """
from app import components, streamlit_app as app
app._render_card(components.view_model({
    "claim": "Earn ₹5 lakh in a week.", "verdict": "False", "priority": "High",
    "confidence": 0.8, "red_flags": ["Free money or guaranteed returns"],
}))
"""
    at = AppTest.from_string(script).run(timeout=30)
    assert not at.exception
    page = "".join(item.value for item in at.markdown)
    assert ALERT in page
    assert "Priority: High" in page


def test_env_example_lists_the_vision_key_with_no_value():
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    assert "GOOGLE_VISION_API_KEY=" in lines


def test_example_cards_keep_their_verdicts():
    path = ROOT / "data" / "checkpoints.db"
    if not path.is_file():
        pytest.skip("checkpoints.db is not on this machine")
    examples = (*TEXT, *LINK, *PHOTO)
    assert len(examples) == 10
    shown = []
    for example in examples:
        loaded = load_pinned_run(example["thread_id"], path)
        model = components.view_model(loaded["state"], loaded["result"])
        html = components.verdict_html(model)
        assert model["verdict"] == example["expected"], example["title"]
        label, _kind = components._verdict_kind(model["verdict"], model["gate"], model["refute_kind"])
        assert f">{components.esc(label)}</h2>" in html
        assert ("Priority: " in html) == (example["expected"] != "True")
        if ALERT in html:
            shown.append(example["title"])
    assert shown == ["Nirmala investment"]
