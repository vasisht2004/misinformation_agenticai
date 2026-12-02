"""Streamlit widget tests with synthetic evidence and no provider calls."""
from streamlit.testing.v1 import AppTest
from pathlib import Path
import pytest
import misinfo_agent.config as config


@pytest.fixture(autouse=True)
def restore_app_process_settings(monkeypatch):
    # App startup sets process-wide demo mode; do not leak it into graph tests.
    monkeypatch.setenv("SEARCH_CACHE_ONLY", "0")
    monkeypatch.setattr(config, "RECORD_SUBMISSIONS", config.RECORD_SUBMISSIONS)


SCRIPT = '''
import streamlit as st
from app.review_desk import case_workspace
card = {
    "run_id": "synthetic", "claim": "Synthetic bridge-date example", "verdict": "False",
    "provisional": True, "needs_human": True, "review_status": "pending", "review_revision": "abc123",
    "correction_message": "Synthetic correction already in the case.", "explanation": "Record [E1].",
    "evidence": [{"id": "E1", "site": "example.test", "quote": "Synthetic excerpt", "link": "https://example.test/source", "stance": "refutes", "group_id": "one", "tier": 1}],
    "sufficiency": {"gate": "conflicting", "reasons": ["Sources disagree"], "parts": []},
}
if st.session_state.get("complete"):
    card.update(provisional=False, needs_human=False, review_status="approved")
case_workspace(card, "synthetic", reviewer_id="fixture|reviewer", submit=lambda job: st.session_state.update(submitted=job))
'''


def test_reviewer_reads_full_case_and_prefilled_correction():
    at = AppTest.from_string(SCRIPT).run()
    assert not at.exception
    assert at.subheader[0].value == "Synthetic bridge-date example"
    assert at.text_area[0].value == "Synthetic correction already in the case."
    assert at.multiselect[0].value == []
    assert any("Sources disagree" in t.value for t in at.text)
    assert len(at.get("download_button")) == 2


def test_form_submits_revision_rationale_and_inspected_ids():
    at = AppTest.from_string(SCRIPT).run()
    at.multiselect[0].select("E1")
    at.text_area[1].set_value("I checked E1 and its date against the original record.")
    at.button[0].click().run()
    assert not at.exception
    job = at.session_state["submitted"]
    assert job["expected_revision"] == "abc123"
    assert job["evidence_ids"] == ["E1"]
    assert job["review_action"] == "approve"
    assert "reviewer_id" not in job  # actor is resolved afresh at execution


def test_completed_case_has_no_decision_form_and_allows_alert_download():
    at = AppTest.from_string(SCRIPT)
    at.session_state["complete"] = True
    at.run()
    assert not at.exception
    assert len(at.text_area) == 0
    assert len(at.get("download_button")) == 3


def test_real_review_page_fails_closed_without_secrets():
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app/streamlit_app.py"))
    at.query_params["page"] = "review"
    at.run(timeout=20)
    assert not at.exception
    assert any("Sign in" in item.value for item in at.info)
    assert len(at.text_area) == 0


def test_history_reopens_a_saved_decision_without_a_review_form(monkeypatch):
    from types import SimpleNamespace
    from app import streamlit_app as app

    run_id = "closed-bridge-case"
    rationale = "Checked the dated opening notice against the archive."
    event = {"reviewer": "fixture|reviewer", "action": "edit", "note": rationale,
             "previous_verdict": "True", "verdict": "False", "override": True,
             "inspected_evidence_ids": ["E2"]}
    card = {"run_id": run_id, "claim": "Bridge opening date", "verdict": "False",
            "review_status": "edited", "review_history": [event]}
    monkeypatch.setattr(app, "_reviewer", lambda: "fixture|reviewer")
    monkeypatch.setattr(app, "_history_rows", lambda: [card])
    monkeypatch.setattr(app, "_get_card", {run_id: card}.__getitem__)
    # AppTest does not yet expose dataframe row selection.
    monkeypatch.setattr(app.st, "dataframe",
                        lambda *a, **kw: SimpleNamespace(selection=SimpleNamespace(rows=[0])))
    at = AppTest.from_string("from app.streamlit_app import _page_history\n_page_history()").run()
    assert not at.exception
    assert any(t.value == rationale for t in at.text)
    assert any("Inspected sources: E2" in t.value for t in at.caption)
    assert any("Reviewer override recorded" in t.value for t in at.warning)
    assert not at.text_area


def test_history_requires_sign_in_before_loading_cases(monkeypatch):
    from app import streamlit_app as app

    def unexpected_read():
        pytest.fail("History queried case data before authorizing the viewer")

    monkeypatch.setattr(app, "_history_rows", unexpected_read)
    at = AppTest.from_string("from app.streamlit_app import _page_history\n_page_history()").run()
    assert not at.exception
    assert any("Sign in" in t.value for t in at.info)
