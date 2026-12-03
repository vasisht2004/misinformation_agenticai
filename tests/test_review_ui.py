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


def _pending_card() -> dict:
    return {
        "run_id": "local-case",
        "claim": "Synthetic local-mode claim",
        "verdict": "False",
        "provisional": True,
        "needs_human": True,
        "review_status": "pending",
        "review_revision": "rev-local",
        "correction_message": "Synthetic correction for the local desk.",
        "explanation": "Record [E1].",
        "evidence": [{
            "id": "E1",
            "site": "example.test",
            "quote": "Synthetic excerpt",
            "link": "https://example.test/source",
            "stance": "refutes",
            "group_id": "one",
            "tier": 1,
        }],
        "sufficiency": {"gate": "conflicting", "reasons": ["Sources disagree"], "parts": []},
    }


def test_local_mode_without_auth_opens_review_as_local_operator(monkeypatch):
    from app import streamlit_app as app

    monkeypatch.setattr(app, "_request_hostnames", lambda: ["localhost"])
    monkeypatch.setattr(app, "_call_list_pending", lambda: [{
        "thread_id": "local-case", "priority": "Normal", "claim": "Synthetic local-mode claim",
    }])
    monkeypatch.setattr(app, "_get_card", lambda thread_id: _pending_card())
    at = AppTest.from_string("from app.streamlit_app import _page_review\n_page_review()").run()
    assert not at.exception
    assert any(item.value == "Local mode, sign-in not configured" for item in at.caption)
    assert any("Signed-in reviewer: local|operator" in item.value for item in at.caption)
    assert not any("Sign in" in item.value for item in at.info)
    assert at.text_area  # the decision form is on the page


def test_local_mode_without_auth_opens_history(monkeypatch):
    from app import streamlit_app as app

    monkeypatch.setattr(app, "_request_hostnames", lambda: ["127.0.0.1"])
    monkeypatch.setattr(app, "_history_rows", lambda: [{
        "run_id": "local-case",
        "created_at": "2026-12-03T00:00:00+00:00",
        "claim": "Synthetic local-mode claim",
        "verdict": "False",
        "confidence": 0.5,
        "decision": "human",
        "human_action": "",
        "llm_calls": 1,
        "latency_s": 1.2,
    }])
    at = AppTest.from_string("from app.streamlit_app import _page_history\n_page_history()").run()
    assert not at.exception
    assert any(item.value == "Local mode, sign-in not configured" for item in at.caption)
    assert not any("Sign in" in item.value for item in at.info)
    frame = at.dataframe[0].value
    assert "Synthetic local-mode claim" in set(frame["Claim"])


def test_local_pending_count_reads_the_queue(monkeypatch):
    from app import streamlit_app as app

    monkeypatch.setattr(app, "_request_hostnames", lambda: ["localhost"])
    monkeypatch.setattr(app, "_call_list_pending", lambda: [{"thread_id": "a"}, {"thread_id": "b"}, {"thread_id": "c"}])
    at = AppTest.from_string(
        "import streamlit as st\nfrom app.streamlit_app import _pending_count\nst.session_state['n'] = _pending_count()"
    ).run()
    assert not at.exception
    assert at.session_state["n"] == 3


def test_nonlocal_without_auth_locks_review_and_history(monkeypatch):
    from app import streamlit_app as app

    monkeypatch.setattr(app, "_request_hostnames", lambda: ["desk.example.com"])

    def unexpected_read():
        pytest.fail("case data was read before the viewer was authorized")

    monkeypatch.setattr(app, "_call_list_pending", unexpected_read)
    monkeypatch.setattr(app, "_history_rows", unexpected_read)
    review = AppTest.from_string("from app.streamlit_app import _page_review\n_page_review()").run()
    assert not review.exception
    assert any("Sign in" in item.value for item in review.info)
    assert not any("Local mode" in item.value for item in review.caption)
    assert len(review.text_area) == 0
    history = AppTest.from_string("from app.streamlit_app import _page_history\n_page_history()").run()
    assert not history.exception
    assert any("Sign in" in item.value for item in history.info)
    assert not any("Local mode" in item.value for item in history.caption)


def test_nonlocal_pending_count_stays_hidden(monkeypatch):
    from app import streamlit_app as app

    monkeypatch.setattr(app, "_request_hostnames", lambda: ["desk.example.com"])

    def unexpected_read():
        pytest.fail("the queue was counted before the viewer was authorized")

    monkeypatch.setattr(app, "_call_list_pending", unexpected_read)
    at = AppTest.from_string(
        "import streamlit as st\nfrom app.streamlit_app import _pending_count\nst.session_state['n'] = _pending_count()"
    ).run()
    assert not at.exception
    assert at.session_state["n"] == 0


def test_configured_auth_stays_locked_on_localhost(monkeypatch):
    from app import streamlit_app as app

    monkeypatch.setattr(app, "_request_hostnames", lambda: ["localhost"])
    monkeypatch.setattr(app, "_auth_configured", lambda: True)

    def unexpected_read():
        pytest.fail("local mode bypassed a configured provider")

    monkeypatch.setattr(app, "_call_list_pending", unexpected_read)
    at = AppTest.from_string("from app.streamlit_app import _page_review\n_page_review()").run()
    assert not at.exception
    assert any("Sign in" in item.value for item in at.info)
    assert not any("local|operator" in item.value for item in at.caption)


def test_loopback_host_parsing():
    from app.streamlit_app import _hostname_from_host_header, _hostname_from_url

    assert _hostname_from_url("http://localhost:8501/review") == "localhost"
    assert _hostname_from_url("http://127.0.0.1:8501/") == "127.0.0.1"
    assert _hostname_from_url("https://desk.example.com/") == "desk.example.com"
    assert _hostname_from_host_header("localhost:8501") == "localhost"
    assert _hostname_from_host_header("127.0.0.1:8501") == "127.0.0.1"
    assert _hostname_from_host_header("Desk.Example.com:443") == "desk.example.com"
    assert _hostname_from_host_header("") == ""


def test_history_requires_sign_in_before_loading_cases(monkeypatch):
    from app import streamlit_app as app

    def unexpected_read():
        pytest.fail("History queried case data before authorizing the viewer")

    monkeypatch.setattr(app, "_history_rows", unexpected_read)
    at = AppTest.from_string("from app.streamlit_app import _page_history\n_page_history()").run()
    assert not at.exception
    assert any("Sign in" in t.value for t in at.info)
