"""Review integrity, crash recovery and exports. No corpus or provider credentials."""
from copy import deepcopy
from types import SimpleNamespace
import json
import sqlite3

import pandas as pd
import pytest

from misinfo_agent import review
from misinfo_agent.output import render
from misinfo_agent.review_access import reviewer_identity
from misinfo_agent.review_store import sync_projections
from misinfo_agent.reporting import alert_text, public_report, report_markdown, sufficiency_report


@pytest.fixture
def case(tmp_path, monkeypatch):
    state = {"claim": "A bridge opened in 2024", "verdict": "False", "confidence": .82,
             "explanation": "The official record dates it to 2023 [E1].",
             "true_version": "The bridge opened in 2023 [E1].", "correction_message": "The bridge opened in 2023.",
             "gate": "sufficient", "gate_reasons": ["A1 refuted by the dated official record"],
             "atomic_status": {"A1": "refuted"},
             "atomic_claims": [{"id": "A1", "text": "The bridge opened in 2024", "core": True}],
             "evidence": [{"id": "E1", "atomic_id": "A1", "group_id": "original-record", "tier": 1,
                           "netloc": "office.example", "quote": "The bridge opened in 2023.",
                           "url": "https://office.example/record", "stance": "refutes", "date": "2023-01-01"}],
             "citations": ["E1"], "decision": "alert", "needs_human": True, "provisional": True,
             "review_status": "pending", "alert_pending_approval": True,
             "run_marks": {"run_id": "case-1"}, "raw_input": "PRIVATE UPLOAD", "human": {}}
    state["result"] = render(state)["result"]
    state["result"]["cost"] = {"llm_calls": 3, "searches": 2}
    class Graph:
        fail = False
        def get_state(self, config):
            return SimpleNamespace(values=deepcopy(state))
        def update_state(self, config, updates):
            if self.fail:
                raise OSError("simulated checkpoint failure")
            state.update(deepcopy(updates))
    graph = Graph()
    monkeypatch.setattr(review, "_graph", lambda *args: graph)
    db = tmp_path / "audit.db"
    review._write_pending(db, "case-1", review._summary(state))
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE runs (run_id TEXT PRIMARY KEY, verdict TEXT, human_action TEXT, llm_calls INTEGER, latency_s REAL)")
        conn.execute("INSERT INTO runs VALUES ('case-1', 'False', '', 3, 12.5)")
    kwargs = {"db_path": db, "checkpoint_path": tmp_path / "checkpoints.db", "additions_path": tmp_path / "additions.parquet"}
    def card():
        return review.get_card("case-1", **kwargs)
    def decide(action="approve", **extra):
        args = {"reviewer_id": "issuer|person", "note": "Inspected E1 in context and checked the original dated record.",
                "evidence_ids": ["E1"], "expected_revision": card()["review_revision"]}
        args.update(extra)
        return review.apply_review("case-1", action, **args, **kwargs)
    return SimpleNamespace(state=state, graph=graph, db=db, kwargs=kwargs, card=card, decide=decide)


def test_approval_records_actor_sources_and_preserves_original_run_cost(case):
    before = case.card()
    result = case.decide()
    assert result["review_status"] == "approved"
    assert result["cost"] == before["cost"]
    assert review.list_pending(case.db) == []
    assert case.card()["review_history"][0]["reviewer"] == "issuer|person"
    assert case.card()["review_history"][0]["inspected_evidence_ids"] == ["E1"]
    with sqlite3.connect(case.db) as conn:
        assert conn.execute("SELECT llm_calls, latency_s FROM runs").fetchone() == (3, 12.5)
    assert "Reviewed fact-check: False" in alert_text(result)


@pytest.mark.parametrize("extra,match", [
    ({"reviewer_id": ""}, "identity"), ({"expected_revision": "old"}, "changed"),
    ({"expected_revision": ""}, "revision"), ({"note": "ok"}, "20"),
    ({"evidence_ids": []}, "Attest"), ({"evidence_ids": ["E999"]}, "not part"),
    ({"evidence_ids": "E1"}, "list"),
])
def test_invalid_review_does_not_mutate(case, extra, match):
    before = case.card()["review_revision"]
    with pytest.raises(ValueError, match=match):
        case.decide(**extra)
    assert case.card()["review_revision"] == before
    assert len(review.list_pending(case.db)) == 1
    assert case.card()["review_history"] == []


def test_new_evidence_invalidates_open_form(case):
    revision = case.card()["review_revision"]
    case.state["evidence"][0]["quote"] = "A corrected source passage"
    with pytest.raises(ValueError, match="changed"):
        case.decide(expected_revision=revision)


def test_double_submission_is_rejected_and_no_duplicate_memory(case):
    rev = case.card()["review_revision"]
    case.decide(expected_revision=rev)
    with pytest.raises(ValueError, match="no longer pending"):
        case.decide(expected_revision=rev)
    sync_projections(**case.kwargs)
    assert len(pd.read_parquet(case.kwargs["additions_path"])) == 1


def test_rejection_clears_previous_correction_and_cannot_export_alert(case):
    result = case.decide("reject", evidence_ids=[])
    assert result["verdict"] == "Unverifiable"
    assert not result["true_version"]
    assert "2023" not in result["correction_message"]
    with pytest.raises(ValueError):
        alert_text(result)
    assert not case.kwargs["additions_path"].exists()


def test_revision_requires_explicit_override_and_valid_verdict(case):
    with pytest.raises(ValueError, match="valid verdict"):
        case.decide("edit", verdict="Probably true", correction="Something")
    with pytest.raises(ValueError, match="override"):
        case.decide("edit", verdict="True", correction="The corrected source confirms 2024.")
    result = case.decide("edit", verdict="True", correction="The corrected source confirms 2024.", override=True)
    assert result["human_edited"] and not result["true_version"]
    assert result["review_history"][0]["override"] is True
    assert result["review_history"][0]["previous_verdict"] == "False"
    assert result["review_history"][0]["verdict"] == "True"
    assert "Original automated evidence analysis" in report_markdown(result)
    assert pd.read_parquet(case.kwargs["additions_path"]).iloc[0]["true_version"] == result["correction_message"]


def test_request_evidence_retains_queue_and_history(case):
    first = case.decide("more_evidence", evidence_ids=[], note="Find the original dated opening notice before this can be decided.")
    assert first["provisional"] and first["needs_human"]
    assert first["review_status"] == "evidence_requested"
    assert len(review.list_pending(case.db)) == 1
    with pytest.raises(ValueError):
        alert_text(first)
    second = case.decide("reject", evidence_ids=[], note="No further source was located; the claim remains unverified.")
    assert len(second["review_history"]) == 2


def test_checkpoint_failure_keeps_durable_decision_and_recovers(case):
    case.graph.fail = True
    result = case.decide()
    assert result["persistence_warning"]
    assert case.card()["review_status"] == "approved"
    assert case.card()["persistence_warning"]
    assert not review.list_pending(case.db)
    case.graph.fail = False
    assert sync_projections(**case.kwargs) == 1
    assert sync_projections(**case.kwargs) == 0
    assert case.state["review_status"] == "approved"
    assert not case.card().get("persistence_warning")
    assert len(pd.read_parquet(case.kwargs["additions_path"])) == 1


def test_parquet_failure_after_checkpoint_is_retryable(case, monkeypatch):
    from misinfo_agent import audit
    original = audit._append_addition
    monkeypatch.setattr(audit, "_append_addition", lambda *args: (_ for _ in ()).throw(OSError("disk busy")))
    result = case.decide()
    assert result["persistence_warning"]
    assert case.state["review_status"] == "approved"
    monkeypatch.setattr(audit, "_append_addition", original)
    assert sync_projections(**case.kwargs) == 1
    assert len(pd.read_parquet(case.kwargs["additions_path"])) == 1


def test_review_events_cannot_be_rewritten(case):
    case.decide()
    with sqlite3.connect(case.db) as conn:
        for sql in ("DELETE FROM review_events", "UPDATE review_events SET created_at='changed'"):
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                conn.execute(sql)


def test_report_excludes_private_fields_and_disables_pending_alert(case):
    card = {**case.card(), "raw_input": "SECRET", "human": {"reviewer": "PRIVATE ID"}}
    exported = json.dumps(public_report(card))
    assert "SECRET" not in exported and "PRIVATE ID" not in exported
    assert public_report(card)["delivery_status"] == "not_sent"
    assert not public_report(card)["alert_export_allowed"]
    assert "PROVISIONAL" in report_markdown(card)


def test_evidence_request_note_stays_in_private_case(case):
    note = "Contact the archive using the reviewer's private reference CC-127."
    case.decide("more_evidence", note=note, evidence_ids=[])
    saved = case.card()
    assert saved["review_history"][-1]["note"] == note
    report = public_report(saved)
    assert report["review_status"] == "evidence_requested"
    assert report["sufficiency"]["reasons"] == case.state["gate_reasons"]
    assert note not in json.dumps(report)
    assert note not in report_markdown(saved)


@pytest.mark.parametrize(("value", "expected"), [(0, "0"), (0.0, "0.0"), (None, "Not recorded")])
def test_markdown_confidence_distinguishes_zero_from_missing(value, expected):
    assert f"**Confidence:** {expected}." in report_markdown({"confidence": value})


def test_hostile_text_and_urls_are_inert_in_export(case):
    card = case.card()
    card["claim"] = '<script>alert(1)</script> [click](javascript:alert(1))'
    card["evidence"][0]["link"] = "javascript:alert(1)"
    text = report_markdown(card)
    assert "<script>" not in text
    assert "[click](" not in text
    assert public_report(card)["evidence"][0]["link"] == ""


def test_sufficiency_is_an_explanation_not_a_redecision(case):
    state = deepcopy(case.state)
    state["evidence"].append({**state["evidence"][0], "id": "E2"})
    state["gate"] = "conflicting"
    state["gate_reasons"] = ["Credible sources disagree; review required"]
    report = sufficiency_report(state)
    assert report["evidence_count"] == 2 and report["source_groups_observed"] == 1
    assert report["gate"] == "conflicting"
    assert report["parts"][0]["status"] == "refuted"
    assert report["reasons"] == state["gate_reasons"]
    assert "excluded evidence" in report["inventory_note"]


@pytest.mark.parametrize("claims", [{}, {"is_logged_in": True, "email": "allowed@example.com"},
    {"is_logged_in": True, "iss": "issuer", "sub": "person", "exp": 99},
    {"is_logged_in": True, "iss": "wrong", "sub": "person", "exp": 200},
    {"is_logged_in": True, "iss": "issuer", "sub": "person", "exp": float('nan')}])
def test_review_auth_fails_closed(claims):
    with pytest.raises(PermissionError):
        reviewer_identity(claims, ["issuer|person"], now=100)


def test_review_auth_uses_stable_identity():
    assert reviewer_identity({"is_logged_in": True, "iss": "issuer", "sub": "person", "exp": 200},
                             ["issuer|person"], now=100) == "issuer|person"


def test_concurrent_reviewers_cannot_both_complete_the_same_case(case):
    from concurrent.futures import ThreadPoolExecutor
    rev = case.card()["review_revision"]
    def attempt(actor):
        try:
            return case.decide(reviewer_id=actor, expected_revision=rev)["review_status"]
        except ValueError:
            return "refused"
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(attempt, ["issuer|one", "issuer|two"]))
    assert sorted(outcomes) == ["approved", "refused"]
    assert len(case.card()["review_history"]) == 1


def test_retry_after_parquet_write_does_not_duplicate_approved_row(case, monkeypatch):
    from misinfo_agent import audit
    original = audit._append_addition
    def write_then_fail(path, state):
        original(path, state)
        raise OSError("crashed after parquet rename")
    monkeypatch.setattr(audit, "_append_addition", write_then_fail)
    assert case.decide()["persistence_warning"]
    monkeypatch.setattr(audit, "_append_addition", original)
    sync_projections(**case.kwargs)
    assert len(pd.read_parquet(case.kwargs["additions_path"])) == 1
