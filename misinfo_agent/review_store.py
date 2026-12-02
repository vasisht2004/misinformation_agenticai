"""Durable review events with recoverable checkpoint/memory projections.

The audit DB is authoritative. A single SQLite transaction records the event,
updates the run summary, and closes (or retains) the queue entry. Checkpoints
and the parquet addition are projections, retried without duplicate additions.
This is not an ACID transaction across SQLite and parquet files.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from misinfo_agent.output import render

class ReviewValidationError(ValueError):
    """Actionable, safe-to-display review validation failure."""


VERDICTS = {"True", "False", "Misleading", "Unverifiable", "Other"}


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))


def revision(state: dict) -> str:
    # All decision inputs, including gate details, but not raw private uploads or
    # process-local counters. A fresh evidence/gate result invalidates the form.
    keys = ("claim", "atomic_claims", "evidence", "gate", "gate_reasons", "atomic_status",
            "verdict", "confidence", "explanation", "true_version", "correction_message",
            "human", "review_status", "provisional", "best_match", "image_provenance",
            "image_consistency", "decision", "decision_reasons", "caveats", "needs_human",
            "alert_pending_approval", "atomic_results", "rounds", "errors")
    return hashlib.sha256(_json({k: state.get(k) for k in keys}).encode()).hexdigest()


def ensure(conn: sqlite3.Connection) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS review_events (
        sequence INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT NOT NULL UNIQUE,
        thread_id TEXT NOT NULL, created_at TEXT NOT NULL, before_revision TEXT NOT NULL,
        updates_json TEXT NOT NULL, card_json TEXT NOT NULL)""")
    conn.execute("CREATE INDEX IF NOT EXISTS review_events_thread ON review_events(thread_id, sequence)")
    conn.execute("""CREATE TABLE IF NOT EXISTS review_projections (
        event_id TEXT PRIMARY KEY, done INTEGER NOT NULL DEFAULT 0)""")
    for action in ("UPDATE", "DELETE"):
        conn.execute(f"""CREATE TRIGGER IF NOT EXISTS review_events_no_{action.lower()}
            BEFORE {action} ON review_events BEGIN
            SELECT RAISE(ABORT, 'review events are append-only'); END""")


def latest(conn, thread_id):
    exists = conn.execute("SELECT 1 FROM sqlite_master WHERE name='review_events'").fetchone()
    if not exists:
        return None
    row = conn.execute("SELECT event_id, before_revision, updates_json, card_json FROM review_events WHERE thread_id=? ORDER BY sequence DESC LIMIT 1", (thread_id,)).fetchone()
    if not row:
        return None
    return {"event_id": row[0], "before_revision": row[1], "updates": json.loads(row[2]), "card": json.loads(row[3])}


def effective_state(state: dict, event: dict | None) -> dict:
    if event and (revision(state) == event["before_revision"] or
                  (state.get("human") or {}).get("event_id") == event["event_id"]):
        return {**state, **event["updates"]}
    return state


def card_for(state: dict, conn, thread_id: str) -> dict:
    event = latest(conn, thread_id)
    effective = effective_state(state, event)
    card = render(effective)["result"]
    # Reading a report must not invent a new call count from process globals.
    previous = event["card"] if event and effective is not state else state.get("result") or {}
    if "cost" in previous:
        card["cost"] = previous["cost"]
    card["review_revision"] = revision(effective)
    card["review_history"] = history(conn, thread_id)
    if event and effective is not state:
        pending = conn.execute("SELECT done FROM review_projections WHERE event_id=?", (event["event_id"],)).fetchone()
        if pending and not pending[0]:
            card["persistence_warning"] = "Review saved in the audit database. Checkpoint/memory synchronization needs an operator retry."
    return card


def history(conn, thread_id: str) -> list[dict]:
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='review_events'").fetchone():
        return []
    rows = conn.execute("SELECT updates_json FROM review_events WHERE thread_id=? ORDER BY sequence", (thread_id,))
    return [json.loads(row[0]).get("human", {}) for row in rows]


def record(thread_id, action, *, reviewer_id, expected_revision, evidence_ids,
           note, verdict=None, correction=None, override=False,
           checkpoint_path=None, db_path=None, additions_path=None):
    from misinfo_agent import review

    if not isinstance(reviewer_id, str) or not reviewer_id.strip():
        raise ReviewValidationError("An authenticated reviewer identity is required.")
    if not expected_revision:
        raise ReviewValidationError("Reload the case before reviewing; its revision is required.")
    if action not in {"approve", "edit", "reject", "more_evidence"}:
        raise ReviewValidationError("Choose approve, edit, reject, or more_evidence.")
    note = " ".join(str(note or "").split())
    if not 20 <= len(note) <= 8000:
        raise ReviewValidationError("Explain the review in 20–8000 characters.")
    if isinstance(evidence_ids, (str, bytes)):
        raise ReviewValidationError("Select evidence IDs as a list.")
    inspected = sorted(set(str(i) for i in (evidence_ids or [])))
    path = review._audit_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path, timeout=15) as conn:
        ensure(conn)
        conn.commit()
        conn.execute("BEGIN IMMEDIATE")
        review._ensure_pending(conn)
        if conn.execute("SELECT 1 FROM review_events e JOIN review_projections p USING(event_id) WHERE e.thread_id=? AND p.done=0", (thread_id,)).fetchone():
            raise ReviewValidationError("A saved review needs checkpoint synchronization. Ask the operator to retry synchronization first.")
        if not conn.execute("SELECT 1 FROM pending_reviews WHERE thread_id=?", (thread_id,)).fetchone():
            raise ReviewValidationError("This case is no longer pending. Reload the review desk.")
        state = review._load_thread(thread_id, checkpoint_path, db_path, additions_path)
        state = effective_state(state, latest(conn, thread_id))
        if revision(state) != expected_revision:
            raise ReviewValidationError("This case changed since you opened it. Reload and inspect it again.")
        known = {str(r.get("id")) for r in state.get("evidence", []) if isinstance(r, dict) and r.get("id")}
        if state.get("route") == "reuse_prior" and state.get("best_match"):
            known.add("C1")
        if set(inspected) - known:
            raise ReviewValidationError("An inspected evidence ID is not part of this case.")
        chosen_verdict = verdict if action == "edit" else state.get("verdict")
        if action in {"approve", "edit"}:
            if chosen_verdict not in VERDICTS:
                raise ReviewValidationError("Choose a valid verdict before approving.")
            if chosen_verdict in {"True", "False", "Misleading"} and not inspected:
                raise ReviewValidationError("Attest at least one inspected source for a decided verdict.")
            is_override = (chosen_verdict != state.get("verdict") or
                           (chosen_verdict in {"True", "False", "Misleading"} and
                            state.get("gate") != "sufficient" and state.get("route") != "reuse_prior"))
            if is_override and (not override or len(note) < 40):
                raise ReviewValidationError("Confirm the override and explain it in at least 40 characters.")
        else:
            is_override = False
        if action == "edit" and chosen_verdict in {"True", "False", "Misleading"} and not str(correction or "").strip():
            raise ReviewValidationError("Write the reviewed correction for a decided verdict.")
        created = datetime.now(timezone.utc).isoformat()
        event_id = str(uuid.uuid4())
        human = {"status": "pending" if action == "more_evidence" else "done",
                 "reviewer": reviewer_id.strip(), "action": action, "note": note,
                 "inspected_evidence_ids": inspected, "override": is_override,
                 "created_at": created, "event_id": event_id,
                 "previous_verdict": state.get("verdict"), "verdict": chosen_verdict if action in {"approve", "edit"} else ("Unverifiable" if action == "reject" else state.get("verdict")),
                 "previous_review_status": state.get("review_status") or "pending"}
        updates = {"human": human, "human_action": action, "human_edited": action == "edit", "note": note,
                   "provisional": action == "more_evidence", "needs_human": action == "more_evidence",
                   "alert_pending_approval": action == "more_evidence" and state.get("decision") == "alert",
                   "review_status": {"approve": "approved", "edit": "edited", "reject": "rejected", "more_evidence": "evidence_requested"}[action],
                   "review_reason": note if action == "more_evidence" else ""}
        if action == "edit":
            updates.update(verdict=chosen_verdict, correction_message=" ".join(str(correction or "").split()), true_version="")
        if action == "reject":
            updates.update(verdict="Unverifiable", true_version="", correction_message="This claim has not been verified. Do not forward it as established fact.", what_we_found=state.get("explanation") or "")
        merged = {**state, **updates}
        card = render(merged)["result"]
        card["cost"] = (state.get("result") or {}).get("cost", card.get("cost", {}))
        card["review_revision"] = revision(merged)
        updates["result"] = card
        conn.execute("INSERT INTO review_events(event_id, thread_id, created_at, before_revision, updates_json, card_json) VALUES (?, ?, ?, ?, ?, ?)",
                     (event_id, thread_id, created, expected_revision, _json(updates), _json(card)))
        conn.execute("INSERT INTO review_projections(event_id) VALUES (?)", (event_id,))
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='runs'").fetchone():
            conn.execute("UPDATE runs SET verdict=?, human_action=? WHERE run_id=?", (str(merged.get("verdict") or ""), action, thread_id))
        if action == "more_evidence":
            conn.execute("UPDATE pending_reviews SET reason=? WHERE thread_id=?", (note, thread_id))
        else:
            conn.execute("DELETE FROM pending_reviews WHERE thread_id=?", (thread_id,))
        card["review_history"] = history(conn, thread_id)
    # The durable decision is committed. A projection failure must not invite
    # duplicate approval; the result explicitly says that a retry is needed.
    try:
        sync_projections(checkpoint_path=checkpoint_path, db_path=db_path, additions_path=additions_path)
    except Exception:
        import logging
        logging.getLogger(__name__).exception("Review saved; projection retry required")
        card["persistence_warning"] = "Review saved in the audit database. Checkpoint/memory synchronization needs an operator retry."
    return card


def sync_projections(*, checkpoint_path=None, db_path=None, additions_path=None) -> int:
    """Operator-safe recovery; repeated calls do not duplicate memory additions."""
    from misinfo_agent import review
    from misinfo_agent.audit import _append_addition
    import misinfo_agent.config as config

    path = review._audit_path(db_path)
    if not path.exists():
        return 0
    with sqlite3.connect(path, timeout=15) as conn:
        ensure(conn)
        conn.commit()
        conn.execute("BEGIN IMMEDIATE")
        pending = conn.execute("""SELECT e.event_id, e.thread_id, e.updates_json, e.before_revision
            FROM review_events e JOIN review_projections p USING(event_id)
            WHERE p.done=0 ORDER BY e.sequence""").fetchall()
        for event_id, thread_id, payload, before in pending:
            updates = json.loads(payload)
            state = review._load_thread(thread_id, checkpoint_path, db_path, additions_path)
            if revision(state) != before and (state.get("human") or {}).get("event_id") != event_id:
                raise ReviewValidationError("Checkpoint changed outside the review workflow; reconcile before retrying.")
            review._graph(checkpoint_path, db_path, additions_path).update_state({"configurable": {"thread_id": thread_id}}, updates)
            merged = {**state, **updates}
            if updates["human_action"] in {"approve", "edit"}:
                target = Path(additions_path) if additions_path else config.DATA_DIR / "memory_additions.parquet"
                _append_addition(target, merged)
            conn.execute("UPDATE review_projections SET done=1 WHERE event_id=?", (event_id,))
    return len(pending)
