"""Evidence-first review workspace, using native accessible Streamlit controls."""
from __future__ import annotations

import streamlit as st

from misinfo_agent.reporting import (CONFIDENCE_NOTE, alert_allowed, alert_text,
                                    report_json, report_markdown, safe_url)


def downloads(card: dict, *, key: str = "report") -> None:
    st.caption("Reports include claims and source excerpts. Review the contents before sharing.")
    left, right = st.columns(2)
    with left:
        st.download_button("Download evidence report", report_markdown(card), "evidence-report.md",
                           "text/markdown", key=f"{key}_md", use_container_width=True)
    with right:
        st.download_button("Download structured report", report_json(card), "evidence-report.json",
                           "application/json", key=f"{key}_json", use_container_width=True)
    if alert_allowed(card):
        st.download_button("Download approved correction", alert_text(card), "reviewed-correction.txt",
                           "text/plain", key=f"{key}_alert", use_container_width=True)
    else:
        st.caption("An approved, decided review is required to export a correction as an alert.")
    st.caption("Downloads only. No message has been sent.")


def sufficiency(card: dict) -> None:
    report = card.get("sufficiency") or {}
    st.subheader("Why the evidence gate stopped here")
    st.write(str(report.get("gate") or "Not recorded").replace("_", " ").title())
    for reason in report.get("reasons") or []:
        st.text(str(reason))
    parts = report.get("parts") or []
    if parts:
        st.dataframe([{"Claim part": p.get("text"), "Role": "Core" if p.get("core") else "Detail",
                       "Gate status": p.get("status"), "Evidence": ", ".join(p.get("evidence_ids") or [])}
                      for p in parts], hide_index=True, use_container_width=True)
    st.caption(report.get("inventory_note") or "No gate inventory recorded.")
    notes = report.get("assessment_notes") or []
    if notes:
        with st.expander("How the explanation was checked"):
            for note in notes:
                st.text(str(note))
            st.caption("Citation checks validate references, not whether the source proves the sentence.")


def case_workspace(card: dict, thread_id: str, *, reviewer_id: str, submit) -> None:
    """submit receives a job; authentication is rechecked when it is executed."""
    st.caption("REVIEW DESK / CASE RECORD")
    st.subheader(card.get("claim") or "Claim details unavailable")
    pending = bool(card.get("needs_human") or card.get("provisional"))
    if pending:
        st.warning("Provisional assessment · inspect the sources before recording a decision.")
    else:
        st.success("Review recorded · the audit history retains the decision.")
    if card.get("persistence_warning"):
        st.warning(card["persistence_warning"])
    a, b, c = st.columns(3)
    a.metric("Proposed verdict" if pending else "Reviewed verdict", card.get("verdict") or "Undecided")
    b.metric("Evidence records", len(card.get("evidence") or []))
    c.metric("Review status", str(card.get("review_status") or "pending").replace("_", " ").title())
    st.caption(CONFIDENCE_NOTE)
    if card.get("review_reason"):
        st.info(str(card["review_reason"]))
    evidence_tab, decision_tab, report_tab = st.tabs(["1 · Inspect evidence", "2 · Record decision", "3 · Report & history"])
    with evidence_tab:
        st.subheader("Automated assessment")
        st.text(card.get("explanation") or "No explanation was recorded.")
        if card.get("human_edited"):
            st.caption("This is the original automated explanation. The reviewer’s correction and rationale appear in the record.")
        for caveat in card.get("caveats") or []:
            st.warning(str(caveat))
        sufficiency(card)
        st.subheader("Source material")
        st.caption("Check the original passage, date, context and source independence. Selecting an ID below records your attestation; it does not prove that the source was opened.")
        for row in card.get("evidence") or []:
            with st.container(border=True):
                st.write(f"{row.get('id', '')} · {row.get('site') or 'Unknown source'}")
                st.caption(f"{row.get('stance') or 'No stance'} · {row.get('date') or 'Undated'} · Tier {row.get('tier') or 'unknown'} · Group {row.get('group_id') or 'unknown'}")
                st.code(str(row.get("quote") or "No excerpt recorded."), language=None, wrap_lines=True)
                url = safe_url(row.get("link") or row.get("url"))
                if url:
                    st.link_button("Open original source", url)
        seen = card.get("seen_before") or {}
        if seen:
            with st.container(border=True):
                st.write("C1 · Archived fact-check")
                st.text(seen.get("claim") or "")
                url = safe_url(seen.get("link"))
                if url:
                    st.link_button("Open archived fact-check", url)
    with decision_tab:
        if not pending:
            st.info("This case is complete. Start a fresh check if new evidence changes the claim.")
        else:
            st.caption("Signed-in reviewer: " + reviewer_id)
            prefix = f"review_{thread_id}_{card.get('review_revision', '')[:12]}"
            options = [str(r["id"]) for r in card.get("evidence") or [] if r.get("id")]
            if any(r.get("id") == "C1" for r in card.get("citations") or []):
                options.append("C1")
            with st.form(prefix):
                action = st.selectbox("Decision", ["Approve", "Revise", "Reject", "Request evidence"])
                selected = st.multiselect("Sources I inspected", sorted(set(options)))
                st.caption("Choose only sources whose content and provenance you checked.")
                verdicts = ["True", "False", "Misleading", "Unverifiable", "Other"]
                initial = card.get("verdict") if card.get("verdict") in verdicts else "Unverifiable"
                verdict = st.selectbox("Verdict for a revision", verdicts, index=verdicts.index(initial))
                correction = st.text_area("Reviewed correction for a revision", str(card.get("correction_message") or ""), height=120)
                note = st.text_area("Rationale or specific evidence needed", height=120,
                                    help="20 characters minimum. Cite evidence IDs, explain contradictions and identify what remains unknown.")
                override = st.checkbox("I confirm a change to the proposed verdict or an override of an unresolved evidence gate.")
                st.caption("Request evidence retains the case in the queue for further research. It does not trigger paid searches.")
                saved = st.form_submit_button("Record review", type="primary", use_container_width=True)
            if saved:
                submit({"page": "review", "action": "review", "thread_id": thread_id,
                        "review_action": {"Approve": "approve", "Revise": "edit", "Reject": "reject", "Request evidence": "more_evidence"}[action],
                        "verdict": verdict, "correction": correction, "note": note,
                        "expected_revision": card.get("review_revision"), "evidence_ids": selected, "override": override})
    with report_tab:
        downloads(card, key=f"case_{thread_id}")
        review_history(card)


def review_history(card: dict) -> None:
    st.subheader("Review history")
    events = card.get("review_history") or []
    if not events:
        st.caption("No reviewer decision has been recorded yet.")
    for event in reversed(events):
        with st.container(border=True):
            st.write(str(event.get("action") or "").replace("_", " ").title())
            st.caption(f"{event.get('created_at', '')} · {event.get('reviewer', '')}")
            st.text(event.get("note") or "")
            st.caption(f"Verdict: {event.get('previous_verdict') or 'Undecided'} → {event.get('verdict') or 'Undecided'}")
            st.caption("Inspected sources: " + (", ".join(event.get("inspected_evidence_ids") or []) or "None"))
            if event.get("override"):
                st.warning("Reviewer override recorded")
