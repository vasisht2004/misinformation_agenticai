"""Read-only, versioned reports. Never rerun the gate or invent confidence."""
from __future__ import annotations

import html
import json
import re
from urllib.parse import urlsplit

CONFIDENCE_NOTE = "Heuristic confidence score; not a calibrated probability of truth."


def safe_url(value: object) -> str:
    text = str(value or "").strip()
    try:
        parts = urlsplit(text)
        if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password:
            return ""
        if any(ch.isspace() or ord(ch) < 32 for ch in text):
            return ""
        return text
    except ValueError:
        return ""


def sufficiency_report(state: dict) -> dict:
    """Expose the existing gate's reasons; inventory is not a second verdict."""
    rows = [r for r in state.get("evidence", []) if isinstance(r, dict)]
    atomics = [a for a in state.get("atomic_claims", []) if isinstance(a, dict)]
    statuses = state.get("atomic_status") or {}
    # Some persisted states use a list of status records.
    if isinstance(statuses, list):
        statuses = {str(r.get("atomic_id") or r.get("id")): r.get("status") for r in statuses if isinstance(r, dict)}
    groups = {str(r.get("group_id") or r.get("group") or r.get("id")) for r in rows}
    parts = []
    for a in atomics:
        aid = str(a.get("id") or "")
        status = statuses.get(aid, "not_evaluated")
        if isinstance(status, dict):
            status = status.get("status") or "not_evaluated"
        parts.append({"id": aid, "text": a.get("text") or "", "core": bool(a.get("core")),
                      "checkable": a.get("checkable", True), "status": status,
                      "evidence_ids": [str(r.get("id")) for r in rows if str(r.get("atomic_id") or "A1") == aid]})
    return {"gate": state.get("gate") or "not_run", "rounds": state.get("rounds") or 0,
            "reasons": list(state.get("gate_reasons") or []), "parts": parts,
            "evidence_count": len(rows), "source_groups_observed": len(groups),
            "inventory_note": "Observed rows/groups include excluded evidence. The gate reasons, not these totals, determine sufficiency.",
            "assessment_notes": list(state.get("assess_notes") or [])}


def alert_allowed(card: dict) -> bool:
    return (card.get("review_status") in {"approved", "edited"}
            and not card.get("provisional") and not card.get("needs_human")
            and not card.get("alert_pending_approval")
            and card.get("verdict") in {"True", "False", "Misleading"}
            and bool(str(card.get("correction_message") or "").strip()))


def public_report(card: dict) -> dict:
    """Explicit whitelist: no raw uploads, local paths, keys, reviewer identity, or model_lean.

    model_lean stays on the state and the audit row for evaluation. It is
    Gemini's guess from memory, so the Markdown and JSON downloads omit it.
    """
    keys = ("run_id", "claim", "verdict", "confidence", "explanation", "true_version",
            "what_we_found", "correction_message", "provisional", "needs_human", "review_status",
            "review_reason", "alert_pending_approval", "human_edited", "caveats", "sufficiency", "parts", "search_status")
    report = {key: card.get(key) for key in keys}
    # Evidence requests copy the reviewer's private task into review_reason.
    # Older saved cards have that same shape. Keep the public status and
    # machine-generated gate reasons, but never export the task itself.
    if card.get("review_status") == "evidence_requested" or card.get("human_action") == "more_evidence":
        report["review_reason"] = ""
    report.update(schema_version="1.0", confidence_note=CONFIDENCE_NOTE,
                  alert_export_allowed=alert_allowed(card), delivery_status="not_sent")
    report["evidence"] = []
    for row in card.get("evidence", []):
        if not isinstance(row, dict):
            continue
        entry = {key: row.get(key) for key in ("id", "atomic_id", "tier", "stance", "group_id")}
        entry.update(site=row.get("site") or row.get("netloc") or "",
                     date=row.get("date") or row.get("published_date") or "",
                     quote=row.get("quote") or row.get("display_quote") or "",
                     link=safe_url(row.get("link") or row.get("url")))
        report["evidence"].append(entry)
    report["citations"] = [{"id": r.get("id"), "site": r.get("site"), "link": safe_url(r.get("link"))}
                           for r in card.get("citations", []) if isinstance(r, dict)]
    return report


def _warning_lines(card: dict) -> list[str]:
    """The band and its details, only when the card is allowed to show them.

    True and Other omit the section entirely. The sentences are escaped
    the same way as the rest of the report.
    """
    from misinfo_agent.warning_level import WARNING_FOOTER, show_warning, storyline_line

    if not show_warning(card.get("verdict")):
        return []
    warning = card.get("warning") if isinstance(card.get("warning"), dict) else None
    if not warning or not str(warning.get("level") or "").strip():
        return []
    lines = [f"**Warning level:** {_text(warning.get('level'))}", ""]
    for reason in list(warning.get("reasons") or [])[:3]:
        text = str(reason or "").strip()
        if text:
            lines.append(f"- {_text(text)}")
    if len(lines) > 2:
        lines.append("")
    detail = card.get("suspicious") if isinstance(card.get("suspicious"), dict) else {}
    for row in detail.get("warning_signs") or []:
        if not isinstance(row, dict):
            continue
        quote = str(row.get("text") or "").strip()
        label = str(row.get("label") or "").strip()
        if quote:
            lines.append(f"- {_text(label)}: “{_text(quote)}”")
    family = detail.get("family") if isinstance(detail.get("family"), dict) else None
    line = storyline_line(family)
    if line:
        lines.append(f"- {_text(line)}")
    for row in list((family or {}).get("examples") or [])[:2]:
        if not isinstance(row, dict):
            continue
        site = str(row.get("site") or "").strip() or "Fact-check"
        when = str(row.get("date") or "").strip()
        label = f"{site}, {when}" if when else site
        link = safe_url(row.get("url"))
        if link:
            lines.append(f"- {_text(label)} — {_text(link)}")
        else:
            lines.append(f"- {_text(label)}")
    photo = str(detail.get("photo_tip") or "").strip()
    if photo:
        lines.append(f"- {_text(photo)}")
    lines += ["", _text(WARNING_FOOTER), ""]
    return lines


def report_json(card: dict) -> str:
    return json.dumps(public_report(card), ensure_ascii=False, indent=2, allow_nan=False)


def _text(value: object) -> str:
    # Exports are opened in Markdown renderers: source text is never active HTML.
    text = html.escape("" if value is None else str(value), quote=False)
    return re.sub(r"([\\`*_{}\[\]()#+!|>])", r"\\\1", text)


def report_markdown(card: dict) -> str:
    r = public_report(card)
    status = str(r.get("review_status") or "not reviewed")
    if r.get("provisional") or r.get("needs_human"):
        status = "PROVISIONAL — " + status
    lines = ["# Evidence review report", "", f"**Status:** {_text(status)}", "",
             f"**Claim:** {_text(r.get('claim'))}", "", f"**Verdict:** {_text(r.get('verdict') or 'Undecided')}", ""]
    lines.extend(_warning_lines(card))
    lines += [
             f"**Confidence:** {_text(r['confidence']) if r['confidence'] is not None else 'Not recorded'}. {CONFIDENCE_NOTE}", "",
             "## Original automated evidence analysis" if r.get("human_edited") else "## Evidence analysis", "",
             _text(r.get("explanation")), "", "## Evidence sufficiency", ""]
    gate = r.get("sufficiency") or {}
    lines += [f"Gate: {_text(gate.get('gate') or 'not recorded')}", ""]
    lines += [f"- {_text(reason)}" for reason in gate.get("reasons", [])]
    lines += ["", "## Sources", ""]
    for row in r["evidence"]:
        lines += [f"### {_text(row['id'])} · {_text(row['site'])}", "",
                  f"{_text(row['stance'])} · {_text(row['date'])} · Tier {_text(row['tier'])}", "",
                  _text(row["quote"]), "", _text(row["link"]), ""]
    if r["citations"]:
        lines += ["## Cited references", ""]
        lines += [f"- {_text(c['id'])}: {_text(c['site'])} — {_text(c['link'])}" for c in r["citations"]]
    lines += ["", "## Reviewed correction" if alert_allowed(card) else "## Draft wording — not approved for an alert", "",
              _text(r.get("correction_message")), "", "## Limitations", ""]
    lines += [f"- {_text(c)}" for c in r.get("caveats") or []]
    lines += ["- Citation checks validate references, not entailment or authenticity.",
              "- No email, webhook or messaging delivery has occurred.", "",
              f"Run: {_text(r.get('run_id'))}", ""]
    return "\n".join(lines)


def alert_text(card: dict) -> str:
    if not alert_allowed(card):
        raise ValueError("An approved, decided review is required for an alert export.")
    return (f"Reviewed fact-check: {card['verdict']}\n\n{card['correction_message']}\n\n"
            f"Claim: {card.get('claim', '')}\nRun: {card.get('run_id', '')}\n"
            "See the accompanying evidence report for sources and limitations.\n")
