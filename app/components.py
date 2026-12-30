"""HTML for the checker page. Builders return strings; they do not call Streamlit.

Every claim, passage, quote, URL, and model string is escaped before it
can reach unsafe_allow_html. A javascript: URL is not a link: only http
and https are written into href, and those links carry rel="noopener
noreferrer". The engine is adding card fields in parallel with this UI,
so each new field is read with .get() and a default. A card from before
that merge still renders. Image provenance, the caption check, and an
image memory hit are the same kind of field: absent means that block
is skipped, and a text card does not grow an image section.

The figures on How it works live in STATS and nowhere else.
"""

from __future__ import annotations

import base64
import html
import json
import re
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

# The wordmark. The star is the one coral character; theme.py colours it.
APP_NAME = "AGENTIC AI SYSTEM ✦\nFOR MISINFORMATION DETECTION"

# One source for every figure painted on the page. Do not add a number
# that is not in these files.
# docs/ARCHITECTURE.md — 52,099 fact-checks, 15 Indian fact-checkers, 16 boxes.
# docs/eval_end_to_end.md — recycled rumours 40/40 (section C), blocked
#   new-rumour correct 8/50 against Gemini-alone 13/50.
# docs/eval_diagnosis.md — exact McNemar p 0.301758 (shown as 0.30, not
#   significant). The assisted 18/50 figure is post-hoc and is not shown.
STATS = {
    "memory": 52099,
    "memory_display": "52,099",
    "checkers": 15,
    "steps": 16,
    "recycled_hit": 40,
    "recycled_n": 40,
    "blocked_system": "8/50",
    "blocked_gemini": "13/50",
    "mcnemar_p": "0.30",
    "sample_n": 50,
}

# Graph node order. Boxes 1–2, 3–4, 8+10 and 14–15 share a node, so the
# stepper is 16 boxes and 12 nodes. Gate is box 9 and runs before assess
# (boxes 8 and 10); the list follows the run, not the box numbers.
STEPS = (
    {"node": "ingest", "group": "Ingest", "box": "1", "title": "Read the submission"},
    {"node": "ingest", "group": "Ingest", "box": "2", "title": "Clean text and language"},
    {"node": "extract", "group": "Extract", "box": "3", "title": "Write the claim"},
    {"node": "extract", "group": "Extract", "box": "4", "title": "Entities, domain, red flags"},
    {"node": "memory", "group": "Memory", "box": "5", "title": "Search past fact-checks"},
    {"node": "prior_match", "group": "Prior", "box": "6", "title": "Match a prior check"},
    {"node": "investigate", "group": "Investigate", "box": "7", "title": "Search and read the web"},
    {"node": "gate", "group": "Gate", "box": "9", "title": "Judge if the evidence is enough"},
    {"node": "assess", "group": "Assess", "box": "8", "title": "Draft the explanation"},
    {"node": "assess", "group": "Assess", "box": "10", "title": "Verdict and confidence"},
    {"node": "priority", "group": "Priority", "box": "11", "title": "Set priority"},
    {"node": "decide", "group": "Decide", "box": "12", "title": "Alert, store, or ask a person"},
    {"node": "review", "group": "Review", "box": "13", "title": "Human review"},
    {"node": "output", "group": "Output", "box": "14", "title": "Build the card"},
    {"node": "output", "group": "Output", "box": "15", "title": "Correction a person can forward"},
    {"node": "audit", "group": "Audit", "box": "16", "title": "Write the audit row"},
)

# The eleven domains the memory was built with. The page passes
# config.DOMAINS when it can; this copy keeps the marquee working in a
# unit test that does not import the engine.
DOMAINS = (
    "Politics & elections",
    "Religion & communal",
    "Defence & international",
    "Crime & law",
    "Society & other",
    "Health",
    "Disasters & accidents",
    "Finance & scams",
    "Entertainment & celebrities",
    "Sports",
    "Science & technology",
)

# Pill colours. White text sits on these. Unverifiable is grey and draws
# no strength ring. The ring itself is teal, not the pill colour.
_VERDICT_COLOR = {
    "false": "#B42318",
    "misleading": "#B54708",
    "true": "#1E6B3A",
    "unverifiable": "#6B7280",
    "other": "#1F2328",
    "withheld": "#1F2328",
}
_RING_COLOR = "#0F766E"

# Codes the eval and the new card already use. Anything else is shown
# with the underscores turned into words, so an unfamiliar code still
# reads as a sentence instead of a raw token.
_UNVERIFIABLE_PLAIN = {
    "no_credible_record": "No two independent credible sources were found.",
    "no_hits": "The search did not find a page about this claim.",
    "single_credible": "Only one credible source was found. Deciding takes two independent ones.",
    "only_tier34": "The only sources are lower tier, which is not enough to decide.",
    "insufficient": "The evidence is not enough to decide.",
    "stale": "The only sources are too old for this claim.",
    "picture": "Text sources cannot confirm what a picture shows.",
}

_SEARCH_NODES = {"memory", "prior_match", "investigate", "gate"}
_MISSING = object()
_CITE = re.compile(r"\[([A-Za-z][A-Za-z0-9]{0,11})\]")
_FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"

# The image tab. Ingest rejects anything over 10 MB, and the Streamlit
# server cap is the same number. The sentence is the tab copy; the
# limit stays on the page beside it.
IMAGE_TAB_COPY = (
    "Upload a photo of an event (optional caption). "
    "We check where it first appeared online."
)
IMAGE_BYTE_LIMIT = 10 * 1024 * 1024

# Out of context is still Misleading. The hero says which kind, because
# "Misleading" alone does not tell a reader the photo is real and the
# story around it is not.
_OUT_OF_CONTEXT_LABEL = "MISLEADING · OUT OF CONTEXT"

# What each of the 16 boxes is for, in the order a claim meets them.
# The arrow list is the how-it-works page. Copy stays short on purpose:
# the architecture doc is the contract, this is the map.
BOXES = (
    ("1", "Ingest", "Read the submission", "Text, a link, or a screenshot. The raw message is not what later boxes search."),
    ("2", "Ingest", "Clean text and language", "English proceeds. Hinglish is flagged. Anything else stops before a model call."),
    ("3", "Extract", "Write the claim", "One sentence, the way a forward says it. The model does not add a verdict."),
    ("4", "Extract", "Entities, domain, red flags", "Amounts, dates, names, one of 11 domains, and the warning signs on the card."),
    ("5", "Memory", "Search past fact-checks", "Hybrid search over the archive. Near-duplicate outlets collapse into one hit."),
    ("6", "Prior", "Match a prior check", "Exact and fresh reuses the archive. Similar, stale, or a different detail is checked again."),
    ("7", "Investigate", "Search and read the web", "A fixed query plan, a public-address check on every fetch, then a stance on each passage."),
    ("9", "Gate", "Judge if the evidence is enough", "Two independent groups on the same side, at least one of them tier 1 or 2. A credible clash waits for a person."),
    ("8", "Assess", "Draft the explanation", "The model writes the sentences and the correction. It is told not to pick the verdict."),
    ("10", "Assess", "Verdict and confidence", "Code picks the verdict from the gate and scores confidence from the table, not from the model."),
    ("11", "Priority", "Set priority", "Harm, novelty, reach, and urgency. Style can move the priority. It cannot move the verdict."),
    ("12", "Decide", "Alert, store, or ask a person", "High-priority False or Misleading can become an alert. An alert still waits for a person."),
    ("13", "Review", "Human review", "Approve, edit, or reject. The run is paused until that answer, including after a crash in an earlier box."),
    ("14", "Output", "Build the card", "The card copies the verdict the rules stored. It does not score the claim again."),
    ("15", "Output", "Correction a person can forward", "A short message, plus what is actually true when the table supports a correction."),
    ("16", "Audit", "Write the audit row", "One row per finished run: the verdict, the evidence ids, the cost. Not the raw forward."),
)


def esc(value) -> str:
    """Text that will be concatenated into HTML. None is an empty string."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def safe_href(url) -> str | None:
    """An href that is safe to put in an anchor, or None.

    javascript:, data:, and any other scheme are dropped. A URL with a
    quote or an angle bracket is dropped too: escaping would make it
    safe, and dropping it means a hostile string cannot be a link even
    if a later edit forgets to escape the attribute.
    """
    text = "" if url is None else str(url).strip()
    if not text.lower().startswith(("http://", "https://")):
        return None
    if any(ch in text for ch in " \t\r\n\"'<>"):
        return None
    return text


def anchor(url, label) -> str:
    """A link when the URL is http(s), otherwise the label as text."""
    href = safe_href(url)
    shown = esc(label)
    if href is None:
        return shown
    return (
        f'<a href="{esc(href)}" target="_blank" rel="noopener noreferrer">{shown}</a>'
    )


# A search that did not read a page. "ran" and "not_needed" are quiet:
# the first did the search, the second was never asked to.
_SEARCH_BANNER = frozenset({
    "cache_only_miss",
    "monthly_cap",
    "per_claim_cap",
    "error",
})
_RING_VERDICTS = frozenset({"false", "misleading", "true"})
# The assess template. It is a lie when the search never opened a page.
_UNREAD = re.compile(r"no source(?: we read| that we read)? addressed", re.IGNORECASE)


def plain_unverifiable(code) -> str:
    """The reason code in a sentence. Empty when the card has no code."""
    text = "" if code is None else str(code).strip()
    if not text:
        return ""
    known = _UNVERIFIABLE_PLAIN.get(text)
    if known:
        return known
    words = text.replace("_", " ").strip()
    if not words:
        return ""
    return words[:1].upper() + words[1:] + "."


def _drop_unread(text: str, *, read: bool) -> str:
    """Remove 'no source addressed this' when nothing was read.

    The sentence is the template for an empty evidence table. On a
    cache miss or a cap it describes a search that did not happen.
    """
    raw = "" if text is None else str(text).strip()
    if read or not raw or not _UNREAD.search(raw):
        return raw
    parts = re.split(r"(?<=[.!?])\s+", raw)
    kept = [part for part in parts if part and not _UNREAD.search(part)]
    return " ".join(kept).strip()


def sources_were_read(model: dict) -> bool:
    """True when a page is on the card, or the search actually ran.

    An empty table after a real search can still mean the pages we
    opened did not address the claim. A cap or a cache miss cannot.
    """
    model = model or {}
    if model.get("evidence"):
        return True
    return str(model.get("search_status") or "") == "ran"


def search_banner_text(model: dict) -> str:
    """Plain words for a search that did not finish. Empty when it did.

    'Didn't run' is only honest when no live call and no cache hit
    came back. A cap that stopped a later query says 'stopped'.
    """
    model = model or {}
    status = str(model.get("search_status") or "")
    if status not in _SEARCH_BANNER:
        return ""
    try:
        live = int(model.get("searches_live") or 0)
    except (TypeError, ValueError):
        live = 0
    try:
        cached = int(model.get("searches_cached") or 0)
    except (TypeError, ValueError):
        cached = 0
    quiet = live + cached <= 0
    if status == "monthly_cap":
        if quiet:
            return (
                "Search didn't run: the monthly search limit is reached. "
                "This result is based on past fact-checks only."
            )
        return "Search stopped: the monthly search limit is reached."
    if status == "per_claim_cap":
        if quiet:
            return (
                "Search didn't run: this claim reached its search limit. "
                "This result is based on past fact-checks only."
            )
        return "Search stopped: this claim reached its search limit."
    if status == "cache_only_miss":
        return (
            "Search didn't run: this claim was not in the search cache. "
            "This result is based on past fact-checks only."
        )
    if quiet:
        return (
            "Search didn't run: the search failed. "
            "This result is based on past fact-checks only."
        )
    return "Search stopped: the search failed."


def search_banner_html(model: dict) -> str:
    text = search_banner_text(model)
    if not text:
        return ""
    return f"<div class='fl-search-banner'>{esc(text)}</div>"


def _states_a_correction(found: str) -> bool:
    """what_we_found names what the sources said, not the abstain template."""
    text = " ".join(str(found or "").split())
    if not text:
        return False
    folded = text.casefold()
    if _UNREAD.search(folded):
        return False
    if "not confirmed" in folded and "could not find two independent" in folded:
        return False
    return True


def correction_text(model: dict) -> str:
    """The shareable line the card shows.

    An Unverifiable correction that says 'not confirmed' contradicts a
    what_we_found that already states what the sources said. The card
    quotes that finding instead of denying it.
    """
    model = model or {}
    message = " ".join(str(model.get("correction_message") or "").split())
    found = " ".join(str(model.get("what_we_found") or "").split())
    verdict = str(model.get("verdict") or "").strip()
    if (
        verdict == "Unverifiable"
        and "not confirmed" in message.casefold()
        and _states_a_correction(found)
    ):
        return (
            "Not enough credible sources to decide. "
            f"What the sources we found say: {found}"
        )
    return message


def correction_html(model: dict) -> str:
    text = correction_text(model)
    if not text:
        return ""
    return (
        "<section class='fl-correction'>"
        f"{eyebrow('Correction')}"
        f"<p>{esc(text)}</p>"
        "</section>"
    )


def load_fixture(name: str) -> dict:
    """One recorded card. The name is a token, not a path.

    Fixture mode renders this file and does not call the pipeline. A
    name with a slash would walk out of app/fixtures, so anything that
    is not a plain token is refused before the filesystem is touched.
    """
    token = "" if name is None else str(name).strip()
    if not re.fullmatch(r"[a-z0-9_]+", token):
        raise FileNotFoundError(token or "fixture")
    path = _FIXTURE_DIR / f"{token}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(token)
    return payload


def _pick(result: dict, state: dict, key: str, default=None):
    """result wins when the card has the key. Otherwise the state. Else default.

    .get() cannot tell a stored null from a field the engine has not
    added yet. A conflicting run stores a null verdict on purpose, so
    a missing key and a present null take different paths. The sentinel
    is how both stay .get() calls.
    """
    for src in (result, state):
        if not isinstance(src, dict):
            continue
        value = src.get(key, _MISSING)
        if value is not _MISSING:
            return value
    return default


def _norm_row(row: dict) -> dict:
    """One evidence row in the shape the cards draw.

    The live card uses site/link. The state uses netloc/url/group. Both
    are accepted so a fixture and a finished run look the same.
    """
    url = row.get("url") or row.get("link") or ""
    netloc = row.get("netloc") or row.get("site") or ""
    if not netloc and url:
        try:
            netloc = urlsplit(str(url)).netloc
        except ValueError:
            netloc = ""
    group = row.get("group_id") or row.get("group") or netloc or "ungrouped"
    return {
        "id": str(row.get("id") or ""),
        "url": "" if url is None else str(url),
        "netloc": "" if netloc is None else str(netloc),
        "tier": row.get("tier"),
        "stance": str(row.get("stance") or "").strip().lower(),
        "quote": str(row.get("quote") or row.get("display_quote") or ""),
        "passage": str(row.get("passage") or ""),
        "group_id": str(group),
        "date": str(row.get("date") or row.get("published_date") or ""),
    }


def _merge_evidence(state: dict, result: dict) -> list[dict]:
    """Card rows, with passage and group filled from the state when the card omitted them.

    Output drops the passage on purpose. The highlight still needs the
    passage, and the state is where investigate left it. Matching on id
    is what keeps a second round from pairing the wrong quote.
    """
    card_rows = result.get("evidence", []) if isinstance(result, dict) else []
    state_rows = state.get("evidence", []) if isinstance(state, dict) else []
    if not isinstance(card_rows, list):
        card_rows = []
    if not isinstance(state_rows, list):
        state_rows = []
    by_id = {}
    for row in state_rows:
        if isinstance(row, dict):
            by_id[str(row.get("id") or "")] = row
    source = card_rows or state_rows
    merged = []
    for row in source:
        if not isinstance(row, dict):
            continue
        prior = by_id.get(str(row.get("id") or ""), {})
        combined = dict(prior)
        for key, value in row.items():
            if value not in (None, ""):
                combined[key] = value
        if not combined.get("passage"):
            combined["passage"] = prior.get("passage") or ""
        merged.append(_norm_row(combined))
    return merged


def _optional_dict(result: dict, state: dict, key: str):
    """A dict field, or None when the engine has not added it yet.

    A stored null and a missing key both mean "nothing to draw". A list
    or a string under the same name is ignored: the card would otherwise
    iterate characters or crash on .get.
    """
    value = _pick(result, state, key, None)
    return value if isinstance(value, dict) else None


def _refute_kind(result: dict, state: dict) -> str:
    """The kind the hero is allowed to name.

    A top-level kind wins when the card already copied it. Otherwise the
    core atomic claim wins, then A1. A kind that lives only on a side
    claim must not relabel the whole card.
    """
    direct = _pick(result, state, "refute_kind", None)
    if isinstance(direct, str):
        text = direct.strip()
        if text and text.lower() not in {"none", "null"}:
            return text
    atomic = _pick(result, state, "atomic_results", None)
    if not isinstance(atomic, list):
        return ""
    claims = _pick(result, state, "atomic_claims", None)
    core_id = ""
    if isinstance(claims, list):
        for item in claims:
            if isinstance(item, dict) and item.get("core"):
                core_id = str(item.get("id") or item.get("atomic_id") or "")
                break
    fallback = ""
    for item in atomic:
        if not isinstance(item, dict):
            continue
        kind = item.get("refute_kind", None)
        if not isinstance(kind, str):
            continue
        text = kind.strip()
        if not text or text.lower() in {"none", "null"}:
            continue
        aid = str(item.get("atomic_id") or item.get("id") or "")
        if core_id and aid == core_id:
            return text
        if core_id:
            # A side claim's kind must not relabel the card. The core
            # is the only atomic result the verdict rule reads.
            continue
        if not fallback or aid == "A1":
            fallback = text
    return fallback


def view_model(state: dict | None = None, result: dict | None = None) -> dict:
    """The flat card the HTML builders draw. Missing new fields stay at defaults."""
    state = state if isinstance(state, dict) else {}
    if result is None:
        inner = state.get("result", None)
        result = inner if isinstance(inner, dict) else {}
    elif not isinstance(result, dict):
        result = {}

    evidence = _merge_evidence(state, result)
    best = state.get("best_match", None)
    if not isinstance(best, dict):
        best = {}
    seen = _pick(result, state, "seen_before", None)
    if not isinstance(seen, dict):
        seen = {}
    score = seen.get("cosine", _MISSING)
    if score is _MISSING:
        score = seen.get("score", _MISSING)
    if score is _MISSING:
        score = best.get("dense_cos", None)
    match_type = _pick(result, state, "match_type", "") or seen.get("match_type", "") or ""
    route = state.get("route", "") or ""
    if not route:
        route = result.get("route", "") or ""

    lean = _pick(result, state, "model_lean", None)
    if not isinstance(lean, dict):
        lean = None
    core_ids = _pick(result, state, "core_detail_only_ids", []) or []
    if not isinstance(core_ids, (list, tuple)):
        core_ids = []

    flags = _pick(result, state, "warning_signs", None)
    if not flags:
        flags = _pick(result, state, "red_flags", []) or []
    if not isinstance(flags, (list, tuple)):
        flags = []

    stats = state.get("investigate_stats", None)
    if not isinstance(stats, dict):
        stats = {}
    queries = _pick(result, state, "queries", None)
    if not isinstance(queries, list):
        queries = stats.get("queries", []) if isinstance(stats.get("queries", None), list) else []
    cost = result.get("cost", None)
    if not isinstance(cost, dict):
        cost = {}
    audit = state.get("audit", None)
    if not isinstance(audit, dict):
        audit = {}

    reason_code = _pick(result, state, "unverifiable_reason", "") or ""
    verdict = _pick(result, state, "verdict", None)
    status = _pick(result, state, "search_status", "") or ""
    explanation = _pick(result, state, "explanation", "") or ""
    found = _pick(result, state, "what_we_found", "") or ""
    # Scrub before the dict is built. Both the static card and the page
    # read this model, so the unread sentence has to be gone here.
    read = sources_were_read({"evidence": evidence, "search_status": status})
    explanation = _drop_unread(explanation, read=read)
    found = _drop_unread(found, read=read)
    caveats = _pick(result, state, "caveats", []) or []
    if isinstance(caveats, str):
        caveats = [caveats]
    if not isinstance(caveats, (list, tuple)):
        caveats = []
    return {
        "report_card": {**result, "claim": _pick(result, state, "claim", "") or "",
                        "evidence": evidence},
        "claim": _pick(result, state, "claim", "") or "",
        "verdict": verdict,
        "confidence": _pick(result, state, "confidence", None),
        # The card stores "" when it has no level, so an empty card value
        # falls back to the state before the card gives up on priority.
        "priority": _pick(result, state, "priority", "") or state.get("priority", "") or "",
        "explanation": explanation,
        "evidence": evidence,
        "red_flags": [str(flag) for flag in flags if str(flag or "").strip()],
        "true_version": _pick(result, state, "true_version", "") or "",
        "correction_message": _pick(result, state, "correction_message", "") or "",
        "what_we_found": found,
        "caveats": [str(item).strip() for item in caveats if str(item or "").strip()],
        "search_status": "" if status is None else str(status),
        "searches_live": _pick(result, state, "searches_live", 0) or 0,
        "searches_cached": _pick(result, state, "searches_cached", 0) or 0,
        "provisional": bool(_pick(result, state, "provisional", False)),
        "review_status": _pick(result, state, "review_status", "") or "",
        "review_reason": _pick(result, state, "review_reason", "") or _pick(result, state, "why", "") or "",
        "alert_pending_approval": bool(_pick(result, state, "alert_pending_approval", False)),
        "unverifiable_reason": "" if reason_code is None else str(reason_code),
        "unverifiable_plain": plain_unverifiable(reason_code),
        "model_lean": lean,
        "photo_lean": _pick(result, state, "photo_lean", None)
        if isinstance(_pick(result, state, "photo_lean", None), dict)
        else None,
        "core_detail_only_ids": [str(item) for item in core_ids],
        "seen_site": seen.get("site") or best.get("site") or "",
        "seen_date": seen.get("date") or best.get("date") or "",
        "seen_link": seen.get("link") or seen.get("url") or best.get("url") or "",
        "seen_claim": seen.get("claim") or best.get("primary_claim") or "",
        "seen_score": score,
        "match_type": "" if match_type is None else str(match_type),
        "route": "" if route is None else str(route),
        "also": best.get("also_debunked_by") if isinstance(best.get("also_debunked_by"), list) else [],
        "queries": [str(item) for item in queries if str(item or "").strip()],
        "llm_calls": cost.get("llm_calls", audit.get("llm_calls", stats.get("llm_calls", None))),
        "searches": cost.get("searches", audit.get("search_calls", audit.get("searches", stats.get("searches", None)))),
        "latency_s": audit.get("latency_s", stats.get("seconds", None)),
        "gate": state.get("gate", "") or "",
        "decision": _pick(result, state, "decision", "") or "",
        "checkable": state.get("checkable", True),
        "input_type": str(_pick(result, state, "input_type", "") or ""),
        "caption": str(_pick(result, state, "caption", "") or ""),
        "image_path": str(_pick(result, state, "image_path", "") or ""),
        "refute_kind": _refute_kind(result, state),
        "image_provenance": _optional_dict(result, state, "image_provenance"),
        "image_consistency": _optional_dict(result, state, "image_consistency"),
        "image_memory_hit": _optional_dict(result, state, "image_memory_hit"),
        "suspicious": _optional_dict(result, state, "suspicious"),
        "warning": _optional_dict(result, state, "warning"),
        "vague_authority": _vague_flag(result, state),
    }


def _vague_flag(result: dict, state: dict) -> bool:
    """The card's own flag, else a scan of the message.

    A fixture from before this field still hides "Fake or vague
    authority" when the text has no vague phrase.
    """
    if isinstance(result, dict) and "vague_authority" in result:
        return bool(result.get("vague_authority"))
    if isinstance(state, dict) and "vague_authority" in state:
        return bool(state.get("vague_authority"))
    from misinfo_agent.warning_level import vague_authority

    return vague_authority(state if isinstance(state, dict) else {})


def wordmark_html(*, huge: bool = True) -> str:
    """Two lines. The star is its own span so the coral colour has one job."""
    parts = APP_NAME.split("✦")
    star = "<span class='fl-star'>✦</span>"
    inner = star.join(esc(part).replace("\n", "<br>") for part in parts)
    kind = "huge" if huge else "small"
    return f"<div class='fl-wordmark {kind}'>{inner}</div>"


def utility_html() -> str:
    return (
        "<div class='fl-utility'><div class='fl-utility-inner'>"
        "English text, links, and screenshots · A cited verdict, or Unverifiable"
        "</div></div>"
    )


def review_nav_label(pending: int) -> str:
    """Review button text. The queue count sits in the label when it is not zero.

    The page draws this with st.button, not an <a href="?page=review">.
    Streamlit opens a markdown link in a new tab, and a new tab is a new
    session, so the check the reader just ran would vanish. A button label
    cannot hold a <span>. :primary-badge is a span the theme paints teal
    and keeps inside the button, so the count cannot cover the next tab.
    """
    try:
        count = int(pending)
    except (TypeError, ValueError):
        count = 0
    if count > 0:
        return f"Review desk :primary-badge[{count}]"
    return "Review desk"


def _evidence_anchor(ident: str) -> str:
    """Fragment id shared by a citation chip and the evidence row it names.

    The chip's href is #ev-E1 and the row's id is ev-E1. They strip the
    same characters, or the click scrolls nowhere. This is a fragment,
    never ?cite=: Streamlit opens query links from markdown in a new tab.
    """
    return "ev-" + re.sub(r"[^A-Za-z0-9_-]", "", ident or "row")


def hero_html() -> str:
    """The opening. The dotted line is the only place the archive size is repeated as prose."""
    memory = esc(STATS["memory_display"])
    checkers = esc(STATS["checkers"])
    steps = esc(STATS["steps"])
    dot = "<span class='fl-dot'>•</span>"
    return (
        "<section class='fl-hero'>"
        f"<p class='fl-kicker'>{dot} {memory} past fact-checks "
        f"{dot} {checkers} Indian fact-checkers "
        f"{dot} {steps}-step agent</p>"
        f"{wordmark_html(huge=True)}"
        "<p class='fl-lede'>Paste a forward. Get a cited verdict.</p>"
        "</section>"
    )


def marquee_html(domains=None) -> str:
    """The 11 domains, separated by a coral star. The track is doubled so the loop has no gap.

    The second copy is aria-hidden and is removed when the reader asks
    for less motion, so the list is not shown twice as a static wrap.
    """
    names = list(domains) if domains else list(DOMAINS)
    one = []
    for index, name in enumerate(names):
        if index:
            one.append("<span class='fl-star' aria-hidden='true'>✦</span>")
        one.append(f"<span class='fl-marquee-item'>{esc(name)}</span>")
    row = "".join(one)
    return (
        "<div class='fl-marquee'><div class='fl-marquee-track'>"
        f"<div class='fl-marquee-seq'>{row}</div>"
        f"<div class='fl-marquee-seq fl-marquee-copy' aria-hidden='true'>{row}</div>"
        "</div></div>"
    )


def quota_html(model_used: int, model_cap: int, search_used: int, search_cap: int) -> str:
    """The live counters. Caps come from config, not from STATS.

    The search chip turns amber at 90% of the cap and red when the cap
    is reached. The tooltip is the practical consequence: a new claim
    cannot open a search, and a cached claim still can.
    """
    try:
        used = int(search_used)
        cap = int(search_cap)
    except (TypeError, ValueError):
        used, cap = 0, 0
    klass = ""
    title = ""
    if cap > 0 and used >= cap:
        klass = " is-cap"
        title = "new claims can't search; cached claims still work"
    elif cap > 0 and used / cap >= 0.9:
        klass = " is-warn"
        title = "new claims can't search; cached claims still work"
    tip = f" title=\"{esc(title)}\"" if title else ""
    return (
        "<div class='fl-quota'>"
        f"<span class='fl-chip'>Model {int(model_used)}/{int(model_cap)} today</span>"
        f"<span class='fl-chip{klass}'{tip}>Search {used}/{cap} month</span>"
        "</div>"
    )


def _clock(seconds) -> str:
    if seconds is None:
        return ""
    try:
        number = float(seconds)
    except (TypeError, ValueError):
        return ""
    if number != number or number < 0:
        return ""
    # Under a twentieth of a second the one-decimal clock rounds to 0.0s,
    # which reads as a measurement of zero. A dash says the step finished
    # too fast to show.
    if number < 0.05:
        return "—"
    if number < 10:
        return f"{number:.1f}s"
    return f"{round(number)}s"


def _skip_reason(node: str, state: dict) -> str | None:
    """Why a node that did not run was right to stay dark.

    reuse_prior must not look like a failed search. A stored decision
    must not look like a review that is still waiting. The wording for
    the archive hit is the one the page is asked to show.
    """
    if state.get("checkable", True) is False and node in _SEARCH_NODES:
        return "not a checkable claim — no search"
    if state.get("route", "") == "reuse_prior" and node in {"investigate", "gate"}:
        return "past fact-check reused — no search needed"
    decision = state.get("decision", "") or ""
    if node == "review" and decision == "store":
        return "stored — a reviewer was not needed"
    if node == "review" and state.get("route", "") == "reuse_prior" and decision not in {"alert", "human"}:
        return "stored — a reviewer was not needed"
    return None


def _elapsed_maps(ran) -> tuple[dict, dict]:
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    timed: dict[str, bool] = {}
    for item in ran or []:
        if not isinstance(item, (list, tuple)) or not item:
            continue
        name = str(item[0])
        counts[name] = counts.get(name, 0) + 1
        elapsed = item[1] if len(item) > 1 else None
        if elapsed is None:
            continue
        try:
            totals[name] = totals.get(name, 0.0) + float(elapsed)
            timed[name] = True
        except (TypeError, ValueError):
            continue
    return totals, counts


# The live row. Sixteen boxes, six stages. Search and the reading of
# passages are both box 7: the graph finishes them together, and the
# page reveals them one after another so each can be seen.
FLOW = (
    {"title": "Read the forward", "boxes": "1–4"},
    {"title": "Past fact-checks", "boxes": "5–6"},
    {"title": "Search sources", "boxes": "7"},
    {"title": "Read the evidence", "boxes": "7"},
    {"title": "Rules check", "boxes": "9"},
    {"title": "Verdict", "boxes": "8, 10–16"},
)


def _ran_nodes(ran) -> set[str]:
    found = set()
    for item in ran or []:
        if isinstance(item, (list, tuple)) and item:
            found.add(str(item[0]))
        elif isinstance(item, str):
            found.add(item)
    return found


def _search_not_needed(state: dict) -> bool:
    """Stages 3–5 stay grey when memory already answered, or nothing is checkable.

    reuse_prior is a repeat rumour. A greeting never had a search to run.
    Either way the later stages are not a failure.
    """
    if state.get("checkable", True) is False:
        return True
    return str(state.get("route") or "") == "reuse_prior"


def _stage_done(index: int, nodes: set[str], state: dict) -> bool:
    """Whether that stage's boxes have finished. Display only."""
    if index == 0:
        return "extract" in nodes or "ingest" in nodes and bool(state.get("claim") or state.get("text"))
    if index == 1:
        return "prior_match" in nodes or "memory" in nodes and bool(state.get("route") or state.get("match_type"))
    if index in (2, 3):
        return "investigate" in nodes or bool(state.get("evidence") or state.get("investigate_stats"))
    if index == 4:
        return "gate" in nodes or bool(state.get("gate"))
    return bool(
        state.get("verdict")
        or "assess" in nodes
        or "output" in nodes
        or "decide" in nodes
    )


def flow_target(ran, state) -> int:
    """The furthest stage the row may show. 0 is Read the forward.

    Skipped search stages still count, so a repeat rumour walks through
    the grey steps instead of jumping to the verdict.
    """
    state = state if isinstance(state, dict) else {}
    nodes = _ran_nodes(ran)
    skipped = _search_not_needed(state)
    past_done = _stage_done(1, nodes, state) or state.get("checkable", True) is False
    last = 0
    for index in range(6):
        if index in (2, 3, 4) and skipped and past_done:
            last = index
            continue
        if _stage_done(index, nodes, state):
            last = index
            continue
        return index
    return last


def _n_text(value, one: str, many: str) -> str:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = 0
    word = one if number == 1 else many
    return f"{number} {word}"


def _group_sides(state: dict) -> tuple[list[str], list[str], dict]:
    """Refute groups, support groups, and the tier list for each group.

    A group that both supports and refutes is on neither side. That is
    the same refusal the gate uses, so the one-line result cannot claim
    a vote the rules threw out.
    """
    groups: dict[str, dict] = {}
    for row in state.get("evidence") or []:
        if not isinstance(row, dict):
            continue
        key = str(row.get("group_id") or row.get("netloc") or "ungrouped")
        slot = groups.setdefault(key, {"stances": set(), "tiers": []})
        stance = str(row.get("stance") or "").strip().lower()
        if stance:
            slot["stances"].add(stance)
        try:
            slot["tiers"].append(int(row.get("tier")))
        except (TypeError, ValueError):
            continue
    refute, support = [], []
    for key, slot in groups.items():
        sides = slot["stances"] & {"supports", "refutes"}
        if len(sides) != 1:
            continue
        (refute if "refutes" in sides else support).append(key)
    return refute, support, groups


def _tier12(keys: list[str], groups: dict) -> int:
    count = 0
    for key in keys:
        if any(tier in (1, 2) for tier in groups[key]["tiers"]):
            count += 1
    return count


def _stage_detail(index: int, state: dict, status: str) -> str:
    """The one line under a finished circle. Empty while the stage is still running."""
    if status == "skip":
        return "Not needed"
    if status != "done":
        return ""
    state = state if isinstance(state, dict) else {}
    if index == 0:
        if state.get("checkable", True) is False:
            return "Nothing to check"
        return "Claim written" if str(state.get("claim") or "").strip() else "Read"
    if index == 1:
        kind = str(state.get("match_type") or "").strip().lower()
        if kind == "exact" or str(state.get("route") or "") == "reuse_prior":
            return "Exact past fact-check"
        if kind == "similar":
            return "Similar past check"
        return "No past match"
    stats = state.get("investigate_stats") if isinstance(state.get("investigate_stats"), dict) else {}
    if index == 2:
        searches = stats.get("searches")
        if searches is None:
            searches = len(stats.get("queries") or [])
        return _n_text(searches, "search", "searches")
    if index == 3:
        passages = stats.get("n_passages")
        if passages is None:
            passages = len(state.get("evidence") or [])
        refute, support, groups = _group_sides(state)
        group_count = len(refute) + len(support)
        if not group_count:
            group_count = len({
                str(row.get("group_id") or row.get("netloc") or "ungrouped")
                for row in (state.get("evidence") or [])
                if isinstance(row, dict)
            })
        return f"{_n_text(passages, 'passage', 'passages')}, {_n_text(group_count, 'group', 'groups')}"
    if index == 4:
        refute, support, groups = _group_sides(state)
        if len(refute) >= len(support) and refute:
            return f"{_n_text(len(refute), 'group refutes', 'groups refute')}, {_tier12(refute, groups)} tier 1-2"
        if support:
            return f"{_n_text(len(support), 'group supports', 'groups support')}, {_tier12(support, groups)} tier 1-2"
        return "Not enough to decide"
    verdict = str(state.get("verdict") or "").strip()
    return verdict or "Verdict"


def _flow_statuses(ran, state, reveal: int) -> list[str]:
    """done, current, wait, or skip. Nothing past reveal is painted as finished.

    reveal is how far the page is willing to show. A fast cache hit would
    otherwise mark every stage done in one paint.
    """
    state = state if isinstance(state, dict) else {}
    nodes = _ran_nodes(ran)
    skipped = _search_not_needed(state)
    past_done = _stage_done(1, nodes, state) or state.get("checkable", True) is False
    statuses = []
    current_used = False
    for index in range(6):
        if index > reveal:
            statuses.append("wait")
            continue
        if index in (2, 3, 4) and skipped and past_done:
            statuses.append("skip")
            continue
        # Box 7 finishes search and reading together. Hold the reading
        # stage on the pulse until the page is allowed to reveal it.
        if index == 3 and _stage_done(3, nodes, state) and reveal < 3:
            statuses.append("current" if reveal == 2 else "wait")
            current_used = current_used or reveal == 2
            continue
        if _stage_done(index, nodes, state):
            statuses.append("done")
            continue
        if not current_used:
            statuses.append("current")
            current_used = True
        else:
            statuses.append("wait")
    return statuses


def stepper_html(ran=None, state=None, *, settled: bool = False, replay: bool = False, reveal: int | None = None, strip: bool = False) -> str:
    """Six stages in one row. The 16 boxes are mapped onto them, not listed.

    reveal caps how far a fast run is allowed to look finished. settled
    opens the whole row. strip is the compact line left above the verdict
    once the run is over. This function does not sleep.
    """
    state = state if isinstance(state, dict) else {}
    if reveal is None:
        reveal = 5 if settled or replay else flow_target(ran, state)
    try:
        reveal = max(0, min(5, int(reveal)))
    except (TypeError, ValueError):
        reveal = 0
    statuses = _flow_statuses(ran, state, reveal)
    kind = "fl-flow-live is-strip" if strip else "fl-flow-live"
    if replay:
        kind += " is-replay"
    bits = [f"<div class='{kind}'>"]
    if strip:
        bits.append("<p class='fl-decided-label'>How this was decided</p>")
    if replay:
        bits.append("<p class='fl-replay'>replay</p>")
    bits.append("<div class='fl-flow-row'>")
    for index, stage in enumerate(FLOW):
        status = statuses[index]
        detail = _stage_detail(index, state, status)
        if status == "done":
            mark = "✓"
        elif status == "current":
            mark = ""
        else:
            mark = ""
        bits.append(
            f"<div class='fl-flow-stage is-{status}'>"
            f"<span class='fl-node' aria-hidden='true'>{mark}</span>"
            f"<span class='fl-flow-name'>{esc(stage['title'])}</span>"
            + (f"<span class='fl-flow-detail'>{esc(detail)}</span>" if detail else "<span class='fl-flow-detail'></span>")
            + "</div>"
        )
    bits.append("</div></div>")
    return "".join(bits)


def _verdict_kind(verdict, gate: str, refute_kind: str = "") -> tuple[str, str]:
    # Out of context is a reason for Misleading, not a sixth verdict.
    # True, False, and Unverifiable keep their own word: this kind must
    # not paint those as a photo caption problem.
    if str(refute_kind or "").strip().lower() == "out_of_context":
        text = "" if verdict is None else str(verdict).strip()
        if text.casefold() in {"", "misleading"}:
            return _OUT_OF_CONTEXT_LABEL, "misleading"
    text = "" if verdict is None else str(verdict).strip()
    if not text:
        if str(gate or "").lower() == "conflicting":
            return "Withheld", "withheld"
        return "Undecided", "other"
    kind = text.casefold()
    if kind not in _VERDICT_COLOR:
        return text, "other"
    return text, kind


def _confidence_float(value) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    if number > 1:
        number = number / 100.0
    if number < 0:
        return 0.0
    if number > 1:
        return 1.0
    return number


def _ring(confidence, color: str) -> str:
    """SVG ring. The dash is evidence strength, not the model's own score."""
    radius = 36
    circ = 2 * 3.14159265 * radius
    number = _confidence_float(confidence)
    if number is None:
        dash = 0.0
        label = "—"
    else:
        dash = circ * number
        label = f"{number:.0%}"
    gap = circ - dash
    return (
        "<svg class='fl-ring' width='96' height='96' viewBox='0 0 96 96' role='img' "
        f"aria-label='{esc('evidence strength ' + label)}'>"
        "<circle cx='48' cy='48' r='36' fill='none' stroke='#E6E3DD' stroke-width='8'/>"
        f"<circle cx='48' cy='48' r='36' fill='none' stroke='{esc(color)}' stroke-width='8' "
        f"stroke-linecap='round' stroke-dasharray='{dash:.2f} {gap:.2f}' "
        "transform='rotate(-90 48 48)'/>"
        f"<text x='48' y='52' text-anchor='middle' fill='#1F2328' "
        f"font-family='Inter, sans-serif' font-size='16' font-weight='600'>{esc(label)}</text>"
        "</svg>"
    )


def verdict_html(model: dict, *, compact: bool = False) -> str:
    """The verdict hero, the provisional band, and the claim. All of it escaped.

    compact is the queue. A full hero on every paused run would push the
    approve button off the screen, and the word still has to be the
    verdict colour so a draft is not a grey label.
    """
    model = model or {}
    label, kind = _verdict_kind(
        model.get("verdict", None),
        model.get("gate", ""),
        model.get("refute_kind", ""),
    )
    color = _VERDICT_COLOR.get(kind, _VERDICT_COLOR["other"])
    bits = []
    if model.get("provisional", False):
        priority = str(model.get("priority", "") or "").strip()
        parts = ["PROVISIONAL"]
        if priority:
            parts.append(f"{priority.upper()} PRIORITY")
        parts.append("AWAITING HUMAN VERIFICATION")
        reason = str(model.get("review_reason", "") or "").strip()
        reason_html = f"<p>{esc(reason)}</p>" if reason else ""
        bits.append(f"<div class='fl-band'>{esc(' · '.join(parts))}{reason_html}</div>")
    else:
        # "none" is the stored empty state. Printing it reads as a reason.
        status = str(model.get("review_status", "") or "").strip()
        if status and status.casefold() not in {"none", "null"}:
            bits.append(
                "<p class='fl-plain-reason'>Review status: "
                f"{esc(status)}</p>"
            )
    if model.get("alert_pending_approval", False):
        bits.append("<p class='fl-alert-held'>Alert held until a reviewer approves</p>")
    # Priority sits under the verdict, above the claim. The Warning
    # level badge uses the same three words for a different score, so
    # the two are kept in separate parts of the card.
    chip = priority_html(model)
    claim = str(model.get("claim", "") or "").strip()
    claim_html = f"<p class='fl-claim'>{esc(claim)}</p>" if claim else ""
    # The ring is evidence strength, and only for a verdict the evidence
    # rule actually chose. Unverifiable has no strength to draw. The
    # gate sentence is not repeated here: the sufficiency expander has it.
    ring = ""
    if kind != "unverifiable" and not compact and kind in _RING_VERDICTS:
        ring = (
            "<div class='fl-strength'>"
            f"{_ring(model.get('confidence', None), _RING_COLOR)}"
            "<div class='fl-strength-label'>Evidence strength</div>"
            "</div>"
        )
    caveat_html = _caveat_html(model.get("caveats"))
    # The long label does not fit the single-word hero size. Compact is
    # the queue, where a wide sentence would wrap off the row.
    context = label == _OUT_OF_CONTEXT_LABEL
    word_class = "fl-verdict-word is-context" if context else "fl-verdict-word"
    if compact and context:
        size = "font-size: 0.95rem;"
    elif compact:
        size = "font-size: 1.15rem;"
    else:
        size = ""
    # Pill uses the verdict colour as its fill and white as the word,
    # so a False and a True are told apart without a navy field.
    bits.append(
        "<div class='fl-verdict-row'>"
        "<div class='fl-verdict-main'>"
        f"<h2 class='{word_class}' style='background: {esc(color)}; color: #FFFFFF; {size}'>{esc(label)}</h2>"
        f"{chip}"
        f"{claim_html}"
        # The fraud alert goes above the pattern tiles because it is the
        # one line a reader may need to act on straight away.
        f"{fraud_alert_html(model)}"
        f"{warning_html(model)}"
        f"{caveat_html}"
        "</div>"
        f"{ring}"
        "</div>"
    )
    return "".join(bits)


_PRIORITY_LEVELS = {"high": "High", "medium": "Medium", "low": "Low"}


def priority_html(model: dict) -> str:
    """Box 11's priority for a False, Misleading, or Unverifiable card.

    True and Other never alert, so a level there would only add noise.
    A run that failed before box 11 has no stored level. Nothing is
    drawn then, because a guessed level would look like a computed one.
    Only the three known words are printed, so no stored text reaches
    the page through this badge.
    """
    from misinfo_agent.warning_level import show_warning

    model = model or {}
    # Same three verdicts as the warning band, matched without regard
    # to case because _verdict_kind also accepts any casing.
    if not show_warning(str(model.get("verdict") or "").strip().capitalize()):
        return ""
    level = _PRIORITY_LEVELS.get(str(model.get("priority") or "").strip().casefold(), "")
    if not level:
        return ""
    # Its own row: Streamlit wraps the verdict heading in a block, so a
    # badge meant to sit beside it would wrap anyway.
    return f"<div class='fl-priority-row'><span class='fl-priority'>{esc(f'Priority: {level}')}</span></div>"


def _caveat_html(caveats) -> str:
    """Amber, directly under the verdict word. Empty when the card has none."""
    if isinstance(caveats, str):
        caveats = [caveats]
    bits = []
    for item in caveats or []:
        text = str(item or "").strip()
        if text:
            bits.append(f"<p class='fl-caveat'>{esc(text)}</p>")
    return "".join(bits)


def evidence_lean_html(model: dict) -> str:
    """What the card's own evidence rows lean, with no model in it.

    Only an Unverifiable card. A decided verdict already is the lean.
    A group that argues both sides counts on neither, the same way the
    gate refuses to let it vote. The model's memory guess is not part
    of this sentence.
    """
    model = model or {}
    if str(model.get("verdict") or "").strip() != "Unverifiable":
        return ""
    groups: dict[str, dict] = {}
    for row in model.get("evidence") or []:
        if not isinstance(row, dict):
            continue
        key = str(row.get("group_id") or row.get("netloc") or "ungrouped")
        slot = groups.setdefault(key, {"stances": set(), "tiers": []})
        stance = str(row.get("stance") or "").strip().lower()
        if stance:
            slot["stances"].add(stance)
        try:
            tier = int(row.get("tier"))
        except (TypeError, ValueError):
            tier = None
        if tier is not None:
            slot["tiers"].append(tier)
    refute = 0
    support = 0
    tiers: list[int] = []
    for slot in groups.values():
        stances = slot["stances"]
        # Both sides in one group is not a vote. Counting it twice would
        # invent a lean the gate refused to take.
        if "refutes" in stances and "supports" in stances:
            continue
        if "refutes" in stances:
            refute += 1
            tiers.extend(slot["tiers"])
        elif "supports" in stances:
            support += 1
            tiers.extend(slot["tiers"])
    if refute == 0 and support == 0:
        return ""
    if refute > support:
        word = "FALSE"
    elif support > refute:
        word = "TRUE"
    else:
        word = "SPLIT"
    note = _tier_span(tiers)
    if refute == 1:
        refute_bit = "1 independent group refutes"
    else:
        refute_bit = f"{refute} independent groups refute"
    line = f"Sources lean {word}: {refute_bit}, {support} support ({note})"
    if word == "SPLIT":
        line = f"Sources are split: {refute_bit}, {support} support ({note})"
    return (
        "<aside class='fl-src-lean'>"
        f"<strong>{esc(line)}</strong>"
        "</aside>"
    )


def _tier_span(tiers: list[int]) -> str:
    if not tiers:
        return "tier unknown"
    lo, hi = min(tiers), max(tiers)
    if lo == hi:
        return f"all tier {lo}"
    return f"all tier {lo}-{hi}"


def photo_lean_html(model: dict) -> str:
    """Where the file has been, from provenance. Every image card, any verdict.

    The sources-lean sentence above is only for Unverifiable. This one is
    the photograph's own history and does not depend on the label.
    """
    lean = (model or {}).get("photo_lean")
    if not isinstance(lean, dict):
        return ""
    year = lean.get("first_seen_year")
    if year is None or year == "":
        # No full match dated this file. The partials are lookalikes,
        # and the line has to say so instead of dating the photograph.
        similar = lean.get("similar_since")
        if similar is None or similar == "":
            return ""
        line = f"Similar images seen online since {similar}"
    else:
        try:
            count = int(lean.get("n_sites") or 0)
        except (TypeError, ValueError):
            count = 0
        line = f"This photo has been online since at least {year} ({count} sites)"
    return (
        "<aside class='fl-src-lean'>"
        f"<strong>{esc(line)}</strong>"
        "</aside>"
    )


def _score_text(score) -> str:
    if score is None or score == "":
        return ""
    try:
        return f" · match score {float(score):.2f}"
    except (TypeError, ValueError):
        return ""


def seen_html(model: dict) -> str:
    """Exact is 'Seen before'. Similar is a collapsed related list. None is nothing.

    A score under 0.70 is match_type none. Showing it as 'Seen before'
    told a reader this claim had already been checked. The 0.68 youturn
    hit on the states claim was that mistake.
    """
    model = model or {}
    kind = str(model.get("match_type") or "").strip().lower()
    if kind == "exact":
        return _seen_block(model, collapsed=False)
    if kind == "similar":
        return _seen_block(model, collapsed=True)
    return ""


def _seen_block(model: dict, *, collapsed: bool) -> str:
    site = str(model.get("seen_site", "") or "").strip()
    link = str(model.get("seen_link", "") or "").strip()
    claim = str(model.get("seen_claim", "") or "").strip()
    if not (site or link or claim):
        return ""
    when = str(model.get("seen_date", "") or "").strip() or "date unknown"
    score_text = _score_text(model.get("seen_score", None))
    link_html = ""
    if safe_href(link):
        link_html = f"<div>{anchor(link, 'Read the fact-check')}</div>"
    claim_html = f"<p>{esc(claim)}</p>" if claim else ""
    extras = []
    for item in model.get("also") or []:
        if not isinstance(item, dict):
            continue
        other = str(item.get("site") or "").strip()
        other_url = item.get("url") or ""
        if other or other_url:
            extras.append(anchor(other_url, other or "Also debunked"))
    extra_html = ""
    if extras:
        extra_html = "<p class='fl-muted'>Also debunked by " + " · ".join(extras) + "</p>"
    body = (
        f"<div><strong>{esc(site or 'Fact-check')}</strong>"
        f" <span class='fl-muted'>{esc(when)}{esc(score_text)}</span></div>"
        f"{claim_html}{link_html}{extra_html}"
    )
    if collapsed:
        # Closed by default. The score is in the summary so a reader sees
        # how close the other claim was without opening it.
        summary = "Related past fact-checks" + score_text
        return (
            "<details class='fl-related'>"
            f"<summary>{esc(summary)}</summary>"
            f"{body}"
            "</details>"
        )
    return (
        "<section class='fl-seen' id='ev-C1'>"
        "<div class='fl-eyebrow'>— Seen before</div>"
        f"{body}"
        "</section>"
    )


def explanation_html(text, evidence_ids, cite_href=None) -> str:
    """The explanation, with [E2] turned into a chip that scrolls to that row.

    A bracket that is not one of this card's evidence ids stays text, so
    a model sentence cannot invent a link. The chip is only a same-page
    anchor (#ev-E2, target=_self). cite_href is accepted and ignored:
    callers used to pass a ?page=&cite= builder, and Streamlit opens
    those markdown links in a new tab, which starts a new session and
    drops the card. The highlight is CSS :target on the row, not ?cite=.
    """
    # Older cards passed a query builder. Using it would reopen the new-tab bug.
    del cite_href
    raw = "" if text is None else str(text)
    if not raw.strip():
        return ""
    known = {str(item) for item in (evidence_ids or []) if str(item or "").strip()}
    bits = ["<div class='fl-explain'>"]
    cursor = 0
    for match in _CITE.finditer(raw):
        bits.append(esc(raw[cursor:match.start()]))
        ident = match.group(1)
        if ident in known:
            href = "#" + _evidence_anchor(ident)
            bits.append(
                f"<a class='fl-cite' href='{esc(href)}' target='_self'>[{esc(ident)}]</a>"
            )
        else:
            bits.append(esc(match.group(0)))
        cursor = match.end()
    bits.append(esc(raw[cursor:]))
    bits.append("</div>")
    return "".join(bits)


def _tier_badge(value) -> tuple[str, str]:
    try:
        tier = int(value)
    except (TypeError, ValueError):
        tier = 4
    if tier < 1 or tier > 4:
        tier = 4
    css = {1: "t1", 2: "t2", 3: "t3", 4: "t4"}[tier]
    return f"T{tier}", css


def _mark_quote(passage: str, quote: str) -> str:
    """Escape the passage, and wrap the quote in <mark> when it really occurs there.

    The mark tags are ours. The passage and the quote are escaped on
    each side of the match, so a <script> inside either one is text.
    """
    if not passage:
        return ""
    quote = (quote or "").strip()
    if not quote:
        return esc(passage)
    index = passage.find(quote)
    if index < 0:
        folded = passage.lower().find(quote.lower())
        if folded < 0:
            return esc(passage)
        index = folded
        quote = passage[index:index + len(quote)]
    end = index + len(quote)
    return f"{esc(passage[:index])}<mark>{esc(passage[index:end])}</mark>{esc(passage[end:])}"


def _row_visible(row: dict, stances, tiers) -> bool:
    if stances is not None:
        allowed = {str(item).strip().lower() for item in stances}
        if row.get("stance") not in allowed:
            return False
    if tiers is not None:
        label, _css = _tier_badge(row.get("tier"))
        allowed_tiers = set()
        for item in tiers:
            text = str(item).strip().lower().replace(" ", "")
            if text.startswith("tier"):
                text = "t" + text[-1:]
            allowed_tiers.add(text)
        if label.lower() not in allowed_tiers:
            return False
    return True


def evidence_html(
    rows,
    *,
    highlight: str = "",
    core_detail_only_ids=None,
    stances=None,
    tiers=None,
) -> str:
    """Evidence cards grouped by independence group.

    The gate counts groups, not pages. Two articles from one outlet are
    one vote, so they sit under one heading. A highlighted citation is
    kept even when a filter would hide it: the chip promised to open it.
    """
    core = {str(item) for item in (core_detail_only_ids or [])}
    hot = str(highlight or "")
    prepared = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        norm = row if "group_id" in row and "netloc" in row else _norm_row(row)
        if hot and norm.get("id") == hot:
            prepared.append(norm)
            continue
        if _row_visible(norm, stances, tiers):
            prepared.append(norm)
    if not prepared:
        return "<p class='fl-muted'>No evidence rows match these filters.</p>"
    bits = []
    for row in prepared:
        stance = str(row.get("stance") or "").strip().lower()
        stance_label = {"supports": "Supports", "refutes": "Refutes", "neutral": "Neutral"}.get(
            stance, "Neutral"
        )
        stance_class = stance if stance in {"supports", "refutes", "neutral"} else "neutral"
        _tier_short, tier_css = _tier_badge(row.get("tier"))
        try:
            tier_num = int(row.get("tier"))
        except (TypeError, ValueError):
            tier_num = 4
        if tier_num < 1 or tier_num > 4:
            tier_num = 4
        host = row.get("netloc") or "unknown source"
        ident = row.get("id") or ""
        hot_class = " is-hot" if hot and ident == hot else ""
        detail = ""
        if ident and ident in core:
            detail = "<span class='fl-detail-tag'>Confirms a detail, not the main claim</span>"
        passage = row.get("passage") or ""
        quote = row.get("quote") or ""
        # The row shows the quote. A passage that is not that quote is
        # still escaped into the HTML, so a tag in the passage cannot run.
        if quote and passage and quote not in passage:
            quote_html = f"“{esc(quote)}”<div class='fl-passage'>{esc(passage)}</div>"
        else:
            body = passage or quote
            marked = _mark_quote(body, quote) if body else ""
            quote_html = f"“{marked}”" if marked else ""
        anchor_id = _evidence_anchor(ident)
        group = row.get("group_id") or ""
        bits.append(
            f"<article class='fl-ev{hot_class}' id='{esc(anchor_id)}'>"
            "<div class='fl-ev-body'>"
            "<div class='fl-ev-top'>"
            f"<span class='fl-ev-id'>{esc(ident)}</span>"
            f"<strong class='fl-host'>{anchor(row.get('url'), host)}</strong>"
            f"<span class='fl-tier {tier_css}'>Tier {tier_num}</span>"
            f"<span class='fl-stance {stance_class}'>{esc(stance_label)}</span>"
            f"<span class='fl-group-id'>{esc(group)}</span>"
            f"{detail}"
            "</div>"
            f"<p class='fl-quote'>{quote_html}</p>"
            "</div></article>"
        )
    return "".join(bits)


# One chip, one sentence. The card never asks a model for this wording.
# "Uses miracle or absolute claim" and "Miracle or absolute claim" are
# the same sign, so the second one is not printed.
_SIGN_SENTENCE = {
    "urgency": "Pushes you to act or forward before you can check.",
    "call to forward": "Asks you to forward it to everyone.",
    "miracle or absolute claim": "Promises a simple fix for a serious problem.",
    "borrowed or vague authority": "Uses a big name to sound official.",
    "free money or guaranteed returns": "Promises easy money.",
    "payment request or suspicious link": "Asks you to pay or click a link.",
    "fear or outrage": "Tries to scare or anger you into sharing.",
    "sensational style": "Uses dramatic wording or capitals to grab attention.",
}
_SIGN_ALIAS = {
    "urgency": "urgency",
    "call to forward": "call to forward",
    "miracle or absolute claim": "miracle or absolute claim",
    "fake or vague authority": "borrowed or vague authority",
    "borrowed or vague authority": "borrowed or vague authority",
    "free money or guaranteed returns": "free money or guaranteed returns",
    "request for personal data or payment": "payment request or suspicious link",
    "suspicious link or contact": "payment request or suspicious link",
    "payment request or suspicious link": "payment request or suspicious link",
    "fear or outrage": "fear or outrage",
    "sensational style": "sensational style",
    "unverifiable source": "borrowed or vague authority",
}


def _sign_key(label: str) -> str:
    """The dictionary key for a flag or a 'Uses …' reason. Empty if it is not a sign."""
    text = " ".join(str(label or "").strip().casefold().split())
    if text.startswith("uses "):
        text = text[5:].strip()
    # "Uses urgency and sensational style" names two signs.
    if " and " in text:
        return ""
    return _SIGN_ALIAS.get(text, "")


def _sign_keys(model: dict) -> list[str]:
    """Distinct signs, first occurrence wins. Family reasons are not signs."""
    from misinfo_agent.warning_level import displayed_flags

    model = model or {}
    found: list[str] = []

    def add(label: str) -> None:
        raw = " ".join(str(label or "").strip().casefold().split())
        if raw.startswith("uses "):
            raw = raw[5:].strip()
        parts = [part.strip() for part in raw.split(" and ")] if " and " in raw else [raw]
        for part in parts:
            key = _SIGN_ALIAS.get(part, "")
            if key and key not in found:
                found.append(key)

    for flag in displayed_flags(model.get("red_flags") or model.get("warning_signs") or [], model):
        add(flag)
    warning = model.get("warning") if isinstance(model.get("warning"), dict) else {}
    for reason in warning.get("reasons") or []:
        text = str(reason or "")
        if "fact-checked" in text.casefold() or "storyline" in text.casefold() or "photo" in text.casefold():
            continue
        add(text)
    block = model.get("suspicious") if isinstance(model.get("suspicious"), dict) else {}
    for row in block.get("warning_signs") or []:
        if isinstance(row, dict):
            add(row.get("label") or "")
    return found


def _family_line(model: dict) -> str:
    """The storyline sentence already on the card, or nothing.

    A family uses storyline_line. A similar or exact fact-check with no
    family still has its 'fact-checked as false by …' reason. No family
    and no similar match hides the tile.
    """
    from misinfo_agent.warning_level import storyline_line

    block = model.get("suspicious") if isinstance(model.get("suspicious"), dict) else {}
    family = block.get("family") if isinstance(block.get("family"), dict) else None
    if family is None:
        patterns = model.get("patterns") if isinstance(model.get("patterns"), dict) else {}
        family = patterns.get("family") if isinstance(patterns.get("family"), dict) else None
    line = storyline_line(family) if family else ""
    if line:
        return line
    warning = model.get("warning") if isinstance(model.get("warning"), dict) else {}
    for reason in warning.get("reasons") or []:
        text = str(reason or "").strip()
        folded = text.casefold()
        if "fact-checked" in folded or "storyline" in folded:
            return text
    kind = str(model.get("match_type") or "").strip().lower()
    if kind in {"exact", "similar"} and str(model.get("seen_claim") or "").strip():
        return str(model.get("seen_claim")).strip()
    return ""


# Fixed wording. 1930 is India's national cyber fraud helpline and
# cybercrime.gov.in is the government reporting portal.
FRAUD_ALERT_TEXT = (
    "This looks like a scam. Do not pay or share details. "
    "If you lost money, call 1930 or report at cybercrime.gov.in."
)

# The scam signs, as _sign_keys names them. _SIGN_ALIAS folds the three
# existing red flags into these two: "Free money or guaranteed returns"
# (easy money), "Request for personal data or payment" (OTP, KYC, bank
# details, a fee), and "Suspicious link or contact". Reusing those signs
# means the box and the chips below it always read the same evidence.
_FRAUD_SIGNS = frozenset({"free money or guaranteed returns", "payment request or suspicious link"})


def fraud_alert_html(model: dict) -> str:
    """The fraud alert box, or nothing.

    Display only. It is worked out here, after the run has finished, and
    reads the model without writing to it, so it cannot move the verdict.
    Working it out at draw time also covers runs stored before this box
    existed, including the pinned demo examples.

    Only True hides it: evidence confirmed that claim, so calling it a
    scam would contradict the verdict. Other keeps it, because a bare
    request such as "share your OTP" can have no checkable claim while
    extract still records the scam sign.
    """
    model = model or {}
    if str(model.get("verdict") or "").strip().casefold() == "true":
        return ""
    # Not gated on the warning band. A run that failed before box 6 has
    # no band, and its scam signs are still worth acting on.
    if not _FRAUD_SIGNS.intersection(_sign_keys(model)):
        return ""
    return f"<div class='fl-fraud' role='note'>{esc(FRAUD_ALERT_TEXT)}</div>"


def warning_html(model: dict) -> str:
    """Rumour pattern under the claim. Empty for True, Other, and a missing band.

    Three tiles: the storyline, the warning signs with one fixed sentence,
    and the warning level with a three-step meter. Priority is drawn
    under the verdict by priority_html, outside these tiles. The
    'this is not the verdict' line is not on this card.
    """
    from misinfo_agent.warning_level import show_warning

    model = model or {}
    if not show_warning(model.get("verdict")):
        return ""
    warning = model.get("warning")
    if not isinstance(warning, dict):
        return ""
    level = str(warning.get("level") or "").strip()
    if level.casefold() not in {"high", "medium", "low"}:
        return ""
    tiles = []
    family = _family_line(model)
    if family:
        extra = _family_extra_html(model)
        tiles.append(
            "<article class='fl-tile'>"
            "<p class='fl-tile-k'>Rumour family</p>"
            f"<p class='fl-tile-body'>{esc(family)}</p>"
            f"{extra}"
            "</article>"
        )
    signs = _sign_keys(model)
    quotes = _sign_quotes(model)
    if signs or quotes:
        chips = "".join(
            f"<span class='fl-chip is-amber'>{esc(key[:1].upper() + key[1:])}</span>"
            for key in signs
        )
        sentence = _SIGN_SENTENCE.get(signs[0], "") if signs else ""
        sentence_html = f"<p class='fl-tile-body'>{esc(sentence)}</p>" if sentence else ""
        quote_html = "".join(f"<p class='fl-sign-quote'>“{esc(text)}”</p>" for text in quotes)
        tiles.append(
            "<article class='fl-tile'>"
            "<p class='fl-tile-k'>What it portrays</p>"
            f"<div class='fl-warn-chips'>{chips}</div>"
            f"{sentence_html}{quote_html}"
            "</article>"
        )
    filled = {"low": 1, "medium": 2, "high": 3}[level.casefold()]
    bars = "".join(
        f"<span class='fl-meter-step{' is-on' if step < filled else ''}'></span>"
        for step in range(3)
    )
    photo = ""
    block = model.get("suspicious") if isinstance(model.get("suspicious"), dict) else {}
    tip = str(block.get("photo_tip") or "").strip()
    if tip:
        photo = f"<p class='fl-tile-body'>{esc(tip)}</p>"
    tiles.append(
        "<article class='fl-tile fl-tile-level'>"
        "<p class='fl-tile-k'>Warning level</p>"
        f"<span class='fl-warn-pill {esc(level.casefold())}'>Warning level: {esc(level)}</span>"
        f"<div class='fl-meter' aria-hidden='true'>{bars}</div>"
        f"{photo}"
        "</article>"
    )
    return (
        "<section class='fl-pattern'>"
        "<p class='fl-tile-k fl-pattern-title'>Rumour pattern</p>"
        f"<div class='fl-tiles'>{''.join(tiles)}</div>"
        "</section>"
    )


def _sign_quotes(model: dict) -> list[str]:
    """Highlighted words from the message. The label is not repeated as a quote."""
    block = model.get("suspicious") if isinstance(model.get("suspicious"), dict) else {}
    quotes = []
    for row in block.get("warning_signs") or []:
        if not isinstance(row, dict):
            continue
        text = str(row.get("text") or "").strip()
        if text and text not in quotes:
            quotes.append(text)
    return quotes[:4]


def _family_extra_html(model: dict) -> str:
    """The trick share and two fact-check links, when a family recorded them.

    true_version is not printed. It would read as the verdict.
    """
    block = model.get("suspicious") if isinstance(model.get("suspicious"), dict) else {}
    family = block.get("family") if isinstance(block.get("family"), dict) else None
    if not family:
        return ""
    bits = []
    trick = str(family.get("manipulation_type") or "").strip()
    if trick:
        share = family.get("share")
        try:
            pct = float(share) * 100.0
            share_text = str(int(round(pct))) if abs(pct - round(pct)) < 0.05 else f"{pct:.1f}"
            bits.append(f"<p class='fl-muted'>Past cases were mostly {esc(trick)} ({esc(share_text)}%)</p>")
        except (TypeError, ValueError):
            bits.append(f"<p class='fl-muted'>Past cases were mostly {esc(trick)}</p>")
    examples = [row for row in (family.get("examples") or []) if isinstance(row, dict)][:2]
    if examples:
        bits.append("<ul class='fl-family-links'>")
        for row in examples:
            site = str(row.get("site") or "").strip() or "Fact-check"
            date = str(row.get("date") or "").strip()
            label = f"{site}, {date}" if date else site
            bits.append(f"<li>{anchor(row.get('url'), label)}</li>")
        bits.append("</ul>")
    return "".join(bits)


def suspicious_html(model: dict) -> str:
    """The expander body. Empty when there is no span, family, or photo tip.

    The band decides whether this is shown. This function only builds the
    details, so a True card that never calls it cannot leak a rumour line.
    Past fact-checks are links that open in a new tab. A keyword family
    quotes the closest member claim. A Gemini name quotes the title.
    """
    from misinfo_agent.warning_level import storyline_line

    block = (model or {}).get("suspicious")
    if not isinstance(block, dict):
        return ""
    signs = [row for row in (block.get("warning_signs") or []) if isinstance(row, dict)]
    family = block.get("family") if isinstance(block.get("family"), dict) else None
    photo = str(block.get("photo_tip") or "").strip()
    if not signs and family is None and not photo:
        return ""
    bits = []
    if signs:
        bits.append("<ul class='fl-suspicious-signs'>")
        for row in signs:
            label = esc(row.get("label"))
            quote = str(row.get("text") or "").strip()
            if quote:
                bits.append(f"<li>{label}: “{esc(quote)}”</li>")
            elif label:
                bits.append(f"<li>{label}</li>")
        bits.append("</ul>")
    if family is not None:
        line = storyline_line(family)
        if line:
            bits.append(f"<p>{esc(line)}</p>")
        trick = str(family.get("manipulation_type") or "").strip()
        if trick:
            share = family.get("share")
            try:
                pct = float(share) * 100.0
                share_text = str(int(round(pct))) if abs(pct - round(pct)) < 0.05 else f"{pct:.1f}"
                bits.append(f"<p>Past cases were mostly {esc(trick)} ({esc(share_text)}%)</p>")
            except (TypeError, ValueError):
                bits.append(f"<p>Past cases were mostly {esc(trick)}</p>")
        examples = [row for row in (family.get("examples") or []) if isinstance(row, dict)][:2]
        if examples:
            bits.append("<ul>")
            for row in examples:
                site = str(row.get("site") or "").strip() or "Fact-check"
                date = str(row.get("date") or "").strip()
                label = f"{site}, {date}" if date else site
                bits.append(f"<li>{anchor(row.get('url'), label)}</li>")
            bits.append("</ul>")
    if photo:
        bits.append(f"<p>{esc(photo)}</p>")
    return "".join(bits)


def warning_signs_html(model: dict, *, heading: bool = True) -> str:
    """The chip row. Hidden entirely for True and Other.

    "Fake or vague authority" is dropped unless a vague phrase is in
    the message. The stored list on the card is not rewritten.
    heading is the old eyebrow. The verdict card passes False so the
    chips sit under the claim without a second title.
    """
    from misinfo_agent.warning_level import displayed_flags, show_warning

    model = model or {}
    if not show_warning(model.get("verdict")):
        return ""
    flags = displayed_flags(model.get("red_flags") or [], model)
    body = flags_html(flags)
    if not heading:
        return body
    return eyebrow("Warning signs") + body


def queue_card_html(row: dict, *, age: str = "") -> str:
    """One waiting case. Verdict, priority, age, and the claim. Not a decision."""
    row = row if isinstance(row, dict) else {}
    label, kind = _verdict_kind(row.get("verdict") or row.get("provisional_verdict"), row.get("gate", ""), "")
    color = _VERDICT_COLOR.get(kind, _VERDICT_COLOR["other"])
    priority = str(row.get("priority") or "").strip()
    claim = str(row.get("claim") or "").strip()
    priority_html = (
        f"<span class='rq-priority'>{esc(priority)}</span>" if priority else ""
    )
    age_html = f"<span class='rq-age'>{esc(age)}</span>" if age else ""
    return (
        "<div class='rq-card'>"
        "<div class='rq-top'>"
        f"<span class='rq-verdict' style='background:{esc(color)}'>{esc(label)}</span>"
        f"{priority_html}{age_html}"
        "</div>"
        f"<p class='rq-claim'>{esc(claim)}</p>"
        "</div>"
    )


def queue_case_label(row: dict, level: str = "") -> str:
    """The review selector row. The band sits between priority and the claim.

    Every row that has a stored level shows it, including True and Other.
    The result card still hides the block for those two. A row with no
    level keeps the old "priority · claim" label.
    """
    row = row if isinstance(row, dict) else {}
    priority = str(row.get("priority") or "Normal").strip() or "Normal"
    claim = str(row.get("claim") or row.get("thread_id") or "").strip()
    shown = str(level or "").strip()
    if shown:
        return f"{priority} · Warning {shown} · {claim}"
    return f"{priority} · {claim}"


def flags_html(flags) -> str:
    chips = []
    for flag in flags or []:
        text = str(flag or "").strip()
        if text:
            chips.append(f"<span class='fl-chip flag'>{esc(text)}</span>")
    if not chips:
        return ""
    return "<div class='fl-flags'>" + "".join(chips) + "</div>"


_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_MONTH_NUM = {name[:3].lower(): index + 1 for index, name in enumerate(_MONTHS)}

# Fixed sentences. vision_status is never printed: an error string from
# the client can carry the key, and the page must not become a channel
# for it.
_VISION_PLAIN = {
    "no_key": "Reverse image search isn't set up",
    "monthly_cap": "Reverse image search limit reached this month",
    "error": "Reverse image search failed; the result uses other evidence only",
}
_VISION_OK = frozenset({"ok", "ran", "done", "ready"})


def image_prompt_html() -> str:
    """The image tab's sentence, plus the size limit it does not replace."""
    return (
        f"<p class='fl-image-prompt'>{esc(IMAGE_TAB_COPY)}</p>"
        "<p class='fl-muted'>Up to 10 MB.</p>"
    )


def image_too_large(size) -> bool:
    """True when the upload is past the 10 MB ingest limit.

    Equal to the limit is still accepted. Ingest rejects only a file
    that is larger than 10 MB.
    """
    try:
        return int(size) > IMAGE_BYTE_LIMIT
    except (TypeError, ValueError):
        return False


def vision_banner_text(provenance) -> str:
    """Plain words for a reverse-image search that did not run.

    Only the three known codes are mapped. Anything else, including a
    status that embeds a key, is dropped rather than shown.
    """
    if not isinstance(provenance, dict):
        return ""
    raw = provenance.get("vision_status", "")
    text = "" if raw is None else str(raw).strip().lower()
    if not text:
        return ""
    token = text.replace("-", "_").split()[0].strip(":,;")
    return _VISION_PLAIN.get(token, "")


def vision_banner_html(provenance) -> str:
    text = vision_banner_text(provenance)
    if not text:
        return ""
    return f"<div class='fl-vision-banner'>{esc(text)}</div>"


def _str_list(value) -> list[str]:
    """Strings from a list. A single string is one tag. Anything else is skipped."""
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if not isinstance(value, (list, tuple)):
        return []
    found = []
    for item in value:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if text:
            found.append(text)
    return found


def _parse_date(value):
    """A (year, month, day) tuple, or None when the string cannot sit on a timeline.

    Year-only and year-month strings still sort. A sentence is undated:
    putting it at the left would pretend it was the earliest copy.
    """
    raw = "" if value is None else str(value).strip()
    if not raw:
        return None
    iso = re.fullmatch(r"(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?", raw)
    if iso:
        year = int(iso.group(1))
        month = int(iso.group(2) or 1)
        day = int(iso.group(3) or 1)
    else:
        written = re.fullmatch(r"(\d{1,2})\s+([A-Za-z]{3,9})\s+(\d{4})", raw)
        if not written:
            return None
        month = _MONTH_NUM.get(written.group(2)[:3].lower())
        if not month:
            return None
        day = int(written.group(1))
        year = int(written.group(3))
    try:
        date(year, month, day)
    except (TypeError, ValueError):
        return None
    return (year, month, day)


def _format_date(value) -> str:
    raw = "" if value is None else str(value).strip()
    parsed = _parse_date(raw)
    if parsed is None:
        return raw
    year, month, day = parsed
    if re.fullmatch(r"\d{4}", raw):
        return raw
    if re.fullmatch(r"\d{4}-\d{2}", raw):
        return f"{_MONTHS[month - 1]} {year}"
    return f"{day} {_MONTHS[month - 1]} {year}"


def _stance_class(value) -> str:
    text = "" if value is None else str(value).strip().lower()
    if text in {"refutes", "refute", "refuted"}:
        return "is-refutes"
    if text in {"supports", "support", "supported"}:
        return "is-supports"
    return "is-neutral"


def _match_words(value) -> str:
    text = "" if value is None else str(value).strip().lower()
    text = text.replace("-", "_").replace(" ", "_")
    if text in {"full", "exact", "full_match"}:
        return "Full match"
    if text in {"partial", "partial_match", "near"}:
        return "Partial match"
    if not text:
        return ""
    words = text.replace("_", " ")
    return words[:1].upper() + words[1:]


def _host_of(row: dict) -> str:
    host = str(row.get("host") or "").strip()
    if host:
        return host
    url = row.get("url") or ""
    try:
        host = urlsplit(str(url)).netloc
    except ValueError:
        host = ""
    return host or "unknown source"


def _image_mime(data: bytes) -> str | None:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _resolve_image(path) -> Path | None:
    """The stored JPEG, if it is a real file.

    A live run stores an absolute path. A fixture stores a file name
    next to the JSON. The path is never written into the page: only
    bytes that pass the image-magic check are embedded, and a missing
    file becomes the empty frame.
    """
    text = "" if path is None else str(path).strip()
    if not text or len(text) > 1024 or any(ch in text for ch in "\x00\r\n"):
        return None
    try:
        candidate = Path(text)
    except (TypeError, ValueError):
        return None
    root = _FIXTURE_DIR.parent.parent
    options = []
    if candidate.is_absolute():
        options.append(candidate)
    else:
        options.append(Path.cwd() / candidate)
        options.append(root / candidate)
        options.append(_FIXTURE_DIR / candidate)
        options.append(_FIXTURE_DIR / candidate.name)
    for option in options:
        try:
            if option.is_file():
                return option
        except OSError:
            continue
    return None


def _embed_image(path) -> str | None:
    resolved = _resolve_image(path)
    if resolved is None:
        return None
    try:
        size = resolved.stat().st_size
        if size <= 0 or size > 2_000_000:
            return None
        data = resolved.read_bytes()
    except OSError:
        return None
    mime = _image_mime(data)
    if mime is None:
        return None
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _thumb_html(path) -> str:
    src = _embed_image(path)
    if not src:
        return (
            "<div class='fl-thumb fl-thumb-missing' role='img' "
            "aria-label='Image not stored'><span>Image not stored</span></div>"
        )
    # src is a data URI we built from magic-checked bytes. It is not the
    # path, and it is not a claim string, so it is not escaped.
    return f"<img class='fl-thumb' alt='Submitted image' src='{src}'>"


def _clue_html(consistency, provenance) -> str:
    consistency = consistency if isinstance(consistency, dict) else {}
    provenance = provenance if isinstance(provenance, dict) else {}
    places = _str_list(consistency.get("place_clues", None))
    times = _str_list(consistency.get("time_clues", None))
    guesses = _str_list(provenance.get("best_guess", None))
    if not places and not times and not guesses:
        return ""
    bits = ["<div class='fl-sees'>", "<p class='fl-sees-title'>What the AI sees</p>"]

    def chips(label: str, items: list[str]) -> None:
        if not items:
            return
        bits.append(f"<div class='fl-clue-k'>{esc(label)}</div><div class='fl-clue-row'>")
        for item in items:
            bits.append(f"<span class='fl-chip fl-clue'>{esc(item)}</span>")
        bits.append("</div>")

    chips("Place", places)
    chips("Time", times)
    # best_guess is the model's description of the pixels. It sits with
    # the clues, under the same "not a verdict" section, so it cannot
    # be read as the card's decision.
    chips("Looks like", guesses)
    bits.append("</div>")
    return "".join(bits)


def _consistency_html(consistency) -> str:
    """Yes is a muted green line. No is an amber list. Anything else is grey.

    Mismatches are listed only for no. A yes that also carries mismatches
    would contradict the line, so those rows stay off the card.
    """
    if not isinstance(consistency, dict) or not consistency:
        return ""
    raw = consistency.get("consistent", None)
    if raw is None or str(raw).strip() == "":
        return ""
    kind = str(raw).strip().lower()
    note = "<p class='fl-observe'>AI observation — not a verdict</p>"
    if kind == "yes":
        return (
            "<div class='fl-cap-yes'>"
            "<p>The caption matches what the image shows.</p>"
            f"{note}</div>"
        )
    if kind == "no":
        items = []
        mismatches = consistency.get("mismatches", None)
        if isinstance(mismatches, (list, tuple)):
            for row in mismatches:
                if not isinstance(row, dict):
                    continue
                detail = str(row.get("detail") or "").strip()
                observed = str(row.get("observed") or "").strip()
                expected = str(row.get("expected") or "").strip()
                if not (detail or observed or expected):
                    continue
                if detail:
                    line = f"{detail}: {observed} vs {expected}"
                else:
                    line = f"{observed} vs {expected}"
                items.append(f"<li>{esc(line)}</li>")
        listing = f"<ul>{''.join(items)}</ul>" if items else ""
        return (
            "<div class='fl-cap-no'>"
            "<p>The caption does not match the image.</p>"
            f"{listing}{note}</div>"
        )
    return (
        "<div class='fl-cap-unclear'>"
        "<p>It is unclear whether the caption matches the image.</p>"
        f"{note}</div>"
    )


def _match_body_html(row: dict, *, visible: bool) -> str:
    host = _host_of(row)
    tier_label, tier_css = _tier_badge(row.get("tier", None))
    kind = _match_words(row.get("match", ""))
    quote = str(row.get("quote") or "").strip()
    klass = "fl-undated-body" if visible else "fl-tl-pop"
    bits = [
        f"<div class='{klass}'>",
        f"<strong>{esc(host)}</strong> ",
        f"<span class='fl-tier {tier_css}'>{esc(tier_label)}</span>",
    ]
    if kind:
        bits.append(f" <span class='fl-muted'>{esc(kind)}</span>")
    if quote:
        bits.append(f"<p class='fl-tl-quote'>{esc(quote)}</p>")
    # safe_href drops javascript: and data:. The host still shows as text.
    if safe_href(row.get("url", "")):
        bits.append(f"<div>{anchor(row.get('url', ''), 'View page')}</div>")
    bits.append("</div>")
    return "".join(bits)


def _split_same_and_similar(matches) -> tuple[list[dict], list[dict]]:
    """Full matches are this file. Partials are similar images.

    A page hit only says the URL contained a picture. It is not this
    file either, so it sits with the similar images and cannot become
    the first-seen date.
    """
    if not isinstance(matches, (list, tuple)):
        return [], []
    same = []
    similar = []
    for item in matches:
        if not isinstance(item, dict):
            continue
        if str(item.get("match") or "").strip().lower() == "full":
            same.append(item)
        else:
            similar.append(item)
    return same, similar


def _similar_html(rows: list[dict]) -> str:
    """Lookalikes. Not the timeline of this file."""
    if not rows:
        return ""
    dated, undated = _split_matches(rows)
    body = _timeline_html(dated) + _undated_html(undated)
    if not body:
        return ""
    return (
        "<section class='fl-similar'>"
        "<p class='fl-muted'>Similar images</p>"
        f"{body}"
        "</section>"
    )


def _split_matches(matches) -> tuple[list[dict], list[dict]]:
    if not isinstance(matches, (list, tuple)):
        return [], []
    dated = []
    undated = []
    for item in matches:
        if not isinstance(item, dict):
            continue
        when = _parse_date(item.get("date", None))
        if when is None:
            undated.append(item)
        else:
            dated.append((when, item))
    dated.sort(key=lambda pair: pair[0])
    return [item for _when, item in dated], undated


def _first_seen_html(provenance: dict) -> str:
    first = provenance.get("first_seen", None) if isinstance(provenance, dict) else None
    if not isinstance(first, dict):
        return ""
    when = _format_date(first.get("date", ""))
    host = str(first.get("host") or "").strip()
    if not host:
        try:
            host = urlsplit(str(first.get("url") or "")).netloc
        except ValueError:
            host = ""
    if not when and not host and not safe_href(first.get("url", "")):
        return ""
    tier_label, tier_css = _tier_badge(first.get("tier", None))
    link = anchor(first.get("url", ""), "View page") if safe_href(first.get("url", "")) else ""
    host_html = esc(host) if host else "Unknown host"
    date_html = esc(when) if when else "Date unknown"
    return (
        "<div class='fl-first'>"
        "<p class='fl-first-title'>First seen online</p>"
        f"<p class='fl-first-date'>{date_html}</p>"
        f"<p class='fl-first-meta'>{host_html} "
        f"<span class='fl-tier {tier_css}'>{esc(tier_label)}</span> "
        f"{link}</p>"
        "</div>"
    )


def _timeline_html(dated: list[dict]) -> str:
    if not dated:
        return ""
    # Oldest is first after the sort, and it is the point the section
    # is about, so it is coral and larger even when its stance is
    # support or neutral. Later points keep the stance colour.
    bits = ["<div class='fl-timeline'><div class='fl-tl-row'>"]
    for index, row in enumerate(dated):
        classes = f"fl-tl-point {_stance_class(row.get('stance', ''))}"
        if index == 0:
            classes += " is-first"
        when = _format_date(row.get("date", ""))
        ident = f"fl-tl-{index}"
        bits.append(
            f"<div class='{classes}'>"
            f"<input class='fl-tl-toggle' type='checkbox' id='{ident}'>"
            f"<label class='fl-tl-mark' for='{ident}'>"
            f"<span class='fl-tl-dot'></span>"
            f"<span class='fl-tl-date'>{esc(when)}</span>"
            "</label>"
            f"{_match_body_html(row, visible=False)}"
            "</div>"
        )
    bits.append("</div></div>")
    return "".join(bits)


def _undated_html(rows: list[dict]) -> str:
    if not rows:
        return ""
    bits = ["<div class='fl-undated'>", "<p class='fl-muted'>Undated matches</p>"]
    for row in rows:
        bits.append(
            "<article class='fl-undated-row'>"
            f"<span class='fl-tl-dot {_stance_class(row.get('stance', ''))}'></span>"
            f"{_match_body_html(row, visible=True)}"
            "</article>"
        )
    bits.append("</div>")
    return "".join(bits)


def _distance_text(value) -> str:
    if value is None or value == "":
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if number != number:
        return ""
    return f" · distance {number:.2f}"


def _image_memory_html(hit) -> str:
    """Same shell as the text 'Seen before' block. Verdict and first seen only.

    thread_id is the run id. It does not help a reader judge the photo,
    so it stays off the card.
    """
    if not isinstance(hit, dict) or not hit:
        return ""
    verdict = str(hit.get("verdict") or "").strip()
    first = hit.get("first_seen", None)
    when = ""
    host = ""
    url = ""
    if isinstance(first, dict):
        when = _format_date(first.get("date", ""))
        host = str(first.get("host") or "").strip()
        url = first.get("url", "") or ""
    elif first is not None:
        when = _format_date(first)
    if not verdict and not when and not host:
        return ""
    label = verdict or "Earlier check"
    when_text = when or "date unknown"
    host_html = f" {esc(host)}" if host else ""
    link = f"<div>{anchor(url, 'Read the earlier check')}</div>" if safe_href(url) else ""
    return (
        "<section class='fl-seen fl-image-seen'>"
        "<div class='fl-eyebrow'>— Seen before</div>"
        f"<div><strong>{esc(label)}</strong>"
        f" <span class='fl-muted'>{esc(when_text)}{esc(_distance_text(hit.get('distance', None)))}</span>"
        f"{host_html}</div>"
        f"{link}"
        "</section>"
    )


def _is_image_model(model: dict) -> bool:
    """True for an image submission, including one whose new fields arrived first.

    input_type is the real signal. A card that already carries a path or
    a provenance dict is treated as an image too, so a result written
    before input_type was copied still shows the section. A text card
    has none of these, so it stays a text card.
    """
    if str(model.get("input_type") or "").strip().lower() == "image":
        return True
    if str(model.get("image_path") or "").strip():
        return True
    for key in ("image_provenance", "image_consistency", "image_memory_hit"):
        value = model.get(key)
        if isinstance(value, dict) and value:
            return True
    return False


def _empty_provenance_html(provenance: dict, dated: list, undated: list) -> str:
    """A finished search with nothing to plot. A skipped search stays quiet.

    no_key, the monthly cap, and an error already have a banner. Adding
    'nothing found' under those would claim a search that did not happen.
    """
    if not isinstance(provenance, dict) or not provenance:
        return ""
    if vision_banner_text(provenance):
        return ""
    status = str(provenance.get("vision_status") or "").strip().lower()
    if status not in _VISION_OK:
        return ""
    if dated or undated or isinstance(provenance.get("first_seen", None), dict):
        return ""
    return "<p class='fl-muted'>No earlier copies were found online.</p>"


def image_check_html(model: dict) -> str:
    """The image block. Empty for a text or link card.

    Order is the reading order: what was uploaded, whether the caption
    fits it, where the pixels were first seen, then the dated copies.
    """
    model = model if isinstance(model, dict) else {}
    if not _is_image_model(model):
        return ""
    provenance = model.get("image_provenance", None)
    if not isinstance(provenance, dict):
        provenance = {}
    consistency = model.get("image_consistency", None)
    caption = str(model.get("caption") or "").strip()
    if caption:
        caption_html = f"<p class='fl-caption'>{esc(caption)}</p>"
    else:
        caption_html = "<p class='fl-caption fl-muted'>No caption supplied.</p>"
    full, similar = _split_same_and_similar(provenance.get("matches", None))
    dated, undated = _split_matches(full)
    return "".join((
        "<section class='fl-image'>",
        eyebrow("Image check"),
        vision_banner_html(provenance),
        "<div class='fl-image-top'>",
        "<div class='fl-thumb-col'>",
        _thumb_html(model.get("image_path", "")),
        _clue_html(consistency, provenance),
        "</div>",
        "<div class='fl-cap-col'>",
        caption_html,
        _consistency_html(consistency),
        "</div>",
        "</div>",
        _first_seen_html(provenance),
        _timeline_html(dated),
        _undated_html(undated),
        _similar_html(similar),
        _empty_provenance_html(provenance, dated, undated or similar),
        _image_memory_html(model.get("image_memory_hit", None)),
        "</section>",
    ))


def card_html(model: dict, *, cite_href=None, highlight: str = "") -> str:
    """The static card: banner, verdict, image check, source lean, seen-before, evidence, correction.

    Everything that is a string from the claim is in this HTML, including
    the correction the card is willing to show. The image block is empty
    unless this card is an image submission. The model's memory guess is
    stored on the model and is not drawn. cite_href is ignored.
    Explanation chips are always #ev-E1 anchors.
    """
    model = model or {}
    ids = [row.get("id") for row in model.get("evidence") or [] if isinstance(row, dict) and row.get("id")]
    # C1 is the reused fact-check. A similar or none hit is not that chip.
    if str(model.get("match_type") or "").lower() == "exact":
        ids.append("C1")
    return "".join((
        search_banner_html(model),
        verdict_html(model),
        image_check_html(model),
        evidence_lean_html(model),
        photo_lean_html(model),
        seen_html(model),
        explanation_html(model.get("explanation", ""), ids, cite_href),
        evidence_html(
            model.get("evidence") or [],
            highlight=highlight,
            core_detail_only_ids=model.get("core_detail_only_ids") or [],
        ),
        correction_html(model),
    ))


def how_it_works_html() -> str:
    """The five-stage map and the counts already written in the questionnaire.

    52,099 fact-checks and 15 checkers are section A. 910 storylines and
    396 tight families are the pattern layer the page is asked to name.
    The three result cards are the gate-replay table in section D of
    docs/questionnaire_numbers.md. No other score is invented here.
    """
    stages = (
        ("Read", "Turn a forward, a link, or a photo and caption into one claim."),
        ("Remember", "Look through 52,099 past fact-checks from 15 Indian fact-checkers."),
        ("Search", "Look for pages that support the claim or refute it. A repeat rumour skips this."),
        ("Weigh", "Read the passages and group sources that are not independent of each other."),
        ("Decide", "Fixed rules pick False, Misleading, True, or Unverifiable."),
    )
    bits = [
        "<section class='hiw'>",
        "<h2 class='hiw-title'>How it works</h2>",
        "<p class='hiw-intro'>The model reads and writes. Evidence and rules decide. "
        "When two independent credible sources cannot be found, the result is Unverifiable.</p>",
        "<div class='hiw-pipe'>",
    ]
    for index, (title, body) in enumerate(stages):
        if index:
            bits.append("<div class='hiw-arrow' aria-hidden='true'>→</div>")
        bits.append(
            "<article class='hiw-card'>"
            f"<h3>{esc(title)}</h3>"
            f"<p>{esc(body)}</p>"
            "</article>"
        )
    bits.append("</div>")
    bits.append("<div class='hiw-panels'>")
    bits.append(
        "<article class='hiw-panel'>"
        "<h3>Rules decide, not the AI</h3>"
        "<p>The model writes the explanation and the correction. It does not pick the verdict. "
        "The gate counts independent groups. A group that both supports and refutes counts on neither side. "
        "One source is not enough.</p>"
        "</article>"
        "<article class='hiw-panel'>"
        "<h3>Trust tiers</h3>"
        "<p><strong>T1</strong> Government and the office the claim names. rbi.org.in, pib.gov.in, who.int.</p>"
        "<p><strong>T2</strong> A newsroom with a corrections desk. thehindu.com, reuters.com, bbc.com.</p>"
        "<p><strong>T3</strong> A real organisation that is not that newsroom. An encyclopedia, a hospital, a smaller paper.</p>"
        "<p><strong>T4</strong> A blog, or a host that has not been checked.</p>"
        "</article>"
        "<article class='hiw-panel'>"
        "<h3>Rumour families</h3>"
        "<p><strong>910</strong> storylines in the archive. <strong>396</strong> are tight enough to treat as one story. "
        "A tight match says the wording has been fact-checked before. It is not itself the verdict.</p>"
        "</article>"
    )
    bits.append("</div>")
    bits.append("<div class='hiw-stats'>")
    for figure, label in (
        ("10 of 14", "50-claim replay, 3-class correct"),
        ("12 of 13", "16 established facts, 3-class correct"),
        ("22 of 27", "Combined, 3-class correct"),
    ):
        bits.append(
            "<article class='hiw-stat'>"
            f"<p class='hiw-figure'>{esc(figure)}</p>"
            f"<p>{esc(label)}</p>"
            "</article>"
        )
    bits.append("</div>")
    # The sentence under the three cards. It is the questionnaire's own
    # definition of the table, including the 2-class reading of that table.
    bits.append(
        "<p class='hiw-line'>Accuracy is correct decided claims over decided claims. "
        "A decided claim has verdict False, Misleading, or True and needs_human false. "
        "The 2-class score treats False and Misleading as not-true and leaves True as True: "
        "13 of 14, 13 of 13, and 26 of 27. Gate replay on the stored threads. No new search.</p>"
    )
    bits.append("</section>")
    return "".join(bits)


def eyebrow(text: str) -> str:
    return f"<p class='fl-eyebrow'>— {esc(text)}</p>"


def queue_summary_html(row: dict, evidence_count) -> str:
    """One paused run. The verdict is provisional unless the row says it is not.

    A queue row is a pause. Showing the bare word False here is how a
    draft gets read as the stored verdict, so a missing provisional
    flag still draws the band.
    """
    row = row if isinstance(row, dict) else {}
    verdict = row.get("provisional_verdict", row.get("verdict", None))
    model = {
        "verdict": verdict,
        "claim": row.get("claim", "") or "",
        "priority": row.get("priority", "") or "",
        "confidence": row.get("confidence", None),
        "provisional": bool(row.get("provisional", True)),
        "review_reason": row.get("review_reason", row.get("reason", "")) or "",
        "review_status": row.get("review_status", "") or "",
        "alert_pending_approval": bool(row.get("alert_pending_approval", False)),
        "gate": row.get("gate", "") or "",
        "unverifiable_plain": plain_unverifiable(row.get("unverifiable_reason", "")),
        "refute_kind": _refute_kind(row, {}),
    }
    count = "—"
    if evidence_count is not None:
        try:
            count = str(int(evidence_count))
        except (TypeError, ValueError):
            count = "—"
    return (
        "<div class='fl-panel'>"
        + verdict_html(model, compact=True)
        + f"<p class='fl-muted'>Evidence rows: {esc(count)}</p>"
        + "</div>"
    )
