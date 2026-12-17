"""The checker people use. One claim in, a card or a review pause out.

Started with `streamlit run app/streamlit_app.py`. The page calls the
pipeline and draws what that already decided. It does not score a
verdict and it does not search on its own.

Four pages share one process. A run sets a busy flag and the next pass
is the run, so a second claim cannot start beside it. BGE-M3 and the
memory index load once per process, and only when a real check starts:
a fixture URL must not pay for the encoder or touch the shared index.

`?fixture=` draws a recorded card and does not call the pipeline.
SEARCH_CACHE_ONLY defaults on so a demo does not spend the remaining
November credits. The counter over-counts; the cap is 1000 until 1 Dec.
"""

from __future__ import annotations

import base64
import logging
import os
import time
import socket
import sqlite3
import sys
import urllib.error
import uuid
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import requests
import streamlit as st

import misinfo_agent.config as config
from app import components, theme
from app.demo_replay import ReplayError, load_pinned_run
from app.examples import LINK, PHOTO, TEXT, photo_path
from app.pipeline_stream import display_hold, stream_pipeline
from misinfo_agent.fetch import FetchError
from misinfo_agent.llm import LLMError, LLMQuotaError
from misinfo_agent.search import MONTHLY_COUNT_PATH, SearchError, SearchQuotaError

# Off before any widget. A rerun that fails before the switch is drawn
# must not inherit "on" from a previous experiment in this process.
# Box 11 reads the submission count as reach. A check is not a forward.
config.RECORD_SUBMISSIONS = False

log = logging.getLogger("misinfo_app")

_VERDICTS = ("False", "Misleading", "True", "Unverifiable", "Other")
_PAGES = {"check", "review", "history", "how"}
_STANCES = ("Supports", "Refutes", "Neutral")
_TIERS = ("Tier 1", "Tier 2", "Tier 3", "Tier 4")

_NETWORK = (
    TimeoutError,
    ConnectionError,
    socket.timeout,
    socket.gaierror,
    urllib.error.URLError,
    requests.RequestException,
)

# "Withheld (error)" is not a verdict the gate chose. An assess API
# failure is stored as Unverifiable so the card still has a sentence.
# The two history charts keep that outage off the Unverifiable count
# and paint it grey. The history table still shows the stored label.
_VERDICT_RANGE = [
    "False", "Misleading", "True", "Unverifiable", "Other", "Withheld", "Undecided",
    "Withheld (error)",
]
# Same pills as the card. Withheld (error) stays the grey that is not
# Unverifiable, so an outage is not painted as a decision.
_VERDICT_COLORS = [
    "#B42318", "#B54708", "#1E6B3A", "#6B7280", "#1F2328", "#1F2328", "#1F2328",
    "#9AA0A6",
]
_WITHHELD_ERROR = "Withheld (error)"


def friendly(exc: BaseException) -> str:
    """A sentence for the page. The exception text stays in the terminal.

    Quota is named on its own so a person does not keep retrying a day
    or a month that is already spent. A search failure and a model
    failure look the same on the page: both mean this check did not
    finish, and the page must not show a verdict for it.
    """
    if isinstance(exc, LLMQuotaError):
        return "The checker has reached its limit for today. Please try again tomorrow."
    if isinstance(exc, SearchQuotaError):
        return "Web search has reached its limit. Please try again later."
    if isinstance(exc, (LLMError, SearchError, FetchError)) or isinstance(exc, _NETWORK):
        return "The checker couldn't finish this one. Please try again in a moment."
    if isinstance(exc, FileNotFoundError):
        return "The checker's memory of past fact-checks isn't available on this machine."
    if isinstance(exc, (ValueError, OSError, TypeError)):
        return "That input couldn't be read. Check the message, link, or screenshot and try again."
    return "Something went wrong while checking this. Please try again."


def _query_value(name: str) -> str:
    raw = st.query_params.get(name, "")
    if isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else ""
    return "" if raw is None else str(raw).strip()


def _page() -> str:
    page = _query_value("page") or "check"
    return page if page in _PAGES else "check"


def _fixture() -> str:
    return _query_value("fixture")


@st.cache_resource(show_spinner=False)
def load_checker():
    """One BGE-M3 and one memory index for this process.

    Streamlit reruns the script on every click. The cache is what still
    holds the model when a rerun imports the package again. A second
    encoder would use the memory twice and might not be the 256-token
    window the index was built with. Called from a real check only: a
    fixture must not load it.
    """
    from misinfo_agent.memory import get_encoder, get_memory

    get_encoder()
    return get_memory()


def _review_api():
    """The new review helpers, or nothing when this process is on the old module.

    apply_review and get_card are landing with the engine. Importing
    them by name would break the page until that merge. getattr is the
    same idea as a try/except around the import: absent means use the
    pause-and-resume path the graph already has.
    """
    try:
        from misinfo_agent import review as review_mod
    except Exception:
        return None, None, None
    return (
        getattr(review_mod, "list_pending", None),
        getattr(review_mod, "apply_review", None),
        getattr(review_mod, "get_card", None),
    )


def _call_list_pending():
    list_pending, _apply, _card = _review_api()
    if list_pending is None:
        return []
    try:
        rows = list_pending()
    except TypeError:
        rows = list_pending(config.DATA_DIR / "audit.db")
    return rows if isinstance(rows, list) else []


def _pending_count() -> int:
    try:
        _reviewer()
        return len(_call_list_pending())
    except PermissionError:
        return 0
    except Exception:
        log.exception("pending count failed")
        return 0


def _queue_levels(rows) -> dict:
    """Warning band for each queue row, from the stored card.

    A card that cannot be opened leaves that row without a band. The
    selector still shows priority and the claim.
    """
    levels = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        ident = str(row.get("thread_id") or "")
        if not ident:
            continue
        try:
            card = _get_card(ident)
        except Exception:
            log.exception("queue warning level failed")
            continue
        warning = card.get("warning") if isinstance(card, dict) else None
        if isinstance(warning, dict) and str(warning.get("level") or "").strip():
            levels[ident] = str(warning.get("level")).strip()
    return levels


def _get_card(thread_id: str) -> dict:
    """The stored card for one thread. Empty when it cannot be read.

    A lock on the checkpoint is a dash, not a crash: the other process
    may be writing the same file. The new get_card is preferred. The
    old path reads the pause summary, then the checkpoint's result.
    """
    if not thread_id:
        return {}
    _list, _apply, get_card = _review_api()
    if get_card is not None:
        try:
            card = get_card(thread_id)
        except Exception:
            log.exception("get_card failed")
            card = None
        if isinstance(card, dict):
            return card
    try:
        from misinfo_agent.graph import build_graph, paused_review

        paused = paused_review(thread_id)
        if isinstance(paused, dict) and paused:
            return paused
        graph = build_graph()
        snap = graph.get_state({"configurable": {"thread_id": thread_id}})
        values = getattr(snap, "values", None) or {}
        if isinstance(values, dict):
            return values
    except Exception:
        log.exception("checkpoint card failed")
    return {}


# A deployed desk with no OIDC stays closed. A developer opening this
# process on their own machine has no secrets file and still needs the
# queue. The host has to be one we can see, and every host we can see
# has to be loopback. An empty request is not local: AppTest and a
# proxy that hid the host both stay fail-closed.
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1"})


def _secrets_section(name: str):
    """One secrets table, or nothing when the file or the table is absent."""
    try:
        return st.secrets.get(name, {})
    except (FileNotFoundError, KeyError):
        return {}


def _auth_configured() -> bool:
    """True when [auth] is present. An empty table is not a configured provider."""
    return bool(_secrets_section("auth"))


def _hostname_from_url(url: str) -> str:
    return (urlsplit(url or "").hostname or "").lower()


def _hostname_from_host_header(header: str) -> str:
    """Host without the port. A bare IPv6 value is left intact."""
    text = (header or "").strip().lower()
    if not text:
        return ""
    if text.startswith("["):
        end = text.find("]")
        return text[1:end] if end > 1 else ""
    if text.count(":") == 1:
        text = text.split(":", 1)[0]
    return text.strip(".")


def _request_hostnames() -> list[str]:
    """Hosts this session actually presented. Empty when the request hid them."""
    found: list[str] = []
    try:
        header = str(st.context.headers.get("Host", "") or "")
    except Exception:
        header = ""
    header_host = _hostname_from_host_header(header)
    if header_host:
        found.append(header_host)
    try:
        raw = st.context.url or ""
    except Exception:
        raw = ""
    url_host = _hostname_from_url(str(raw)) if raw else ""
    if url_host and url_host not in found:
        found.append(url_host)
    return found


def _served_locally() -> bool:
    """True only when the browser host is localhost or 127.0.0.1."""
    names = _request_hostnames()
    return bool(names) and all(name in _LOCAL_HOSTS for name in names)


def _local_operator() -> bool:
    """Unsigned local desk. A configured [auth] section never takes this path."""
    return (not _auth_configured()) and _served_locally()


def _reviewer() -> str:
    # Checked before the provider so the queue badge can count rows on
    # this machine. A remote host still goes through reviewer_identity
    # and raises, which keeps the badge at zero.
    if _local_operator():
        return "local|operator"
    from misinfo_agent.review_access import reviewer_identity
    # The review table is an AttrDict, not a plain dict. Read it the same
    # way as before: a missing file or a missing table is an empty allowlist.
    try:
        settings = st.secrets.get("review", {})
        allowed = list(settings.get("allowed_subjects", []))
    except (FileNotFoundError, KeyError):
        allowed = []
    return reviewer_identity(st.user.to_dict(), allowed)


def _require_reviewer() -> str | None:
    try:
        actor = _reviewer()
    except PermissionError as exc:
        st.info(str(exc))
        if _auth_configured():
            if st.user.to_dict().get("is_logged_in"):
                if st.button("Sign out"):
                    st.logout()
            elif st.button("Sign in to review", type="primary"):
                st.login()
        else:
            st.caption("The administrator must configure OIDC sign-in and the reviewer allowlist before this desk can be used.")
        return None
    # Review and History are the only callers. The badge uses _reviewer
    # alone, so this line does not appear on Check.
    if actor == "local|operator":
        st.caption("Local mode, sign-in not configured")
    return actor


def _apply_review(job: dict):
    # Recheck the current provider identity when executing, never trust a job's actor.
    actor = _reviewer()
    from misinfo_agent.review import apply_review
    return apply_review(job.get("thread_id") or "", job.get("review_action") or "",
                        verdict=job.get("verdict"), correction=job.get("correction"), note=job.get("note"),
                        reviewer_id=actor, expected_revision=job.get("expected_revision") or "",
                        evidence_ids=job.get("evidence_ids") or [], override=bool(job.get("override")))


def _search_used() -> int:
    """This UTC month's Tavily count. A missing file is zero, not an error.

    The file is the bill. Reading it does not increment it. A lock or a
    half-written file shows zero rather than a guessed number.
    """
    try:
        from datetime import datetime, timezone

        payload = __import__("json").loads(MONTHLY_COUNT_PATH.read_text(encoding="utf-8"))
        key = datetime.now(timezone.utc).strftime("%Y-%m")
        return int(payload.get(key, 0))
    except Exception:
        return 0


def _model_used() -> int:
    try:
        from misinfo_agent.llm import calls_today

        return int(calls_today())
    except Exception:
        return 0


def _quota_html() -> str:
    return components.quota_html(
        _model_used(),
        int(config.LLM_DAILY_MAX),
        _search_used(),
        int(config.TAVILY_MONTHLY_MAX),
    )


def _apply_cache_only() -> None:
    """Demo mode is on unless the switch says otherwise.

    The search client reads the environment at call time. Setting it
    here, and not only inside the run, means a stray call in this
    process still misses closed rather than billing a search. The
    monthly cap is already the reason the default is on.
    """
    if st.session_state.get("demo_cache_only", True):
        os.environ["SEARCH_CACHE_ONLY"] = "1"
    else:
        os.environ.pop("SEARCH_CACHE_ONLY", None)


def _normalize_url(text: str) -> str | None:
    raw = (text or "").strip()
    if not raw or any(ch.isspace() for ch in raw):
        return None
    if not raw.lower().startswith(("http://", "https://")):
        raw = "https://" + raw
    parts = urlsplit(raw)
    if parts.scheme not in {"http", "https"} or not parts.netloc or "." not in parts.netloc:
        return None
    return raw


def _init_state() -> None:
    st.session_state.setdefault("busy", False)
    st.session_state.setdefault("job", None)
    st.session_state.setdefault("check_view", None)
    st.session_state.setdefault("error", None)
    st.session_state.setdefault("error_page", "check")
    st.session_state.setdefault("form_error", None)
    st.session_state.setdefault("example_image", None)
    st.session_state.setdefault("selected_example", None)
    st.session_state.setdefault("demo_cache_only", True)
    st.session_state.setdefault("record_submissions", False)
    st.session_state.setdefault("input_mode", "Text")
    st.session_state.setdefault("input_label", "Text")
    st.session_state.setdefault("claim_text", "")
    st.session_state.setdefault("link_url", "")
    st.session_state.setdefault("caption_text", "")
    st.session_state.setdefault("review_toast", None)
    st.session_state.setdefault("review_result", None)


def _apply_example() -> None:
    pending = st.session_state.pop("pending_fill", None)
    if not pending:
        return
    # Applied before the widgets exist. Setting a widget key after the
    # widget is drawn is rejected, so the chip only stores a request.
    # The segmented control shows a label. The job still stores Text,
    # Link, or Image, which is what the pipeline already understands.
    st.session_state.input_label = {
        "Text": "Text",
        "Link": "Link",
        "Image": "Photo + caption",
    }.get(pending["mode"], "Text")
    if pending["mode"] == "Text":
        st.session_state.claim_text = pending["text"]
        st.session_state.example_image = None
    elif pending["mode"] == "Image":
        # A missing file still replays the stored card. The preview is
        # the only thing that needs the bytes.
        st.session_state.example_image = pending.get("image")
        st.session_state.caption_text = pending.get("caption") or ""
    elif pending["mode"] == "Link":
        st.session_state.link_url = pending["url"]


def _examples_for(mode: str) -> tuple:
    if mode == "Image":
        return PHOTO
    if mode == "Link":
        return LINK
    return TEXT


def _flat(text: str) -> str:
    """The words, with one space between them.

    A leading space, a blank line, or a double space is not a different
    claim. A changed word still is.
    """
    return " ".join(str(text or "").split())


def _example_unchanged(mode: str, example: dict, *, text: str, url: str, image, caption: str) -> bool:
    """True when the box still holds this example, with nothing typed over it.

    Spaces and line breaks are ignored. A different photo, or a rewritten
    caption, is an edit. The pinned run is only for the stored example.
    """
    if mode == "Text":
        return _flat(text) == _flat(example.get("input") or "")
    if mode == "Link":
        return _flat(url) == _flat(example.get("input") or "")
    if _flat(caption) != _flat(example.get("input") or ""):
        return False
    if not isinstance(image, (bytes, bytearray)) or not example.get("image"):
        return False
    try:
        pinned = photo_path(example["image"]).read_bytes()
    except OSError:
        return False
    return bytes(image) == pinned


def _pinned_example(mode: str, *, text: str, url: str, image, caption: str) -> dict | None:
    """The example whose stored run should play, or None if the box was edited."""
    for example in _examples_for(mode):
        if _example_unchanged(mode, example, text=text, url=url, image=image, caption=caption):
            if str(example.get("thread_id") or "").strip():
                return example
    return None


def _sync_selected_example() -> None:
    """Drop the teal border once the box no longer matches the chip.

    The card below is left alone. A new check is what replaces it.
    """
    picked = st.session_state.get("selected_example")
    if not isinstance(picked, dict):
        return
    mode = str(picked.get("mode") or "")
    try:
        index = int(picked.get("index"))
    except (TypeError, ValueError):
        st.session_state.selected_example = None
        return
    rows = _examples_for(mode)
    if index < 0 or index >= len(rows):
        st.session_state.selected_example = None
        return
    image = st.session_state.get("example_image")
    if not _example_unchanged(
        mode,
        rows[index],
        text=st.session_state.get("claim_text") or "",
        url=st.session_state.get("link_url") or "",
        image=image,
        caption=st.session_state.get("caption_text") or "",
    ):
        st.session_state.selected_example = None


def _queue_example(mode: str, example: dict, index: int = 0) -> None:
    """Put the example in the box. Do not start a check.

    The photo bytes come from data/examples/photos/, which is not in git.
    A missing file is a caption on the form, not a crash of the page.
    The verdict already on screen stays until Check claim or Enter.
    """
    if mode == "Image":
        path = photo_path(example["image"])
        try:
            payload = path.read_bytes()
        except OSError:
            st.session_state.form_error = "That example photo is not on this machine."
            st.session_state.pending_fill = {
                "mode": "Image",
                "caption": example["input"],
            }
            st.session_state.selected_example = None
            return
        st.session_state.form_error = None
        st.session_state.pending_fill = {
            "mode": "Image",
            "image": payload,
            "caption": example["input"],
        }
    else:
        st.session_state.form_error = None
        if mode == "Link":
            st.session_state.pending_fill = {"mode": "Link", "url": example["input"]}
        else:
            st.session_state.pending_fill = {"mode": "Text", "text": example["input"]}
    st.session_state.selected_example = {"mode": mode, "index": index}


def _start_job(job: dict) -> None:
    if st.session_state.get("busy"):
        return
    job["cache_only"] = bool(st.session_state.get("demo_cache_only", True))
    job["record"] = bool(st.session_state.get("record_submissions", False))
    st.session_state.job = job
    st.session_state.busy = True
    st.session_state.error = None
    st.rerun()


def _stage_image(data: bytes) -> Path:
    """A path for the pipeline. The checkpointer must not store the pixels."""
    folder = config.UPLOADS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"submit-{uuid.uuid4().hex}.png"
    path.write_bytes(data)
    return path


def _run_flags(job: dict) -> None:
    config.RECORD_SUBMISSIONS = bool(job.get("record"))
    if job.get("cache_only", True):
        os.environ["SEARCH_CACHE_ONLY"] = "1"
    else:
        os.environ.pop("SEARCH_CACHE_ONLY", None)


def _clear_flags() -> None:
    config.RECORD_SUBMISSIONS = False
    _apply_cache_only()


def _run_job() -> None:
    job = st.session_state.get("job") or {}
    try:
        # A pinned example reads a checkpoint. It must not flip the
        # search flag or load the checker: those are for a live claim.
        if job.get("action") == "replay":
            _run_replay(job)
        else:
            _run_flags(job)
            if job.get("action") == "review":
                _run_review(job)
            else:
                _run_check(job)
    except Exception as exc:
        log.exception("check failed")
        print(f"APP_ERROR {type(exc).__name__}: {exc}", flush=True)
        from misinfo_agent.review_store import ReviewValidationError
        st.session_state.error = (
            str(exc) if job.get("action") == "review" and isinstance(exc, (ReviewValidationError, PermissionError))
            else friendly(exc)
        )
        st.session_state.error_page = job.get("page") or "check"
    finally:
        _clear_flags()
        st.session_state.job = None
        st.session_state.busy = False
    st.rerun()


def _run_check(job: dict):
    with st.spinner("Loading the checker…"):
        load_checker()
    outcome: dict = {}
    ran: list = []
    # Cache-only checks finish before a person can see a stage. The hold
    # is between paints only. It does not change what the pipeline returns.
    cache_only = bool(job.get("cache_only", True))
    reveal = 0
    shown_at = time.perf_counter()
    placeholder = st.empty()

    def _paint(limit: int) -> None:
        placeholder.markdown(
            components.stepper_html(
                ran,
                outcome.get("state") or {},
                reveal=limit,
                settled=False,
            ),
            unsafe_allow_html=True,
        )

    _paint(reveal)
    # Removed even when the stream raises. The checkpointer must not
    # keep the pixels, and a failed run must not leave the file behind.
    image_path = None
    try:
        if job.get("mode") == "Link":
            raw, kind = job.get("url") or "", "url"
        elif job.get("mode") == "Image":
            image_path = _stage_image(job.get("image") or b"")
            raw, kind = str(image_path), "image"
        else:
            raw, kind = job.get("text") or "", "text"
        for name, elapsed in stream_pipeline(
            raw,
            input_type=kind,
            caption=job.get("caption") or None,
            outcome=outcome,
        ):
            ran.append((name, elapsed))
            target = components.flow_target(ran, outcome.get("state") or {})
            while reveal < target:
                shown_at = display_hold(cache_only, shown_at)
                reveal += 1
                _paint(reveal)
                shown_at = time.perf_counter()
            _paint(reveal)
        target = components.flow_target(ran, outcome.get("state") or {})
        while reveal < target:
            shown_at = display_hold(cache_only, shown_at)
            reveal += 1
            _paint(reveal)
            shown_at = time.perf_counter()
        if cache_only:
            display_hold(True, shown_at)
        if outcome.get("status") not in {"done", "interrupt"}:
            raise RuntimeError("the checker returned an unexpected result")
        st.session_state.check_view = {
            "status": outcome.get("status"),
            "state": outcome.get("state") or {},
            "result": outcome.get("result") or {},
            "review": outcome.get("review") or {},
            "ran": ran,
            "thread_id": outcome.get("thread_id") or "",
            "mode": outcome.get("mode") or "",
        }
        verdict = (outcome.get("result") or outcome.get("review") or {}).get("verdict")
        print(
            f"APP {outcome.get('status')} thread={outcome.get('thread_id')} verdict={verdict}",
            flush=True,
        )
    finally:
        if image_path is not None:
            image_path.unlink(missing_ok=True)


def _run_replay(job: dict) -> None:
    """Paint the six stages from a stored run, then the card that run wrote.

    The hold is the same one a cache-only check uses, so a stored run
    does not flash through the row. Nothing here calls the graph.
    """
    try:
        loaded = load_pinned_run(job.get("thread_id") or "")
    except ReplayError as exc:
        raise RuntimeError(str(exc)) from exc
    state = loaded["state"]
    ran = list(loaded["ran"])
    reveal = 0
    shown_at = time.perf_counter()
    placeholder = st.empty()

    def _paint(limit: int) -> None:
        placeholder.markdown(
            components.stepper_html(ran, state, reveal=limit, settled=False),
            unsafe_allow_html=True,
        )

    _paint(reveal)
    target = components.flow_target(ran, state)
    while reveal < target:
        shown_at = display_hold(True, shown_at)
        reveal += 1
        _paint(reveal)
        shown_at = time.perf_counter()
    display_hold(True, shown_at)
    st.session_state.check_view = {
        "status": loaded["status"],
        "state": state,
        "result": loaded["result"],
        "review": {},
        "ran": ran,
        "thread_id": loaded["thread_id"],
        "mode": "replay",
    }
    verdict = (loaded["result"] or state).get("verdict")
    print(
        f"APP replay thread={loaded['thread_id']} verdict={verdict}",
        flush=True,
    )


def _run_review(job: dict) -> None:
    with st.status("Saving the review", expanded=False):
        result = _apply_review(job)
    st.session_state.review_toast = job.get("review_action") or "saved"
    st.session_state.review_result = result if isinstance(result, dict) else {}


def _show_error(page: str) -> None:
    message = st.session_state.get("error")
    if message and st.session_state.get("error_page") == page:
        st.error(message)


def _chart_theme(chart: alt.Chart) -> alt.Chart:
    """Light chart chrome. The series colours come from _VERDICT_COLORS."""
    return (
        chart.configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor="#5F6670",
            titleColor="#5F6670",
            gridColor="#E6E3DD",
            domainColor="#E6E3DD",
            labelFont="Inter, sans-serif",
            titleFont="Inter, sans-serif",
            labelLimit=140,
        )
        .configure_legend(labelColor="#1F2328", titleColor="#5F6670")
        .configure_title(color="#1F2328", font="Space Grotesk, sans-serif", fontSize=16)
    )


def _filter_rows(rows, stances, tiers, highlight: str) -> list[dict]:
    allowed_stance = {item.lower() for item in (stances or [])}
    allowed_tier = set()
    for item in tiers or []:
        text = str(item).lower().replace(" ", "")
        if text.startswith("tier") and text[-1:].isdigit():
            allowed_tier.add(int(text[-1]))
    kept = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if highlight and str(row.get("id") or "") == highlight:
            kept.append(row)
            continue
        stance = str(row.get("stance") or "").lower()
        try:
            tier = int(row.get("tier"))
        except (TypeError, ValueError):
            tier = 4
        if stance in allowed_stance and tier in allowed_tier:
            kept.append(row)
    return kept


def _evidence_title(rows: list) -> str:
    """The evidence card heading. Counts what this card is showing.

    Groups, not pages: two rows that share a group id are one group.
    The words stay lower case so the heading is a label, not a chart.
    """
    groups = set()
    for row in rows:
        if isinstance(row, dict):
            groups.add(str(row.get("group_id") or row.get("netloc") or "ungrouped"))
    passages = len(rows)
    group_count = len(groups)
    passage_word = "passage" if passages == 1 else "passages"
    group_word = "independent group" if group_count == 1 else "independent groups"
    return f"Evidence · {passages} {passage_word}, {group_count} {group_word}"


def _render_card(model: dict, *, highlight: str = "", ran=None, flow_state=None) -> None:
    if ran:
        st.markdown(
            components.stepper_html(ran, flow_state or {}, settled=True, strip=True),
            unsafe_allow_html=True,
        )
    ids = [row.get("id") for row in model.get("evidence") or [] if isinstance(row, dict) and row.get("id")]
    # C1 is the reused fact-check. A similar or none hit is not that chip.
    if str(model.get("match_type") or "").lower() == "exact":
        ids.append("C1")

    banner = components.search_banner_html(model)
    if banner:
        st.markdown(banner, unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(components.verdict_html(model), unsafe_allow_html=True)
    image_block = components.image_check_html(model)
    if image_block:
        st.markdown(image_block, unsafe_allow_html=True)
    # From the evidence rows, and only on an Unverifiable card. The
    # model's memory guess stays on the state for evaluation and is
    # not drawn.
    source_lean = components.evidence_lean_html(model)
    if source_lean:
        st.markdown(source_lean, unsafe_allow_html=True)
    if (model.get("report_card") or {}).get("human_edited"):
        st.caption("The explanation is the original automated analysis. The revised correction records the reviewer’s conclusion.")

    true_version = str(model.get("true_version") or "").strip()
    found = str(model.get("what_we_found") or "").strip()
    # Citations in the true-version are the same #ev-E1 chips as the
    # explanation. A query link would open a new session.
    truth = true_version or found
    correction = components.correction_text(model)
    truth_col, correction_col = st.columns(2, gap="medium")
    with truth_col:
        with st.container(border=True, key="truth_card"):
            st.markdown("<p class='card-title'>What's actually true</p>", unsafe_allow_html=True)
            if truth:
                st.markdown(components.explanation_html(truth, ids), unsafe_allow_html=True)
            else:
                st.caption("No correction text was recorded.")
    with correction_col:
        with st.container(border=True, key="correction_card"):
            st.markdown("<p class='card-title'>Correction to forward</p>", unsafe_allow_html=True)
            if model.get("provisional") and correction:
                st.caption("Provisional. A reviewer has not accepted this wording yet.")
            if correction:
                # st.code has a copy button. The text is not interpreted as HTML.
                st.code(correction, language=None)
            else:
                st.caption("No correction text was recorded.")

    rows = model.get("evidence") or []
    with st.container(border=True):
        if rows:
            title_slot = st.empty()
            stance_pick = st.pills(
                "Stance",
                list(_STANCES),
                selection_mode="multi",
                default=list(_STANCES),
                key="stance_filter",
            )
            tier_pick = st.pills(
                "Tier",
                list(_TIERS),
                selection_mode="multi",
                default=list(_TIERS),
                key="tier_filter",
            )
            # None means the widget has not answered yet. An empty list is
            # a reader who turned every pill off, and that should hide rows.
            # Both pills filter this evidence list. They are not a chart control.
            if stance_pick is None:
                stance_pick = list(_STANCES)
            else:
                stance_pick = list(stance_pick)
            if tier_pick is None:
                tier_pick = list(_TIERS)
            else:
                tier_pick = list(tier_pick)
            shown = _filter_rows(rows, stance_pick, tier_pick, highlight)
            title_slot.markdown(
                f"<p class='card-title'>{components.esc(_evidence_title(shown))}</p>",
                unsafe_allow_html=True,
            )
            st.markdown(
                components.evidence_html(
                    shown,
                    highlight=highlight,
                    core_detail_only_ids=model.get("core_detail_only_ids") or [],
                ),
                unsafe_allow_html=True,
            )
        else:
            st.markdown("<p class='card-title'>Evidence · 0 passages, 0 independent groups</p>", unsafe_allow_html=True)
            st.caption("No evidence rows.")
    from app.review_desk import downloads, sufficiency
    report_card = model.get("report_card") or model
    plain = str(model.get("unverifiable_plain") or "").strip()
    sufficiency_report = report_card.get("sufficiency") if isinstance(report_card, dict) else None
    recorded = []
    if isinstance(sufficiency_report, dict):
        recorded = [str(item).strip() for item in (sufficiency_report.get("reasons") or [])]
    with st.expander("Evidence sufficiency & report"):
        # The verdict card does not repeat this sentence. It lives here,
        # once, and only when the sufficiency list does not already have it.
        if plain and plain not in recorded:
            st.text(plain)
        st.caption("Heuristic confidence score; not a calibrated probability of truth.")
        sufficiency(report_card)
        downloads(report_card, key="check_report")
    queries = model.get("queries") or []
    with st.expander("Queries & cost"):
        if queries:
            for query in queries:
                st.write(query)
        else:
            st.write("No queries recorded.")
        st.write(f"Model calls: {_count_text(model.get('llm_calls'))}")
        st.write(f"Searches: {_count_text(model.get('searches'))}")
        st.write(f"Latency: {_latency_text(model.get('latency_s'))}")


def _count_text(value) -> str:
    if value is None or value == "":
        return "—"
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return "—"


def _latency_text(value) -> str:
    if value is None or value == "":
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number != number:
        return "—"
    return f"{number:.1f} s" if number < 10 else f"{round(number)} s"


def _interrupt_model(saved: dict) -> dict:
    """A pause is not a finished card, even when the new flag has not landed yet.

    The engine may already set provisional and alert_pending_approval.
    When those keys are absent, a paused alert is still held: publishing
    the draft word as final is the failure this band exists to prevent.
    An explicit False is kept. That is the engine saying the hold is off.
    """
    state = dict(saved.get("state") or {})
    review = saved.get("review") or {}
    if not isinstance(review, dict):
        review = {}
    for key in (
        "verdict",
        "claim",
        "confidence",
        "priority",
        "correction_message",
        "true_version",
        "explanation",
        "evidence",
    ):
        if key not in state and key in review:
            state[key] = review[key]
    if "provisional" not in state:
        state["provisional"] = True
    if not state.get("review_reason"):
        state["review_reason"] = review.get("review_reason") or review.get("why") or ""
    if "alert_pending_approval" not in state and (state.get("decision") == "alert" or review.get("decision") == "alert"):
        state["alert_pending_approval"] = True
    return components.view_model(state, None)


_LABEL_MODE = {"Text": "Text", "Link": "Link", "Photo + caption": "Image"}


def _check_settings() -> None:
    """The two run switches. Collapsed, so the card stays the page.

    Defaults are set before this widget exists: cache-only on, recording
    off. The keys are the same ones the job reads, so a toggle still
    changes the next check and nothing else.
    """
    with st.expander("Settings"):
        st.toggle(
            "Cache only",
            key="demo_cache_only",
            help=(
                "On by default. A search that is not already cached returns nothing "
                "instead of calling Tavily, and an article is read only from the page cache. "
                "A page that is not cached is skipped."
            ),
        )
        st.toggle(
            "Record submissions",
            key="record_submissions",
            help=(
                "Off unless you turn it on. A check here is not another person "
                "forwarding the message. Priority reads that count as reach."
            ),
        )


def _check_close() -> None:
    _check_settings()


def _page_check(fixture: str) -> None:
    _apply_example()
    _sync_selected_example()
    with st.container(border=True):
        shown = st.segmented_control(
            "Input",
            ["Text", "Link", "Photo + caption"],
            key="input_label",
            label_visibility="collapsed",
        )
        mode = _LABEL_MODE.get(shown, "Text")
        uploaded = None
        if mode == "Image":
            st.markdown(components.image_prompt_html(), unsafe_allow_html=True)
            preview = st.session_state.get("example_image")
            if preview:
                st.image(preview, width=420)
                st.caption("Example photo ready.")
                if st.button("Remove example photo"):
                    st.session_state.example_image = None
                    st.session_state.caption_text = ""
                    st.rerun()
            uploaded = st.file_uploader(
                "Image",
                type=["png", "jpg", "jpeg", "webp"],
                key="image_upload",
            )
            if uploaded is not None and not preview:
                st.image(uploaded.getvalue(), width=420)
        # A form is what makes Enter submit. The text box is multi-line,
        # and Streamlit only submits that on Ctrl or Cmd+Enter. Plain
        # Enter and Shift+Enter stay a new line. The link and the caption
        # are one line, so Enter there submits.
        hint = "Ctrl+Enter to check" if mode == "Text" else "Press Enter to check"
        with st.form("check_form", border=False, enter_to_submit=True):
            field, action = st.columns([5, 1], vertical_alignment="bottom")
            with field:
                if mode == "Text":
                    st.text_area(
                        "Message",
                        key="claim_text",
                        height=68,
                        placeholder="Paste a claim or a WhatsApp forward",
                        label_visibility="collapsed",
                    )
                elif mode == "Link":
                    st.text_input("Link", key="link_url", placeholder="https://", label_visibility="collapsed")
                else:
                    st.text_input(
                        "Caption (optional)",
                        key="caption_text",
                        placeholder="Add a caption if the image needs one",
                    )
            with action:
                submitted = st.form_submit_button("Check claim", type="primary", key="check_this")
            st.caption(hint)
        if submitted:
            if fixture:
                st.session_state.form_error = (
                    "This screen is a recorded fixture. Remove ?fixture= from the address to run a check."
                )
            else:
                _submit_check(mode, uploaded)
        rows = _examples_for(mode)
        picked = st.session_state.get("selected_example")
        if isinstance(picked, dict) and picked.get("mode") == mode:
            try:
                chosen = int(picked.get("index"))
            except (TypeError, ValueError):
                chosen = -1
            if 0 <= chosen < len(rows):
                st.markdown(
                    "<style>" + theme.example_selected_css(f"example_{mode}_{chosen}") + "</style>",
                    unsafe_allow_html=True,
                )
        with st.container(horizontal=True, gap="small", key="examples"):
            for index, example in enumerate(rows):
                if st.button(example["title"], key=f"example_{mode}_{index}"):
                    _queue_example(mode, example, index)
                    st.rerun()
        if st.session_state.get("form_error"):
            st.caption(st.session_state.form_error)
    _show_error("check")
    if fixture == "pipeline":
        _show_replay()
        _check_close()
        return
    if fixture:
        _show_fixture(fixture)
        _check_close()
        return
    saved = st.session_state.get("check_view")
    if not saved:
        _check_close()
        return
    if saved.get("status") == "interrupt":
        model = _interrupt_model(saved)
    else:
        model = components.view_model(saved.get("state") or {}, saved.get("result") or {})
    _render_card(model, ran=saved.get("ran"), flow_state=saved.get("state") or {})
    _check_close()


def _submit_check(mode: str, uploaded) -> None:
    problem = None
    raw_text = st.session_state.get("claim_text") or ""
    raw_url = st.session_state.get("link_url") or ""
    caption = st.session_state.get("caption_text") or ""
    text = ""
    url = ""
    image = None
    if mode == "Text":
        text = raw_text.strip()
        if not text:
            problem = "Paste a message first."
    elif mode == "Link":
        url = _normalize_url(raw_url)
        if url is None:
            problem = "That doesn't look like a link."
    else:
        if st.session_state.get("example_image"):
            image = st.session_state.example_image
        elif uploaded is not None:
            image = uploaded.getvalue()
        if not image:
            problem = "Add an image first."
        elif components.image_too_large(len(image)):
            problem = "That image is over the 10 MB limit."
    if problem:
        st.session_state.form_error = problem
        return
    st.session_state.form_error = None
    # The pinned run is the same example. Extra spaces and line breaks
    # still count as that example. A changed word runs the pipeline.
    # The replay itself is unchanged.
    pinned = _pinned_example(mode, text=raw_text, url=raw_url, image=image, caption=caption)
    if pinned is not None:
        _start_job({
            "page": "check",
            "action": "replay",
            "thread_id": pinned["thread_id"],
            "mode": mode,
        })
        return
    _start_job({
        "page": "check",
        "action": "check",
        "mode": mode,
        "text": text,
        "url": url or "",
        "caption": caption,
        "image": image,
    })


def _show_replay() -> None:
    try:
        payload = components.load_fixture("pipeline")
    except (OSError, ValueError) as exc:
        st.error(friendly(exc))
        return
    ran = []
    for item in payload.get("nodes") or []:
        if isinstance(item, dict) and item.get("node"):
            ran.append((item.get("node"), item.get("elapsed_s")))
    st.markdown(components.eyebrow("The 16 steps"), unsafe_allow_html=True)
    st.markdown(
        components.stepper_html(ran, payload, settled=True, replay=True),
        unsafe_allow_html=True,
    )


def _show_fixture(name: str) -> None:
    try:
        payload = components.load_fixture(name)
    except (OSError, ValueError):
        st.error("That fixture is not on this page.")
        return
    if payload.get("kind") == "replay":
        _show_replay()
        return
    st.markdown(
        f"<p class='fl-replay'>fixture · {components.esc(name)} · pipeline not run</p>",
        unsafe_allow_html=True,
    )
    model = components.view_model(payload)
    _render_card(model)


def _evidence_count(row: dict) -> int | None:
    """Prefer a count the queue row already has. Open the card only if it does not.

    list_pending today stores the claim and the reason, not the rows.
    get_card is the read that has them. A failure leaves the count blank
    so a locked checkpoint does not hide the rest of the queue.
    """
    if not isinstance(row, dict):
        return None
    if row.get("evidence_count") is not None:
        try:
            return int(row.get("evidence_count"))
        except (TypeError, ValueError):
            return None
    evidence = row.get("evidence")
    if isinstance(evidence, list):
        return len(evidence)
    ids = row.get("evidence_ids")
    if isinstance(ids, list):
        return len(ids)
    thread_id = str(row.get("thread_id") or "")
    if not thread_id:
        return None
    card = _get_card(thread_id)
    if not isinstance(card, dict):
        return None
    for key in ("evidence",):
        if isinstance(card.get(key), list):
            return len(card.get(key))
    result = card.get("result") if isinstance(card.get("result"), dict) else {}
    if isinstance(result.get("evidence"), list):
        return len(result.get("evidence"))
    return None


def _age_label(created_at) -> str:
    """A short age for the queue card. The stored timestamp is not rewritten."""
    from datetime import datetime, timezone

    text = str(created_at or "").strip()
    if not text:
        return ""
    try:
        then = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text[:16].replace("T", " ")
    if then.tzinfo is None:
        then = then.replace(tzinfo=timezone.utc)
    seconds = (datetime.now(timezone.utc) - then).total_seconds()
    if seconds < 0:
        seconds = 0
    if seconds < 3600:
        return f"{max(1, int(seconds // 60))}m"
    if seconds < 86400:
        return f"{int(seconds // 3600)}h"
    return f"{int(seconds // 86400)}d"


def _page_review() -> None:
    from app.review_desk import case_workspace
    st.markdown("<p class='card-title'>Review desk</p>", unsafe_allow_html=True)
    st.caption("Inspect the claim, resolve the gaps, and leave a decision others can trace.")
    actor = _require_reviewer()
    if not actor:
        return
    _show_error("review")
    outcome = st.session_state.get("review_result")
    if isinstance(outcome, dict) and outcome:
        st.success("Review recorded.")
        if outcome.get("persistence_warning"):
            st.warning(outcome["persistence_warning"])
        if st.button("Close recorded review"):
            st.session_state.review_result = None
            st.rerun()
        case_workspace(outcome, str(outcome.get("run_id") or "saved"), reviewer_id=actor, submit=_start_job)
        return
    try:
        rows = _call_list_pending()
    except Exception:
        log.exception("review queue failed")
        st.error("The queue could not be loaded. Please try again.")
        return
    if not rows:
        st.info("All caught up. No cases are waiting for review.")
        return
    by_id = {str(row["thread_id"]): row for row in rows if row.get("thread_id")}
    order = list(by_id)
    picked = st.session_state.get("review_pick")
    if picked not in by_id:
        picked = order[0]
    queue, case = st.columns([1, 1.7], gap="medium")
    with queue:
        st.markdown("<p class='fl-tile-k'>Queue</p>", unsafe_allow_html=True)
        with st.container(key="review_queue"):
            for ident in order:
                row = by_id[ident]
                st.markdown(
                    components.queue_card_html(row, age=_age_label(row.get("created_at"))),
                    unsafe_allow_html=True,
                )
                if st.button(
                    "Open",
                    key=f"open_{ident}",
                    type="primary" if ident == picked else "secondary",
                    width="stretch",
                ):
                    st.session_state.review_pick = ident
                    st.rerun()
    thread_id = picked
    card = _get_card(thread_id)
    with case:
        if not card or not card.get("review_revision"):
            st.error("This case could not be loaded safely. Reload before reviewing.")
            return
        case_workspace(card, thread_id, reviewer_id=actor, submit=_start_job)


def _history_rows() -> list[dict]:
    from misinfo_agent.audit import list_runs

    rows = list_runs(config.DATA_DIR / "audit.db")
    extra = _priority_by_run()
    found = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        item = dict(row)
        if not item.get("priority") and item.get("run_id") in extra:
            item["priority"] = extra[item["run_id"]]
        found.append(item)
    return found


def _priority_by_run() -> dict:
    """priority if the audit table has grown that column. Read-only, one second.

    list_runs does not return priority today. A later engine may add the
    column without this page knowing the name in advance. A missing
    column is an empty map, and the mix chart says so.
    """
    path = config.DATA_DIR / "audit.db"
    if not path.exists():
        return {}
    try:
        uri = f"file:{path}?mode=ro"
        with sqlite3.connect(uri, uri=True, timeout=1) as conn:
            columns = [info[1] for info in conn.execute("PRAGMA table_info(runs)")]
            if "priority" not in columns:
                return {}
            queried = conn.execute("SELECT run_id, priority FROM runs")
            return {row[0]: row[1] for row in queried if row[0]}
    except Exception:
        log.exception("priority column unreadable")
        return {}


def _page_history() -> None:
    if not _require_reviewer():
        return
    st.markdown("<p class='card-title'>History</p>", unsafe_allow_html=True)
    st.caption("Finished runs, newest first.")
    _show_error("history")
    try:
        rows = _history_rows()
    except Exception as exc:
        log.exception("history failed")
        print(f"APP_ERROR {type(exc).__name__}: {exc}", flush=True)
        st.error(friendly(exc))
        return
    if not rows:
        st.write("No checks have been recorded yet.")
        return
    frame = pd.DataFrame([
        {
            "Time": row.get("created_at") or "",
            "Claim": row.get("claim") or "",
            "Verdict": row.get("verdict") or "",
            "Confidence": _confidence_text(row.get("confidence")),
            "Priority": row.get("priority") or "",
            "Decision": row.get("decision") or "",
            "Human action": row.get("human_action") or "",
            "Calls": "" if row.get("llm_calls") is None else row.get("llm_calls"),
            "Latency": _latency_text(row.get("latency_s")),
            "run_id": row.get("run_id") or "",
        }
        for row in rows
    ])
    event = st.dataframe(
        frame.drop(columns=["run_id"]),
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key="history_table",
    )
    _history_charts(frame)
    selected = []
    if event is not None and getattr(event, "selection", None) is not None:
        selected = list(getattr(event.selection, "rows", []) or [])
    if not selected:
        st.caption("Select a row to open its card.")
        return
    index = selected[0]
    if index < 0 or index >= len(frame):
        return
    thread_id = str(frame.iloc[index]["run_id"] or "")
    card = _get_card(thread_id)
    if not card:
        st.caption("That run has no card to open.")
        return
    st.markdown(components.eyebrow("Card"), unsafe_allow_html=True)
    model = components.view_model(card, card.get("result") if isinstance(card.get("result"), dict) else card)
    _render_card(model)
    if card.get("review_history"):
        from app.review_desk import review_history

        review_history(card)


def _confidence_text(value) -> str:
    number = components._confidence_float(value)
    if number is None:
        return "—"
    return f"{number:.0%}"


def _is_assess_withheld(reasons) -> bool:
    """True only for the fixed assess-failure sentence, not a thin table.

    The card says Unverifiable either way. A substring would also match
    a source that quoted the sentence, so the list has to contain it whole.
    """
    from misinfo_agent.assess import ASSESS_API_FAILURE

    for item in reasons or []:
        if str(item).strip() == ASSESS_API_FAILURE:
            return True
    return False


def _chart_bucket(verdict, reasons) -> str:
    """The chart label. The stored verdict stays on the history row.

    Counting the failure as Unverifiable would treat an API outage as
    "we read the sources and could not tell". The grey bucket is that
    one stored sentence, and nothing else moves.
    """
    if _is_assess_withheld(reasons):
        return _WITHHELD_ERROR
    return "" if verdict is None else str(verdict).strip()


def _stored_gate_reasons(run_ids, checkpoint_path=None) -> dict[str, list[str]]:
    """gate_reasons from the latest checkpoint of each run. No pipeline.

    get_state would compile the graph and open the checkpoint writable.
    History can run while a check is still writing that file, so this
    read is a read-only snapshot of the sentence already stored.
    A lock or a bad blob leaves that run on its stored verdict.
    """
    ids = []
    seen = set()
    for item in run_ids or []:
        ident = str(item or "").strip()
        if ident and ident not in seen:
            seen.add(ident)
            ids.append(ident)
    if not ids:
        return {}
    path = Path(checkpoint_path) if checkpoint_path else config.DATA_DIR / "checkpoints.db"
    if not path.exists():
        return {}
    try:
        uri = f"file:{path}?mode=ro"
        with sqlite3.connect(uri, uri=True, timeout=1) as conn:
            found = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='checkpoints'"
            ).fetchone()
            if not found:
                return {}
            marks = ",".join("?" for _ in ids)
            # checkpoint_id is time-ordered. MAX is the state the run
            # finished on, not an earlier gate that had not failed yet.
            rows = conn.execute(
                f"""
                SELECT c.thread_id, c.type, c.checkpoint
                FROM checkpoints AS c
                JOIN (
                    SELECT thread_id, MAX(checkpoint_id) AS checkpoint_id
                    FROM checkpoints
                    WHERE thread_id IN ({marks}) AND checkpoint_ns = ''
                    GROUP BY thread_id
                ) AS latest
                  ON c.thread_id = latest.thread_id
                 AND c.checkpoint_id = latest.checkpoint_id
                 AND c.checkpoint_ns = ''
                """,
                ids,
            ).fetchall()
    except Exception:
        log.exception("gate reasons unreadable")
        return {}
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    serde = JsonPlusSerializer()
    found_reasons: dict[str, list[str]] = {}
    for thread_id, stored_type, blob in rows:
        if not thread_id or blob is None:
            continue
        try:
            payload = serde.loads_typed((stored_type or "msgpack", bytes(blob)))
        except Exception:
            log.exception("checkpoint unreadable for %s", thread_id)
            continue
        reasons = _gate_reasons_in(payload)
        if reasons:
            found_reasons[str(thread_id)] = reasons
    return found_reasons


def _gate_reasons_in(payload) -> list[str]:
    """The gate list on the stored state. The card's copy is the fallback.

    Output copies gate_reasons onto the result when it renders. A checkpoint
    written after that still has the state list. An older blob that only
    kept the rendered card still has the same sentences under sufficiency.
    """
    if not isinstance(payload, dict):
        return []
    values = payload.get("channel_values")
    if not isinstance(values, dict):
        values = payload
    reasons = values.get("gate_reasons") if isinstance(values, dict) else None
    if not isinstance(reasons, (list, tuple)):
        result = values.get("result") if isinstance(values, dict) else None
        sufficiency = result.get("sufficiency") if isinstance(result, dict) else None
        reasons = sufficiency.get("reasons") if isinstance(sufficiency, dict) else None
    if not isinstance(reasons, (list, tuple)):
        return []
    return [str(item).strip() for item in reasons if str(item or "").strip()]


def _history_chart_frame(frame: pd.DataFrame, checkpoint_path=None) -> pd.DataFrame:
    """Chart rows. The table's frame is not changed.

    Both verdict charts read this copy, so a withheld run cannot sit in
    Unverifiable on one and in the grey bucket on the other.
    """
    plotted = frame.copy()
    if plotted.empty or "Verdict" not in plotted.columns or "run_id" not in plotted.columns:
        return plotted
    reasons = _stored_gate_reasons(plotted["run_id"].tolist(), checkpoint_path)
    plotted["Verdict"] = [
        _chart_bucket(verdict, reasons.get(str(run_id or "").strip(), []))
        for verdict, run_id in zip(plotted["Verdict"], plotted["run_id"])
    ]
    return plotted


def _history_charts(frame: pd.DataFrame, *, checkpoint_path=None) -> None:
    plotted = _history_chart_frame(frame, checkpoint_path)
    plotted["when"] = pd.to_datetime(plotted["Time"], utc=True, errors="coerce")
    known = plotted.dropna(subset=["when"])
    if not known.empty:
        over_time = (
            alt.Chart(known)
            .mark_circle(size=90)
            .encode(
                x=alt.X("when:T", title="When"),
                y=alt.Y("Verdict:N", title=None),
                color=alt.Color(
                    "Verdict:N",
                    scale=alt.Scale(domain=_VERDICT_RANGE, range=_VERDICT_COLORS),
                    legend=None,
                ),
                tooltip=["Time", "Verdict", "Claim"],
            )
            .properties(height=220, title="Verdicts over time")
        )
        st.altair_chart(_chart_theme(over_time), width="stretch", theme=None)
    mix = (
        alt.Chart(plotted)
        .mark_bar()
        .encode(
            x=alt.X("count():Q", title="Runs"),
            y=alt.Y("Verdict:N", title=""),
            color=alt.Color(
                "Verdict:N",
                scale=alt.Scale(domain=_VERDICT_RANGE, range=_VERDICT_COLORS),
                legend=None,
            ),
        )
        .properties(height=220, title="Verdict mix")
    )
    st.altair_chart(_chart_theme(mix), width="stretch", theme=None)
    priority = plotted[plotted["Priority"].astype(str).str.strip() != ""]
    if priority.empty:
        st.caption("Priority is not on the history row yet, so the priority mix stays empty until the audit list includes it.")
        return
    bars = (
        alt.Chart(priority)
        .mark_bar(color="#0F766E")
        .encode(
            x=alt.X("count():Q", title="Runs"),
            y=alt.Y("Priority:N", title="", sort=["High", "Medium", "Low"]),
        )
        .properties(height=180, title="Priority mix")
    )
    st.altair_chart(_chart_theme(bars), width="stretch", theme=None)


def _page_how() -> None:
    st.markdown(components.how_it_works_html(), unsafe_allow_html=True)


# Keys become the st-key-nav_* classes. Buttons, not <a href="?page=">:
# Streamlit opens a markdown link in a new tab, and that tab is a new
# session, so the result card disappears.
_NAV = (
    ("check", "Check", "nav_check"),
    ("history", "History", "nav_history"),
    ("review", "Review desk", "nav_review"),
    ("how", "How it works", "nav_how"),
)


def _brand_html() -> str:
    """Logos and the title. A missing file is skipped, not an error.

    The bytes are inlined. Streamlit's static folder is not where these
    files live, and a missing asset must not stop the page from painting.
    """
    assets = Path(__file__).resolve().parent / "assets"
    logos = []
    for name in ("iimb_logo.png", "csitm_logo.png"):
        path = assets / name
        if not path.is_file():
            continue
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        logos.append(f"<img class='hd-logo' alt='' src='data:image/png;base64,{encoded}'>")
    if len(logos) == 2:
        logos.insert(1, "<span class='hd-divider' aria-hidden='true'></span>")
    return (
        "<div class='hd-brand'>"
        + "".join(logos)
        + "<span class='hd-title'>Agentic AI System for Misinformation Detection</span>"
        + "</div>"
    )


def _chrome(fixture: str) -> None:
    """White bar: logos and title on the left, page links on the right.

    A button writes ?page= on this session and reruns. Setting only
    "page" leaves "fixture" in place when a recorded card put it there.
    The first paint still reads ?page= from the address, so a deep link
    such as ?page=history works before any click. A fixture URL does not
    ask the queue for a badge count.
    """
    pending = 0 if fixture else _pending_count()
    current = _page()
    with st.container(key="app_header"):
        brand, nav = st.columns([1.15, 1.45], vertical_alignment="center", gap="small")
        with brand:
            st.markdown(_brand_html(), unsafe_allow_html=True)
        with nav:
            # One wrapping row. Equal columns squeezed the review badge
            # onto the next tab. Each button is only as wide as its label.
            with st.container(horizontal=True, gap="small", key="nav_row"):
                for page, label, key in _NAV:
                    shown = components.review_nav_label(pending) if page == "review" else label
                    kind = "primary" if page == current else "secondary"
                    if st.button(shown, key=key, type=kind, width="content"):
                        st.query_params["page"] = page
                        st.rerun()


def main() -> None:
    icon = Path(__file__).resolve().parent / "assets" / "iimb_logo.png"
    st.set_page_config(
        page_title="Agentic AI System for Misinformation Detection",
        page_icon=str(icon) if icon.is_file() else None,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    theme.inject()
    _init_state()
    _apply_cache_only()
    fixture = _fixture()
    _chrome(fixture)
    if st.session_state.get("busy") and st.session_state.get("job"):
        _run_job()
        return
    page = _page()
    if page == "review":
        _page_review()
    elif page == "history":
        _page_history()
    elif page == "how":
        _page_how()
    else:
        _page_check(fixture)


if __name__ == "__main__":
    main()
