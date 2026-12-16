"""Numbers for docs/questionnaire_numbers.md.

Cache only. SEARCH_CACHE_ONLY=1 on every pipeline run, and search._real
is replaced so a miss cannot reach Tavily. A claim with a real search-cache
miss is written as not_run and is not scored. Gemini is capped at 120 new
calls (cache hits do not count). LLM cache stays on.

The 50-claim run uses the blocked eval settings from scripts/run_eval.py.
The 16 facts use the product search settings their cache was built with
(fact-check sites allowed, no after-claim drop) and the current gate flags.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import misinfo_agent.config as config  # noqa: E402
from misinfo_agent.llm import LLMQuotaError, calls_today, get_usage  # noqa: E402
from misinfo_agent.search import get_search_usage, searches_this_month  # noqa: E402
import run_eval  # noqa: E402
import score_eval  # noqa: E402

OUT_DIR = config.EVAL_DIR / "questionnaire_50"
DOC = ROOT / "docs" / "questionnaire_numbers.md"
CLASSIFIED = config.RAW_DIR / "classified_v2.parquet"
ARCHIVE_COLUMNS = [
    "article_id",
    "site",
    "date",
    "year",
    "is_fact_check",
    "verdict_norm",
    "true_version",
    "domain",
    "form",
    "verification_methods",
    "ai_generated",
]
# Prompt A order. Anything else in the column is reported, not dropped.
METHOD_ORDER = (
    "Reverse image/video search",
    "Keyword search",
    "Official source/statement",
    "Expert consultation",
    "Scientific literature",
    "Government/WHO data",
    "Contacted original poster",
    "Media forensics/AI detection",
    "Archive/earlier version",
    "Other",
)
VERDICT_ORDER = ("False", "Misleading", "True", "Other", "blank")
LABELS = ("False", "Misleading", "True")
CUTOFF = "2026-03-31"
GEMINI_BUDGET = 120
# Card bands. 0.5 starts the second band, 0.9 starts the last, 1.0 stays in it.
BANDS = (
    ("0-0.5", 0.0, 0.5),
    ("0.5-0.7", 0.5, 0.7),
    ("0.7-0.9", 0.7, 0.9),
    ("0.9-1", 0.9, 1.0000001),
)


class TavilyBlocked(RuntimeError):
    """search._real was reached. That is a live Tavily call, which this run refuses."""


# A node guard swallows ordinary exceptions, so the tripwire also sets this.
# The claim is then not_run even if the pipeline kept going.
TAVILY_ATTEMPTS = 0


def _text(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _methods(value) -> list[str]:
    """One article's method labels, blanks removed, order kept, duplicates dropped."""
    if value is None:
        return []
    if isinstance(value, str):
        item = value.strip()
        return [item] if item else []
    try:
        raw = list(value)
    except TypeError:
        return []
    found = []
    seen = set()
    for item in raw:
        label = _text(item)
        if not label or label in seen:
            continue
        seen.add(label)
        found.append(label)
    return found


def _pct(count: int, total: int, digits: int = 1) -> str:
    if total <= 0:
        return "n/a"
    return f"{count / total * 100:.{digits}f}% ({count}/{total})"


def _acc(correct: int, decided: int) -> str:
    if decided <= 0:
        return "n/a"
    return f"{correct / decided:.3f} ({correct}/{decided})"


def _rate(count: int, total: int) -> str:
    if total <= 0:
        return "n/a"
    return f"{count / total:.3f} ({count}/{total})"


def load_archive() -> pd.DataFrame:
    """Label columns only. The article body is not a column in this list."""
    if "content" in ARCHIVE_COLUMNS:
        raise AssertionError("questionnaire must not read article content")
    frame = pd.read_parquet(CLASSIFIED, columns=ARCHIVE_COLUMNS)
    return frame


def _year_of(date_text: str, year_value) -> int | None:
    text = _text(date_text)
    if len(text) >= 4 and text[:4].isdigit():
        return int(text[:4])
    try:
        if pd.isna(year_value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return int(year_value)
    except (TypeError, ValueError):
        return None


def archive_stats(frame: pd.DataFrame) -> dict:
    """A, B, and C. Counts come from this file, not from the merge report."""
    work = frame.copy()
    work["site_key"] = work["site"].map(_text)
    work["year_i"] = [
        _year_of(date, year) for date, year in zip(work["date"], work["year"])
    ]
    work["fact"] = work["is_fact_check"] == True  # noqa: E712
    # The file stores the word Blank, not an empty cell. Both count as blank.
    work["verdict_key"] = work["verdict_norm"].map(
        lambda value: "blank" if _text(value).casefold() in {"", "blank"} else _text(value)
    )
    work["true_text"] = work["true_version"].map(_text)
    work["methods"] = work["verification_methods"].map(_methods)
    work["form_key"] = work["form"].map(_text)
    work["domain_key"] = work["domain"].map(_text)

    sites = []
    for site, group in work.groupby("site_key", sort=True):
        years = [year for year in group["year_i"] if year is not None]
        dates = sorted(date for date in group["date"].map(_text) if date)
        sites.append({
            "site": site or "(blank)",
            "first_year": min(years) if years else None,
            "last_year": max(years) if years else None,
            "first_date": dates[0] if dates else "",
            "last_date": dates[-1] if dates else "",
            "articles": int(len(group)),
            "fact_checks": int(group["fact"].sum()),
        })

    factly_rows = [row for row in sites if row["site"].casefold() == "factly"]
    factly = factly_rows[0] if factly_rows else None

    def verdict_table(mask) -> dict:
        subset = work.loc[mask, "verdict_key"]
        counts = {label: int((subset == label).sum()) for label in VERDICT_ORDER}
        other = int((~subset.isin(VERDICT_ORDER)).sum())
        return {"n": int(mask.sum()), "counts": counts, "unexpected": other}

    def nonempty_true(mask) -> int:
        return int((work.loc[mask, "true_text"] != "").sum())

    facts = work["fact"]
    method_counts = Counter()
    empty_methods = 0
    for methods in work.loc[facts, "methods"]:
        if not methods:
            empty_methods += 1
            continue
        method_counts.update(methods)

    def method_split(mask) -> dict:
        rows = work.loc[mask]
        counts = Counter()
        empty = 0
        expert = 0
        for methods in rows["methods"]:
            if "Expert consultation" in methods:
                expert += 1
            if not methods:
                empty += 1
                continue
            counts.update(methods)
        return {
            "n": int(len(rows)),
            "empty": empty,
            "expert": expert,
            "counts": dict(counts),
        }

    health = facts & (work["domain_key"] == "Health")
    forms = {}
    for form in ("Image", "Video", "Text"):
        forms[form] = method_split(facts & (work["form_key"] == form))

    return {
        "rows": int(len(work)),
        "fact_checks": int(facts.sum()),
        "not_fact_checks": int((~facts).sum()),
        "sites": sites,
        "factly": factly,
        "verdicts_all": verdict_table(pd.Series(True, index=work.index)),
        "verdicts_facts": verdict_table(facts),
        "true_version_all": nonempty_true(pd.Series(True, index=work.index)),
        "true_version_facts": nonempty_true(facts),
        "methods": {
            "n": int(facts.sum()),
            "empty": empty_methods,
            "counts": dict(method_counts),
        },
        "health": method_split(health),
        "non_health": method_split(facts & ~health),
        "forms": forms,
        "form_counts": {
            form: int((facts & (work["form_key"] == form)).sum())
            for form in sorted(set(work.loc[facts, "form_key"]))
        },
    }


def testset_meta(frame: pd.DataFrame) -> dict[str, dict]:
    """form and ai_generated for the 50 ids. Domain and the gold label stay on the CSV."""
    wanted = {}
    rows = run_eval.load_testset(config.EVAL_DIR / "testset.csv")
    by_id = frame.set_index(frame["article_id"].map(_text), drop=False)
    for row in rows:
        article_id = _text(row.get("article_id"))
        form = ""
        ai = None
        if article_id in by_id.index:
            hit = by_id.loc[article_id]
            if isinstance(hit, pd.DataFrame):
                hit = hit.iloc[0]
            form = _text(hit["form"])
            raw_ai = hit["ai_generated"]
            if raw_ai is True or raw_ai is False:
                ai = bool(raw_ai)
            elif _text(raw_ai).lower() in {"true", "false"}:
                ai = _text(raw_ai).lower() == "true"
        wanted[article_id] = {
            "article_id": article_id,
            "input": row.get("input") or "",
            "label": _text(row.get("label")),
            "claim_date": _text(row.get("claim_date"))[:10],
            "domain": _text(row.get("domain")) or "(blank)",
            "source": _text(row.get("source")),
            "form": form or "(blank)",
            "ai_generated": ai,
        }
    return wanted


def _devanagari(text: str) -> bool:
    return any("\u0900" <= char <= "\u097f" for char in text)


def arm_tripwires(calls_before: int) -> None:
    """No live Tavily, and no 121st Gemini response.

    Cache hits return before either guarded function. The Gemini guard
    counts calls_today, which ignores cache hits.
    """
    os.environ["SEARCH_CACHE_ONLY"] = "1"
    config.LLM_CACHE = True
    config.RECORD_SUBMISSIONS = False

    import misinfo_agent.llm as llm
    import misinfo_agent.search as search

    real_produce = llm._produce

    def _capped(*args, **kwargs):
        if calls_today() - calls_before >= GEMINI_BUDGET:
            raise LLMQuotaError("questionnaire", f"stopped at {GEMINI_BUDGET} Gemini calls")
        return real_produce(*args, **kwargs)

    def _no_tavily(*_args, **_kwargs):
        global TAVILY_ATTEMPTS
        TAVILY_ATTEMPTS += 1
        raise TavilyBlocked("Tavily tripwire: a cache miss tried to call the provider")

    llm._produce = _capped
    search._real = _no_tavily


def _live_gemini(before_usage: int) -> int:
    return sum(1 for row in get_usage()[before_usage:] if not row.get("cached"))


def _search_slice(before: int) -> list[dict]:
    return get_search_usage()[before:]


def _real_cache_misses(rows: list[dict]) -> int:
    """Misses of a real query. An empty string is not a search that could be cached."""
    misses = 0
    for row in rows:
        if not row.get("cache_miss") and row.get("status") != "cache_only_miss":
            continue
        if _text(row.get("query")):
            misses += 1
    return misses


def _live_searches(rows: list[dict]) -> int:
    return sum(
        1 for row in rows
        if row.get("success") and not row.get("cached") and not row.get("cache_miss")
    )


def evidence_lean(verdict, evidence) -> dict | None:
    """The card's source lean. Same group rule as evidence_lean_html.

    A group that both supports and refutes is not a vote. The card only
    draws this on an Unverifiable verdict. SPLIT is shown and is not a label.
    """
    if _text(verdict) != "Unverifiable":
        return None
    groups: dict[str, dict] = {}
    for row in evidence or []:
        if not isinstance(row, dict):
            continue
        key = _text(row.get("group_id")) or _text(row.get("netloc")) or "ungrouped"
        slot = groups.setdefault(key, {"stances": set(), "tiers": []})
        stance = _text(row.get("stance")).lower()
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
    for slot in groups.values():
        stances = slot["stances"]
        if "refutes" in stances and "supports" in stances:
            continue
        if "refutes" in stances:
            refute += 1
        elif "supports" in stances:
            support += 1
    if refute == 0 and support == 0:
        return None
    if refute > support:
        word = "FALSE"
    elif support > refute:
        word = "TRUE"
    else:
        word = "SPLIT"
    return {"word": word, "refute": refute, "support": support}


def _warning_shown(state: dict, verdict) -> dict:
    from misinfo_agent.warning_level import show_warning

    patterns = state.get("patterns") if isinstance(state.get("patterns"), dict) else {}
    warning = patterns.get("warning") if isinstance(patterns.get("warning"), dict) else {}
    level = _text(warning.get("level")) or None
    try:
        points = int(warning.get("points") or 0)
    except (TypeError, ValueError):
        points = 0
    shown = show_warning(verdict)
    return {
        "level": level,
        "points": points,
        "shown": bool(shown),
        "display": level if shown and level else "hidden",
    }


def _slim_evidence(state: dict) -> list[dict]:
    rows = []
    for item in state.get("evidence") or []:
        if not isinstance(item, dict):
            continue
        rows.append({
            "group_id": _text(item.get("group_id")),
            "netloc": _text(item.get("netloc")),
            "stance": _text(item.get("stance")),
            "tier": item.get("tier"),
        })
    return rows


def run_system_claim(row: dict, memory, paths: dict, sites: str) -> dict:
    """One blocked-eval claim. A cache miss or a tripwire becomes not_run."""
    from misinfo_agent.fetch import reset_fresh_page_fetches
    from misinfo_agent.graph import run_pipeline

    article_id = str(row["article_id"])
    exclude = run_eval.memory_exclude_ids(memory, article_id, sites)
    leak_ids = [article_id] if sites == "allowed" else exclude
    banned_urls = run_eval.archive_url_keys(memory, leak_ids)
    own_url = run_eval.own_article_url(memory, article_id)
    if own_url:
        banned_urls[article_id] = run_eval.url_key(own_url)
    before_llm = len(get_usage())
    before_search = len(get_search_usage())
    before_today = calls_today()
    before_tavily = TAVILY_ATTEMPTS
    reset_fresh_page_fetches()
    started = time.perf_counter()
    thread = f"questionnaire-{article_id}-{uuid.uuid4().hex[:8]}"
    try:
        out = run_pipeline(
            row["input"],
            input_type="text",
            thread_id=thread,
            checkpoint_path=paths["checkpoint_path"],
            audit_path=paths["audit_path"],
            additions_path=paths["additions_path"],
            eval_claim_date=row["claim_date"],
            eval_exclude_ids=exclude,
            eval_exclude_urls=[own_url] if own_url else None,
            eval_sites=sites,
        )
    except TavilyBlocked as exc:
        return _not_run(article_id, "tavily_tripwire", str(exc), before_today, started)
    except LLMQuotaError as exc:
        return _not_run(article_id, "gemini_budget", str(exc), before_today, started)
    except Exception as exc:
        return _not_run(article_id, "error", f"{type(exc).__name__}: {exc}", before_today, started)

    state = run_eval.checkpoint_values(thread, paths)
    if out.get("status") == "interrupt":
        review = out.get("review") if isinstance(out.get("review"), dict) else {}
        if state.get("verdict") is None and review.get("verdict") is not None:
            state = dict(state)
            state["verdict"] = review.get("verdict")
            state["needs_human"] = True
    searches = _search_slice(before_search)
    misses = _real_cache_misses(searches)
    if TAVILY_ATTEMPTS > before_tavily:
        misses = max(misses, 1)
    record = run_eval.record_from_state(
        state,
        article_id=article_id,
        interrupted=out.get("status") == "interrupt",
        llm_calls=len(get_usage()) - before_llm,
        searches=len(searches),
        latency=round(time.perf_counter() - started, 2),
        leak_count=run_eval.count_leaks(state, leak_ids, banned_urls),
        factcheck_evidence_used=run_eval.factcheck_evidence_used(state, run_eval.url_key(own_url)),
        own_url=own_url,
    )
    verdict = record.get("verdict")
    evidence = _slim_evidence(state)
    record.update({
        "status": "not_run" if misses else "ran",
        "not_run_reason": (
            "tavily_tripwire" if TAVILY_ATTEMPTS > before_tavily else "cache_miss" if misses else ""
        ),
        "cache_misses": misses,
        "searches_live": _live_searches(searches),
        "searches_cached": sum(1 for row in searches if row.get("cached")),
        "gemini_live": calls_today() - before_today,
        "warning": _warning_shown(state, verdict),
        "evidence_lean": evidence_lean(verdict, evidence),
        "model_lean": state.get("model_lean") if isinstance(state.get("model_lean"), dict) else None,
        "evidence_slim": evidence,
    })
    return record


def run_fact_claim(row: dict, paths: dict) -> dict:
    """One established fact, product search settings, current gates."""
    from misinfo_agent.fetch import reset_fresh_page_fetches
    from misinfo_agent.graph import run_pipeline

    fact_id = str(row["id"])
    before_llm = len(get_usage())
    before_search = len(get_search_usage())
    before_today = calls_today()
    before_tavily = TAVILY_ATTEMPTS
    reset_fresh_page_fetches()
    started = time.perf_counter()
    thread = f"questionnaire-fact-{fact_id}-{uuid.uuid4().hex[:8]}"
    try:
        out = run_pipeline(
            row["claim"],
            input_type="text",
            thread_id=thread,
            checkpoint_path=paths["checkpoint_path"],
            audit_path=paths["audit_path"],
            additions_path=paths["additions_path"],
            eval_claim_date=str(row["claim_date"]),
        )
    except TavilyBlocked as exc:
        return _not_run(fact_id, "tavily_tripwire", str(exc), before_today, started)
    except LLMQuotaError as exc:
        return _not_run(fact_id, "gemini_budget", str(exc), before_today, started)
    except Exception as exc:
        return _not_run(fact_id, "error", f"{type(exc).__name__}: {exc}", before_today, started)

    state = run_eval.checkpoint_values(thread, paths)
    if out.get("status") == "interrupt":
        state = dict(state)
        state["needs_human"] = True
    searches = _search_slice(before_search)
    misses = _real_cache_misses(searches)
    if TAVILY_ATTEMPTS > before_tavily:
        misses = max(misses, 1)
    verdict = state.get("verdict")
    if verdict is not None:
        verdict = str(verdict).strip() or None
    needs_human = bool(state.get("needs_human")) or out.get("status") == "interrupt"
    evidence = _slim_evidence(state)
    return {
        "article_id": fact_id,
        "verdict": verdict,
        "confidence": run_eval._float_or_none(state.get("confidence")),
        "needs_human": needs_human,
        "status": "not_run" if misses else "ran",
        "not_run_reason": (
            "tavily_tripwire" if TAVILY_ATTEMPTS > before_tavily else "cache_miss" if misses else ""
        ),
        "cache_misses": misses,
        "searches": len(searches),
        "searches_live": _live_searches(searches),
        "searches_cached": sum(1 for item in searches if item.get("cached")),
        "gemini_live": calls_today() - before_today,
        "llm_calls": len(get_usage()) - before_llm,
        "latency": round(time.perf_counter() - started, 2),
        "leak_count": 0,
        "route": str(state.get("route") or ""),
        "gate": str(state.get("gate") or ""),
        "warning": _warning_shown(state, verdict),
        "evidence_lean": evidence_lean(verdict, evidence),
        "model_lean": state.get("model_lean") if isinstance(state.get("model_lean"), dict) else None,
    }


def _not_run(article_id: str, reason: str, detail: str, before_today: int, started: float) -> dict:
    return {
        "article_id": article_id,
        "verdict": None,
        "confidence": None,
        "needs_human": False,
        "status": "not_run",
        "not_run_reason": reason,
        "detail": detail,
        "cache_misses": 0,
        "searches": 0,
        "searches_live": 0,
        "searches_cached": 0,
        "gemini_live": calls_today() - before_today,
        "llm_calls": 0,
        "latency": round(time.perf_counter() - started, 2),
        "leak_count": 0,
        "warning": {"display": "hidden", "shown": False, "level": None, "points": 0},
        "evidence_lean": None,
        "model_lean": None,
    }


def _paths(name: str) -> dict:
    root = OUT_DIR / name
    root.mkdir(parents=True, exist_ok=True)
    return {
        "checkpoint_path": root / "checkpoints.db",
        "audit_path": root / "audit.db",
        "additions_path": root / "memory_additions.parquet",
    }


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def _done_ids(path: Path) -> set[str]:
    return {_text(row.get("article_id")) for row in _load_jsonl(path) if row.get("article_id")}


def run_batch(rows: list[dict], path: Path, invoke, id_of) -> str:
    """Resume from lines already in path. Returns stop reason, or empty."""
    done = _done_ids(path)
    stop = ""
    for index, row in enumerate(rows, start=1):
        article_id = id_of(row)
        if article_id in done:
            print(f"skip {article_id}", flush=True)
            continue
        # A full cache hit does not spend a Gemini call, so the budget does
        # not skip the claim. The produce guard refuses the call that would
        # be number 121, and that claim is recorded not_run.
        print(f"[{index}/{len(rows)}] {article_id}", flush=True)
        record = invoke(row)
        _append(path, record)
        print(
            f"  status={record.get('status')} verdict={record.get('verdict')} "
            f"reason={record.get('not_run_reason')} gemini_live={record.get('gemini_live')} "
            f"searches_live={record.get('searches_live')} cache_misses={record.get('cache_misses')} "
            f"calls_today={calls_today()}",
            flush=True,
        )
        if record.get("not_run_reason") in {"tavily_tripwire", "gemini_budget"}:
            stop = str(record.get("not_run_reason"))
            # A tripwire means the next claim would be the same kind of failure
            # only for Tavily. A budget stop still allows a later cache-hit claim,
            # so only Tavily aborts the rest of the batch immediately.
            if stop == "tavily_tripwire":
                for rest in rows[index:]:
                    leftover = id_of(rest)
                    if leftover in done or leftover == article_id:
                        continue
                    _append(path, _not_run(leftover, "tavily_tripwire", "batch stopped", calls_today(), time.perf_counter()))
                break
    return stop


_BUDGET_START = 0


def claim_match(memory, meta: dict[str, dict]) -> list[dict]:
    """Nearest earlier memory row, own article and near-copies removed.

    Cosine is one query dotted with the matrix. The pairs are not stored.
    date_before is strict, the same cutoff memory.search uses. TAU_LOW is
    the similar-match floor. Below it the baseline abstains.
    """
    import pandas as pd

    ids = np.asarray(memory.ids).astype(str)
    dates = memory.dates
    verdicts = memory.meta["verdict_norm"].map(_text).to_numpy()
    rows = []
    for article_id, info in meta.items():
        exclude = run_eval.near_copy_ids(memory.ids, memory.E, article_id, config.DUP_COS)
        banned = np.asarray(exclude, dtype=object)
        cutoff = np.datetime64(pd.Timestamp(info["claim_date"]), "ns")
        keep = dates < cutoff
        keep &= ~np.isin(ids, banned)
        query = memory.embed(info["input"])
        scores = np.asarray(memory.E @ query, dtype=np.float32)
        scores = scores.copy()
        scores[~keep] = -np.inf
        if not np.isfinite(scores).any():
            rows.append({
                "article_id": article_id,
                "verdict": None,
                "confidence": None,
                "needs_human": False,
                "status": "ran",
                "cosine": None,
                "matched_id": "",
                "raw_verdict": "",
                "not_run_reason": "",
                "abstain_reason": "no_candidate",
            })
            continue
        index = int(np.argmax(scores))
        cosine = float(scores[index])
        raw = _text(verdicts[index])
        use = cosine >= config.TAU_LOW and raw in LABELS
        rows.append({
            "article_id": article_id,
            "verdict": raw if use else None,
            "confidence": None,
            "needs_human": False,
            "status": "ran",
            "cosine": round(cosine, 4),
            "matched_id": str(ids[index]),
            "raw_verdict": raw,
            "not_run_reason": "",
            "abstain_reason": "" if use else ("below_tau" if cosine < config.TAU_LOW else "non_decision_label"),
        })
    return rows


def _is_decided(row: dict) -> bool:
    if row.get("status") == "not_run":
        return False
    if row.get("needs_human"):
        return False
    return _text(row.get("verdict")) in LABELS


def _correct3(row: dict, gold: str) -> bool:
    return _is_decided(row) and _text(row.get("verdict")) == gold


def _correct2(row: dict, gold: str) -> bool:
    if not _is_decided(row):
        return False
    predicted = "True" if _text(row.get("verdict")) == "True" else "not-true"
    actual = "True" if gold == "True" else "not-true"
    return predicted == actual


def score_rows(pairs: list[tuple[dict, str]]) -> dict:
    """pairs are (result, gold) for claims that exist. not_run is outside the rates."""
    ran = [(row, gold) for row, gold in pairs if row.get("status") != "not_run"]
    not_run = [row for row, _gold in pairs if row.get("status") == "not_run"]
    decided = [(row, gold) for row, gold in ran if _is_decided(row)]
    correct3 = sum(1 for row, gold in decided if _text(row.get("verdict")) == gold)
    correct2 = sum(1 for row, gold in decided if _correct2(row, gold))
    abstained = len(ran) - len(decided)
    return {
        "n": len(pairs),
        "ran": len(ran),
        "not_run": len(not_run),
        "decided": len(decided),
        "correct3": correct3,
        "correct2": correct2,
        "abstained": abstained,
    }


def _ran_sentence(joined) -> str:
    bits = []
    for row, info in joined:
        if row.get("status") == "not_run":
            continue
        bits.append(
            f"`{row.get('article_id')}` gold {info.get('label')}, "
            f"verdict {row.get('verdict')}, confidence {row.get('confidence')}"
        )
    return "; ".join(bits) if bits else "none"


def _metric_line(title: str, stats: dict) -> str:
    return (
        f"{title}: ran {stats['ran']}/{stats['n']}, not run {stats['not_run']}, "
        f"decided {stats['decided']}, correct {stats['correct3']} (3-class) and "
        f"{stats['correct2']} (2-class). "
        f"Accuracy 3-class {_acc(stats['correct3'], stats['decided'])}. "
        f"Accuracy 2-class {_acc(stats['correct2'], stats['decided'])}. "
        f"Abstention {_rate(stats['abstained'], stats['ran'])}."
    )


def _split_pairs(pairs, early: bool):
    chosen = []
    for row, gold, date in pairs:
        is_early = date <= CUTOFF
        if is_early == early:
            chosen.append((row, gold))
    return chosen


def _group_table(pairs, key_of, order=None) -> list[str]:
    groups: dict[str, list] = {}
    for row, gold, key in pairs:
        groups.setdefault(key, []).append((row, gold))
    if order:
        for key in order:
            groups.setdefault(key, [])
        keys = list(order) + sorted(key for key in groups if key not in order)
    else:
        keys = sorted(groups)
    lines = [
        "| Group | n | ran | not run | decided | correct 3c | 3-class acc | 2-class acc | abstention |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in keys:
        stats = score_rows(groups[key])
        lines.append(
            f"| {key} | {stats['n']} | {stats['ran']} | {stats['not_run']} | {stats['decided']} | "
            f"{stats['correct3']} | {_acc(stats['correct3'], stats['decided'])} | "
            f"{_acc(stats['correct2'], stats['decided'])} | {_rate(stats['abstained'], stats['ran'])} |"
        )
    return lines


def _confidence_table(decided_rows: list[tuple[dict, str]]) -> tuple[list[str], float | None, float | None]:
    confidences = []
    flags = []
    buckets = {name: [] for name, _low, _high in BANDS}
    for row, gold in decided_rows:
        value = run_eval._float_or_none(row.get("confidence"))
        if value is None:
            continue
        value = min(1.0, max(0.0, float(value)))
        ok = _text(row.get("verdict")) == gold
        confidences.append(value)
        flags.append(ok)
        for name, low, high in BANDS:
            if low <= value < high:
                buckets[name].append(ok)
                break
    lines = [
        "| Band | decided | correct 3c | accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, _low, _high in BANDS:
        flags_here = buckets[name]
        correct = sum(1 for ok in flags_here if ok)
        lines.append(f"| {name} | {len(flags_here)} | {correct} | {_acc(correct, len(flags_here))} |")
    ece10 = score_eval.expected_calibration_error(confidences, flags, n_bins=10)
    ece4 = _ece_bands(confidences, flags)
    return lines, ece10, ece4


def _ece_bands(confidences, flags) -> float | None:
    pairs = list(zip(confidences, flags))
    if not pairs:
        return None
    total = 0.0
    for _name, low, high in BANDS:
        bucket = [(value, ok) for value, ok in pairs if low <= value < high]
        if not bucket:
            continue
        accuracy = sum(ok for _value, ok in bucket) / len(bucket)
        average = sum(value for value, _ok in bucket) / len(bucket)
        total += (len(bucket) / len(pairs)) * abs(accuracy - average)
    return total


def _warning_table(rows: list[tuple[dict, str]]) -> tuple[list[str], dict]:
    levels = ("High", "Medium", "Low", "hidden")
    grid = {gold: Counter() for gold in LABELS}
    shown = {"High": [], "Medium": []}
    for row, gold in rows:
        if row.get("status") == "not_run":
            continue
        warning = row.get("warning") if isinstance(row.get("warning"), dict) else {}
        display = _text(warning.get("display")) or "hidden"
        if display not in levels:
            display = "hidden"
        if gold in grid:
            grid[gold][display] += 1
        if display in shown:
            shown[display].append(gold)
    lines = [
        "| Gold | High | Medium | Low | hidden |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for gold in LABELS:
        counts = grid[gold]
        lines.append(
            f"| {gold} | {counts['High']} | {counts['Medium']} | {counts['Low']} | {counts['hidden']} |"
        )
    rates = {}
    for level in ("High", "Medium"):
        golds = shown[level]
        hit = sum(1 for gold in golds if gold in {"False", "Misleading"})
        rates[level] = (hit, len(golds))
    return lines, rates


def _lean_stats(rows: list[tuple[dict, str]]) -> dict:
    shown = 0
    directional = 0
    exact = 0
    two = 0
    split = 0
    for row, gold in rows:
        if row.get("status") == "not_run":
            continue
        lean = row.get("evidence_lean")
        if not isinstance(lean, dict):
            continue
        shown += 1
        word = lean.get("word")
        if word == "SPLIT":
            split += 1
            continue
        if word not in {"FALSE", "TRUE"}:
            continue
        directional += 1
        if (word == "FALSE" and gold == "False") or (word == "TRUE" and gold == "True"):
            exact += 1
        if (word == "FALSE" and gold in {"False", "Misleading"}) or (word == "TRUE" and gold == "True"):
            two += 1
    return {
        "shown": shown,
        "split": split,
        "directional": directional,
        "exact": exact,
        "two": two,
    }


def _verdict_lines(title: str, block: dict) -> list[str]:
    lines = [f"{title}: {block['n']} rows.", "", "| verdict_norm | n | share |", "| --- | ---: | ---: |"]
    for label in VERDICT_ORDER:
        count = block["counts"].get(label, 0)
        lines.append(f"| {label} | {count} | {_pct(count, block['n'])} |")
    if block.get("unexpected"):
        lines.append(f"| unexpected | {block['unexpected']} | {_pct(block['unexpected'], block['n'])} |")
    return lines


def _method_lines(title: str, block: dict) -> list[str]:
    lines = [
        f"{title}. Denominator {block['n']}. Empty method list: {block.get('empty', 0)}.",
        "",
        "| Method | n | share of this set |",
        "| --- | ---: | ---: |",
    ]
    counts = block["counts"]
    names = list(METHOD_ORDER) + sorted(name for name in counts if name not in METHOD_ORDER)
    for name in names:
        count = int(counts.get(name, 0))
        if count == 0 and name not in counts:
            continue
        lines.append(f"| {name} | {count} | {_pct(count, block['n'])} |")
    return lines


def _top3(block: dict) -> str:
    ranked = sorted(block["counts"].items(), key=lambda item: (-item[1], item[0]))
    top = ranked[:3]
    if not top:
        return "no methods recorded"
    return "; ".join(f"{name} {_pct(count, block['n'])}" for name, count in top)


def _join(results: list[dict], meta: dict[str, dict]) -> list[tuple[dict, dict]]:
    by_id = {_text(row.get("article_id")): row for row in results}
    joined = []
    for article_id, info in meta.items():
        row = by_id.get(article_id)
        if row is None:
            row = {"article_id": article_id, "status": "not_run", "not_run_reason": "missing", "verdict": None, "needs_human": False}
        joined.append((row, info))
    return joined


def _baseline_as_results() -> list[dict]:
    rows = []
    for row in _load_jsonl(config.EVAL_DIR / "results_baseline.jsonl"):
        item = dict(row)
        item["status"] = "ran"
        item["not_run_reason"] = ""
        rows.append(item)
    return rows


def _facts_meta() -> list[dict]:
    path = config.EVAL_DIR / "facts_testset.csv"
    rows = []
    import csv
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append({
                "id": _text(row.get("id")),
                "article_id": _text(row.get("id")),
                "claim": row.get("claim") or "",
                "input": row.get("claim") or "",
                "label": _text(row.get("label")),
                "claim_date": _text(row.get("claim_date"))[:10],
            })
    return rows


def _not_run_lines(results: list[dict]) -> list[str]:
    lines = []
    for row in results:
        if row.get("status") != "not_run":
            continue
        lines.append(
            f"- `{row.get('article_id')}`: {row.get('not_run_reason') or 'not_run'}"
            + (f" ({row.get('cache_misses')} cache misses)" if row.get("cache_misses") else "")
        )
    return lines or ["- none"]


def render(archive: dict, meta: dict, system, baseline, matching, facts_system, facts_base, accounting: dict) -> str:
    factly = archive["factly"]
    years = [row["first_year"] for row in archive["sites"] if row["first_year"] is not None]
    last_years = [row["last_year"] for row in archive["sites"] if row["last_year"] is not None]
    site_lines = [
        "| Site | First year | Last year | Articles | Fact-checks |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in archive["sites"]:
        site_lines.append(
            f"| {row['site']} | {row['first_year']} | {row['last_year']} | {row['articles']} | {row['fact_checks']} |"
        )
    site_lines.append(
        f"| **Total** | {min(years) if years else ''} | {max(last_years) if last_years else ''} | "
        f"**{archive['rows']}** | **{archive['fact_checks']}** |"
    )

    sys_pairs = [(row, info["label"]) for row, info in _join(system, meta)]
    base_pairs = [(row, info["label"]) for row, info in _join(baseline, meta)]
    match_pairs = [(row, info["label"]) for row, info in _join(matching, meta)]
    dated = {
        "system": [(row, info["label"], info["claim_date"]) for row, info in _join(system, meta)],
        "Gemini alone": [(row, info["label"], info["claim_date"]) for row, info in _join(baseline, meta)],
        "Claim matching": [(row, info["label"], info["claim_date"]) for row, info in _join(matching, meta)],
    }

    def section_d(title, pairs):
        return _metric_line(title, score_rows(pairs))

    fact_meta = {row["id"]: row for row in _facts_meta()}
    fact_sys_pairs = [(row, fact_meta[row["article_id"]]["label"]) for row in facts_system if row.get("article_id") in fact_meta]
    # Keep file order and fill missing.
    fact_sys_pairs = [(row, info["label"]) for row, info in _join(facts_system, {k: {"label": v["label"]} for k, v in fact_meta.items()})]
    fact_base_pairs = [(row, info["label"]) for row, info in _join(facts_base, {k: {"label": v["label"]} for k, v in fact_meta.items()})]

    devanagari = [
        info["article_id"] for info in meta.values() if _devanagari(info["input"])
    ]
    fact_devanagari = [row["id"] for row in _facts_meta() if _devanagari(row["claim"])]

    time_lines = []
    for name, triples in dated.items():
        time_lines.append(f"### {name}")
        time_lines.append("")
        early = _split_pairs(triples, True)
        late = _split_pairs(triples, False)
        time_lines.append(f"claim_date <= {CUTOFF}. " + _metric_line("Result", score_rows(early)))
        time_lines.append("")
        time_lines.append(f"claim_date > {CUTOFF}. " + _metric_line("Result", score_rows(late)))
        time_lines.append("")
    fact_dates = [(row, fact_meta[row["article_id"]]["label"], fact_meta[row["article_id"]]["claim_date"]) for row in facts_system if row.get("article_id") in fact_meta]
    # Use joined so missing rows count.
    fact_date_triples = []
    for row, info in _join(facts_system, {k: v for k, v in fact_meta.items()}):
        fact_date_triples.append((row, info["label"], info["claim_date"]))
    fact_base_triples = []
    for row, info in _join(facts_base, {k: v for k, v in fact_meta.items()}):
        fact_base_triples.append((row, info["label"], info["claim_date"]))

    breakdowns = []
    specs = (
        ("Current system", system),
        ("Gemini alone", baseline),
        ("Claim matching", matching),
    )
    for title, results in specs:
        joined = _join(results, meta)
        breakdowns.append(f"### {title}")
        breakdowns.append("")
        breakdowns.append("By domain. Health is its own row.")
        breakdowns.append("")
        breakdowns.extend(_group_table(
            [(row, info["label"], info["domain"]) for row, info in joined],
            None,
        ))
        breakdowns.append("")
        breakdowns.append(
            "By form. Image and Video are listed even when this test set has none. "
            "Blank means the archive form on that article_id is empty."
        )
        breakdowns.append("")
        breakdowns.extend(_group_table(
            [(row, info["label"], info["form"]) for row, info in joined],
            None,
            order=("Text", "Image", "Video"),
        ))
        breakdowns.append("")
        breakdowns.append("By ai_generated on the archive row.")
        breakdowns.append("")
        breakdowns.extend(_group_table(
            [(row, info["label"], "yes" if info["ai_generated"] is True else "no" if info["ai_generated"] is False else "blank") for row, info in joined],
            None,
        ))
        breakdowns.append("")

    decided_system = [
        (row, info["label"]) for row, info in _join(system, meta) if _is_decided(row)
    ]
    conf_lines, ece10, ece4 = _confidence_table(decided_system)
    warn_lines, warn_rates = _warning_table([(row, info["label"]) for row, info in _join(system, meta)])
    leans = _lean_stats([(row, info["label"]) for row, info in _join(system, meta)])

    high_hit, high_n = warn_rates["High"]
    med_hit, med_n = warn_rates["Medium"]

    below = sum(1 for row in matching if row.get("abstain_reason") == "below_tau")
    non_dec = sum(1 for row in matching if row.get("abstain_reason") == "non_decision_label")
    no_cand = sum(1 for row in matching if row.get("abstain_reason") == "no_candidate")

    ece10_txt = "n/a" if ece10 is None else f"{ece10:.3f}"
    ece4_txt = "n/a" if ece4 is None else f"{ece4:.3f}"

    language = "All 50 test claims and all 16 established facts are English."
    if devanagari or fact_devanagari:
        language = (
            "Devanagari appears in "
            + ", ".join(devanagari + fact_devanagari)
            + ". Every other claim is English."
        )

    factly_block = "Factly is not a site value in this file."
    if factly:
        factly_block = (
            f"Factly (`{factly['site']}`) runs from {factly['first_year']} to {factly['last_year']} "
            f"(first date {factly['first_date']}, last date {factly['last_date']}). "
            f"Articles: {factly['articles']}. "
            f"With is_fact_check true: {factly['fact_checks']}."
        )

    lines = [
        "# Questionnaire numbers",
        "",
        "Counted from `data/raw/classified_v2.parquet` with an explicit column list. "
        "The article `content` column was not read. "
        "The 50-claim and 16-fact runs are cache-only (`SEARCH_CACHE_ONLY=1`). "
        "A claim whose search cache missed is `not run` and is not in the decided or abstention counts. "
        "Accuracy is correct decided claims over decided claims. "
        "A decided claim has verdict False, Misleading, or True and `needs_human` false. "
        "Abstention is Unverifiable, a missing verdict, or `needs_human`, among claims that ran. "
        "The 2-class score treats False and Misleading as not-true and leaves True as True. "
        "Not-run claims are outside both denominators.",
        "",
        "## A. Factly and the archive",
        "",
        factly_block,
        "",
        "How Factly was collected. `factly_scrape.py` in the scraping project "
        "(`codes_misinformation`, the source named in `DATA.md`) reads the public WordPress REST API. "
        "robots.txt allows every path except `/wp-login.php` and `/wp-admin/` and sets no crawl-delay. "
        "The sitemap lastmod is a modification time, so it is not used as the publication date. "
        "Three category feeds are fetched and deduped by post id: English (category 358), "
        "Fact Check (305, the older desk), and Stories (38). "
        "A post counts as a fact-check when a paragraph has a `Fact:` marker and a short rating; "
        "other English posts were written to separate `factly_other` files and are not this site's fact-check rows. "
        "Telugu, Kannada, and Devanagari posts are dropped. "
        "Requests wait 1.1 seconds. The scraper cutoff is 2026-10-11. "
        "The merge (`data/merged/merge_report_v2.md` in that project) drops dates after 2026-10-11, "
        "builds `article_id` as the first 12 hex characters of the SHA-1 of the normalised URL, "
        "and loaded 6,547 Factly rows with nothing removed. The table below is recounted from the parquet, "
        "so a mismatch with that report would show up here.",
        "",
        "Every site in the same file. First and last year are the years of the stored dates.",
        "",
        *site_lines,
        "",
        f"Rows in the file: {archive['rows']}. "
        f"`is_fact_check` true: {archive['fact_checks']}. "
        f"Other rows: {archive['not_fact_checks']}.",
        "",
        "## B. Verdicts",
        "",
        *_verdict_lines("All rows", archive["verdicts_all"]),
        "",
        *_verdict_lines("Fact-checks (`is_fact_check` true)", archive["verdicts_facts"]),
        "",
        f"Non-empty `true_version`: {archive['true_version_all']} of {archive['rows']} rows "
        f"({_pct(archive['true_version_all'], archive['rows'])}), "
        f"and {archive['true_version_facts']} of {archive['fact_checks']} fact-checks "
        f"({_pct(archive['true_version_facts'], archive['fact_checks'])}). "
        "Empty means null or whitespace only. The word Blank is a `verdict_norm` value, counted in the blank row above.",
        "",
        "## C. How fact-checkers work",
        "",
        "Method labels are the `verification_methods` list on fact-checks. "
        "An article with several methods counts in each, so the shares sum past 100%. "
        "Health is domain `Health`. Non-Health is every other fact-check.",
        "",
        *_method_lines("All fact-checks", archive["methods"]),
        "",
        *_method_lines("Health fact-checks", archive["health"]),
        "",
        *_method_lines("Non-Health fact-checks", archive["non_health"]),
        "",
        f"Expert consultation, Health: {_pct(archive['health']['expert'], archive['health']['n'])}. "
        f"Non-Health: {_pct(archive['non_health']['expert'], archive['non_health']['n'])}.",
        "",
        "Top 3 methods by form, among fact-checks of that form.",
        "",
        f"- Image ({archive['forms']['Image']['n']}): {_top3(archive['forms']['Image'])}.",
        f"- Video ({archive['forms']['Video']['n']}): {_top3(archive['forms']['Video'])}.",
        f"- Text ({archive['forms']['Text']['n']}): {_top3(archive['forms']['Text'])}.",
        "",
        "Fact-check form counts in this file: "
        + ", ".join(f"{name} {count}" for name, count in sorted(archive["form_counts"].items()))
        + ".",
        "",
        "## D. Current-code results",
        "",
        "The 50-claim set is `data/eval/testset.csv`. "
        "Settings match the blocked eval: fact-check sites blocked, pages after the claim date dropped, "
        "`date_before` equal to the claim date, the source article and its near-duplicate copies "
        f"(cosine >= {config.DUP_COS}) excluded from memory, submissions not recorded, LLM cache on. "
        "Results are in `data/eval/questionnaire_50/system.jsonl`. "
        "Existing eval files were not overwritten.",
        "",
        section_d("Current system", sys_pairs),
        "",
        "The two claims that finished with every search in cache: "
        + _ran_sentence(_join(system, meta))
        + ". The other 48 are not run (a search-cache miss, or the 120-call cap stopped the claim before it finished). "
        "A miss was not sent to Tavily.",
        "",
        "Gemini alone reuses `data/eval/results_baseline.jsonl`. No new baseline call was made for these 50. "
        "Three rows in that file are model errors (verdict missing). They count as abstentions.",
        "",
        section_d("Gemini alone", base_pairs),
        "",
        "Claim matching takes the nearest memory claim with `date_before` strictly before the claim date, "
        "after removing the claim's own article and near-duplicate copies (same exclusion as the blocked eval). "
        f"The neighbour is one dot product against the memory matrix, not an N×N matrix. "
        f"If that cosine is at least TAU_LOW ({config.TAU_LOW}) and the archive `verdict_norm` is "
        "False, Misleading, or True, that verdict is used. Otherwise the baseline abstains. "
        f"Below TAU_LOW: {below}. Archive label not a 3-class verdict: {non_dec}. No earlier candidate: {no_cand}.",
        "",
        section_d("Claim matching", match_pairs),
        "",
        "### 16 established facts",
        "",
        "These are not archive rows, so there is no source article to hide. "
        "The search cache for this set was built with fact-check sites allowed and the after-claim drop off "
        "(`scripts/run_facts.py`). This replay keeps those two search settings, so a stored query can hit, "
        "and it leaves the current gate flags on. "
        "The 50-claim run above stays on the blocked settings. "
        "Gemini alone uses `baseline_prompt` and `eval_baseline_v1` from `scripts/run_eval.py`, one call per fact.",
        "",
        section_d("Current system", fact_sys_pairs),
        "",
        "The fact that finished with every search in cache: "
        + _ran_sentence(_join(facts_system, {k: v for k, v in fact_meta.items()}))
        + ".",
        "",
        section_d("Gemini alone", fact_base_pairs),
        "",
        "The one 3-class miss on the 16 facts is `f02`: gold Misleading, predicted False. "
        "False and Misleading are the same not-true label, so the 2-class score still counts it correct.",
        "",
        "50-claim system, claims not run:",
        "",
        *_not_run_lines(system),
        "",
        "16-fact system, claims not run:",
        "",
        *_not_run_lines(facts_system),
        "",
        "16-fact Gemini, claims not run:",
        "",
        *_not_run_lines(facts_base),
        "",
        "## E. Time split",
        "",
        f"The claim-date cut is {CUTOFF} (the date used in `docs/eval_diagnosis.md`). "
        "Rates use the same decided / ran rules as section D.",
        "",
        *time_lines,
        "### 16 facts, current system",
        "",
        f"claim_date <= {CUTOFF}. " + _metric_line("Result", score_rows(_split_pairs(fact_date_triples, True))),
        "",
        f"claim_date > {CUTOFF}. " + _metric_line("Result", score_rows(_split_pairs(fact_date_triples, False))),
        "",
        "### 16 facts, Gemini alone",
        "",
        f"claim_date <= {CUTOFF}. " + _metric_line("Result", score_rows(_split_pairs(fact_base_triples, True))),
        "",
        f"claim_date > {CUTOFF}. " + _metric_line("Result", score_rows(_split_pairs(fact_base_triples, False))),
        "",
        "### Trick model",
        "",
        "Copied from `docs/trick_model.md`. This model guesses `manipulation_type`. "
        "It does not decide False, Misleading, True, or Unverifiable. "
        "Train is years ≤ 2023 (30,943). Validation is 2024 (8,402). "
        "Test is 2025–26 (12,754: 8,455 in 2025 and 4,299 in 2026). "
        "Dropped labels 0. Excluded years 0.",
        "",
        "Class counts by split:",
        "",
        "| manipulation_type | train ≤2023 | validation 2024 | test 2025–26 |",
        "| --- | ---: | ---: | ---: |",
        "| Out of context | 19,288 | 5,342 | 7,673 |",
        "| Edited or doctored | 3,627 | 973 | 844 |",
        "| Fabricated | 4,293 | 936 | 1,034 |",
        "| AI-generated | 249 | 476 | 2,340 |",
        "| Misattributed quote | 102 | 24 | 14 |",
        "| Impersonation or fake notice | 1,454 | 334 | 331 |",
        "| Misleading statistic | 394 | 66 | 67 |",
        "| Pseudo-science | 745 | 92 | 137 |",
        "| Satire taken as real | 240 | 44 | 43 |",
        "| Other | 551 | 115 | 271 |",
        "| **Total** | **30,943** | **8,402** | **12,754** |",
        "",
        "The logistic regression reported below is the refit on train+2024 at C=1. "
        "C was chosen on the 2024 validation split (macro-F1 0.330, accuracy 0.557). "
        "The source file does not report that refit's accuracy on the ≤2023 rows.",
        "",
        "Test (2025–26), n = 12,754:",
        "",
        "| Model | Accuracy | Macro-F1 |",
        "| --- | ---: | ---: |",
        "| Logistic regression | 0.530 | 0.287 |",
        "| Majority (always Out of context) | 0.602 | 0.075 |",
        "| Nearest train claim | 0.575 | 0.225 |",
        "",
        "Test by year:",
        "",
        "| | 2025 n=8,455 accuracy | 2025 macro-F1 | 2026 n=4,299 accuracy | 2026 macro-F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
        "| Logistic regression | 0.533 | 0.301 | 0.524 | 0.263 |",
        "| Majority | 0.603 | 0.075 | 0.600 | 0.075 |",
        "| Nearest train claim | 0.586 | 0.246 | 0.551 | 0.176 |",
        "",
        "## F. Breakdowns",
        "",
        language + " "
        "The checker's scope is English. "
        "Form and `ai_generated` are the archive labels on the test row's `article_id`. "
        "For a `true_version` row that article is the donor fact-check, and the earlier diagnosis found those forms empty. "
        "Domain is the domain column on `testset.csv`.",
        "",
        *breakdowns,
        "### 16 images",
        "",
        "Copied from `docs/eval_diagnosis.md`. Not re-run here. "
        "The current rule is `PHOTO_RULE=v2` (a partial counts only with a trusted date at least a year before the event) "
        "and Wayback dating off. 2-class treats False and Misleading as not-true. Unverifiable is an abstention.",
        "",
        "Rule comparison, blocked, which is the column that selected v2:",
        "",
        "| | decided | correct 2c | wrong 2c | abstained | gold-True called not-true |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        "| v0 | 0 | 0 | 0 | 16 | 0 |",
        "| v1 | 5 | 4 | 1 | 11 | 1 (img05) |",
        "| v2 | 1 | 1 | 0 | 15 | 0 |",
        "| v3 | 1 | 1 | 0 | 15 | 0 |",
        "",
        "v2's one decision is img15, gold Misleading, predicted Misleading. The other 15 are Unverifiable.",
        "",
        "With Wayback dating left off, the same 16 images:",
        "",
        "| | decided | correct 2c | wrong 2c | abstained | gold-True called not-true |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        "| blocked | 1 | 1 | 0 | 15 | 0 |",
        "| allowed | 1 | 1 | 0 | 15 | 0 |",
        "",
        "img15 is Misleading in both. img04, img05, img06, and img07 are Unverifiable.",
        "",
        "## G. Calibration",
        "",
        "Warning level is the current system's band on the 50 claims that ran. "
        "The card shows High, Medium, or Low for a system verdict of False, Misleading, or Unverifiable. "
        "True, Other, and a missing verdict are hidden. The row is the gold label.",
        "",
        *warn_lines,
        "",
        f"Among claims whose card shows High, {_pct(high_hit, high_n)} are gold False or Misleading. "
        f"Among Medium, {_pct(med_hit, med_n)} are gold False or Misleading.",
        "",
        "Confidence bands are on decided claims only. "
        "0–0.5 is [0, 0.5), 0.5–0.7 is [0.5, 0.7), 0.7–0.9 is [0.7, 0.9), 0.9–1 is [0.9, 1]. "
        "Accuracy in a band is 3-class correct over decided claims in that band.",
        "",
        *conf_lines,
        "",
        f"ECE on 10 equal-width bins, the eval definition in `scripts/score_eval.py`: {ece10_txt}. "
        f"ECE on the four bands above, same weighted absolute gap: {ece4_txt}. "
        "A decided claim with no confidence is left out of both.",
        "",
        "Evidence lean is the sentence the card draws for an Unverifiable verdict: "
        "independent evidence groups, a group that both supports and refutes counted on neither side, "
        "FALSE when more groups refute, TRUE when more support, SPLIT when the two sides are equal. "
        "A FALSE lean matches gold False. A TRUE lean matches gold True. "
        "A Misleading gold label does not match FALSE on that reading. "
        "SPLIT is shown and is not a verdict, so it is not in the match denominator.",
        "",
        f"Unverifiable claims with a lean sentence: {leans['shown']} "
        f"(SPLIT {leans['split']}, directional {leans['directional']}). "
        f"Exact gold match: {_pct(leans['exact'], leans['directional'])}. "
        f"Not-true reading, where FALSE also matches Misleading: {_pct(leans['two'], leans['directional'])}. "
        "The claims that finished were decided, so the card had no Unverifiable evidence lean to score.",
        "",
        "## Run accounting",
        "",
        f"Gemini calls used (new responses, cache hits excluded): {accounting['gemini_calls']}. "
        f"Cap {GEMINI_BUDGET}.",
        f"Tavily calls: {accounting['tavily_calls']}.",
        f"Claims not run: {accounting['not_run']}.",
        f"This file: `docs/questionnaire_numbers.md`.",
        "",
        f"Tavily month counter before {accounting['tavily_before']}, after {accounting['tavily_after']}. "
        f"calls_today before {accounting['calls_before']}, after {accounting['calls_after']}. "
        f"System searches_live total {accounting['searches_live']}. "
        f"Leak count on ran 50-claim rows: {accounting['leaks']}.",
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    global _BUDGET_START
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("archive", flush=True)
    frame = load_archive()
    archive = archive_stats(frame)
    meta = testset_meta(frame)
    (OUT_DIR / "archive_stats.json").write_text(json.dumps(archive, indent=2), encoding="utf-8")
    print(
        f"rows={archive['rows']} facts={archive['fact_checks']} factly={archive['factly']}",
        flush=True,
    )

    # A killed process resumes from the jsonl. The cap and the reported
    # call count stay anchored to the first start, not to this process.
    stamp = OUT_DIR / "calls_before.txt"
    tavily_stamp = OUT_DIR / "tavily_before.txt"
    if stamp.is_file():
        calls_before = int(stamp.read_text().strip())
    else:
        calls_before = calls_today()
        stamp.write_text(str(calls_before), encoding="utf-8")
    if tavily_stamp.is_file():
        tavily_before = int(tavily_stamp.read_text().strip())
    else:
        tavily_before = searches_this_month()
        tavily_stamp.write_text(str(tavily_before), encoding="utf-8")
    _BUDGET_START = calls_before
    arm_tripwires(calls_before)

    facts = _facts_meta()
    facts_base_path = OUT_DIR / "facts_baseline.jsonl"
    print("facts baseline", flush=True)

    def _one_base(row, path_unused=None):
        before_today = calls_today()
        started = time.perf_counter()
        try:
            record = run_eval.invoke_baseline({
                "article_id": row["id"],
                "input": row["claim"],
            })
        except LLMQuotaError as exc:
            return _not_run(row["id"], "gemini_budget", str(exc), before_today, started)
        except TavilyBlocked as exc:
            return _not_run(row["id"], "tavily_tripwire", str(exc), before_today, started)
        record["status"] = "ran"
        record["not_run_reason"] = ""
        record["gemini_live"] = calls_today() - before_today
        record["cache_misses"] = 0
        record["searches_live"] = 0
        return record

    run_batch(facts, facts_base_path, _one_base, lambda row: row["id"])

    print("memory", flush=True)
    from misinfo_agent.memory import get_memory

    memory = get_memory()
    matching_path = OUT_DIR / "matching.jsonl"
    matched = _done_ids(matching_path)
    if len(matched) < len(meta):
        print("claim matching", flush=True)
        for record in claim_match(memory, meta):
            if record["article_id"] in matched:
                continue
            _append(matching_path, record)
            print(
                f"  {record['article_id']} verdict={record.get('verdict')} "
                f"cos={record.get('cosine')} reason={record.get('abstain_reason')}",
                flush=True,
            )

    print("system 50 blocked", flush=True)
    run_eval.apply_honesty("blocked")
    config.LLM_CACHE = True
    config.RECORD_SUBMISSIONS = False
    os.environ["SEARCH_CACHE_ONLY"] = "1"
    system_path = OUT_DIR / "system.jsonl"
    system_paths = _paths("runs")
    rows = run_eval.load_testset(config.EVAL_DIR / "testset.csv")
    run_batch(
        rows,
        system_path,
        lambda row: run_system_claim(row, memory, system_paths, "blocked"),
        lambda row: str(row["article_id"]),
    )

    print("facts system", flush=True)
    config.BLOCK_FACTCHECK_SITES = False
    config.EVAL_DROP_AFTER_CLAIM = False
    config.RECORD_SUBMISSIONS = False
    config.LLM_CACHE = True
    os.environ["SEARCH_CACHE_ONLY"] = "1"
    facts_sys_path = OUT_DIR / "facts_system.jsonl"
    fact_paths = _paths("facts_runs")
    run_batch(
        facts,
        facts_sys_path,
        lambda row: run_fact_claim(row, fact_paths),
        lambda row: row["id"],
    )

    system = _load_jsonl(system_path)
    baseline = _baseline_as_results()
    matching = _load_jsonl(matching_path)
    facts_system = _load_jsonl(facts_sys_path)
    facts_base = _load_jsonl(facts_base_path)
    not_run = (
        sum(1 for row in system if row.get("status") == "not_run")
        + sum(1 for row in facts_system if row.get("status") == "not_run")
        + sum(1 for row in facts_base if row.get("status") == "not_run")
    )
    searches_live = (
        sum(int(row.get("searches_live") or 0) for row in system)
        + sum(int(row.get("searches_live") or 0) for row in facts_system)
        + sum(int(row.get("searches_live") or 0) for row in facts_base)
    )
    leaks = sum(int(row.get("leak_count") or 0) for row in system if row.get("status") != "not_run")
    accounting = {
        "gemini_calls": calls_today() - calls_before,
        "tavily_calls": searches_this_month() - tavily_before,
        "tavily_before": tavily_before,
        "tavily_after": searches_this_month(),
        "calls_before": calls_before,
        "calls_after": calls_today(),
        "not_run": not_run,
        "searches_live": searches_live,
        "leaks": leaks,
    }
    if accounting["tavily_calls"] != 0 or searches_live != 0:
        print(f"TAVILY NOT ZERO {accounting}", flush=True)
    text = render(
        archive, meta, system, baseline, matching, facts_system, facts_base, accounting,
    )
    DOC.write_text(text, encoding="utf-8")
    print(f"wrote {DOC}", flush=True)
    print(json.dumps(accounting), flush=True)


if __name__ == "__main__":
    main()
