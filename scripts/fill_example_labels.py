"""Fill search and label caches for the demo example buttons.

One live run per example, a second live run only when the verdict is
Unverifiable, then two cache-only runs that must match. Stops when the
live calls for this process pass 60 Tavily or 200 Gemini.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.pop("LABEL_CACHE_DIR", None)

import misinfo_agent.config as config  # noqa: E402
from app.examples import TEXT as _TEXT_EXAMPLES  # noqa: E402
from misinfo_agent.graph import build_graph, run_pipeline  # noqa: E402
from misinfo_agent.llm import LLMQuotaError, calls_today, get_usage, reset_usage  # noqa: E402
from misinfo_agent.search import SearchQuotaError, get_search_usage, reset_search_usage  # noqa: E402

TAVILY_BUDGET = 60
GEMINI_BUDGET = 200
CHECKPOINT = config.DATA_DIR / "cache" / "example_fill_ckpt.db"
AUDIT = config.DATA_DIR / "cache" / "example_fill_audit.db"
ADDITIONS = config.DATA_DIR / "cache" / "example_fill_additions.parquet"

_STANCE = {"stance", "stance_repair"}
_DECIDED = {"False", "Misleading", "True"}


def _budget(spent: dict) -> str:
    # At the cap, the next run would be the one that goes past it.
    if spent["tavily"] >= TAVILY_BUDGET or spent["gemini"] >= GEMINI_BUDGET:
        return (
            f"BUDGET STOP tavily={spent['tavily']}/{TAVILY_BUDGET} "
            f"gemini={spent['gemini']}/{GEMINI_BUDGET}"
        )
    return ""


def _run(text: str, cache_only: bool) -> dict:
    if cache_only:
        os.environ["SEARCH_CACHE_ONLY"] = "1"
    else:
        os.environ.pop("SEARCH_CACHE_ONLY", None)
    before = calls_today()
    reset_usage()
    reset_search_usage()
    out = run_pipeline(
        text,
        input_type="text",
        checkpoint_path=CHECKPOINT,
        audit_path=AUDIT,
        additions_path=ADDITIONS,
    )
    usage = get_usage()
    searches = get_search_usage()
    result = out.get("result") or out.get("review") or {}
    reasons = []
    sufficiency = result.get("sufficiency") if isinstance(result, dict) else None
    if isinstance(sufficiency, dict):
        reasons = [str(item) for item in (sufficiency.get("reasons") or []) if str(item).strip()]
    if not reasons and out.get("thread_id"):
        # A reused fact-check skips the evidence gate. The card sometimes
        # has an empty sufficiency list; the checkpoint still has the sentence.
        graph = build_graph(CHECKPOINT, AUDIT)
        snap = graph.get_state({"configurable": {"thread_id": out["thread_id"]}})
        state = snap.values or {}
        reasons = [str(item) for item in (state.get("gate_reasons") or []) if str(item).strip()]
    stance_rows = [
        row for row in usage
        if row.get("purpose") in _STANCE
    ]
    return {
        "status": out.get("status"),
        "thread_id": out.get("thread_id"),
        "verdict": result.get("verdict") if isinstance(result, dict) else None,
        "gate": " | ".join(reasons),
        "tavily_live": sum(1 for row in searches if row.get("status") == "ran" and not row.get("cached")),
        "tavily_cached": sum(1 for row in searches if row.get("cached")),
        "tavily_miss": sum(1 for row in searches if row.get("cache_miss")),
        "gemini_live": calls_today() - before,
        "stance_calls": len(stance_rows),
        "stance_live": sum(1 for row in stance_rows if not row.get("cached")),
    }


def _sources(thread_id: str) -> list[str]:
    graph = build_graph(CHECKPOINT, AUDIT)
    snap = graph.get_state({"configurable": {"thread_id": thread_id}})
    state = snap.values or {}
    rows = ((state.get("investigate_stats") or {}).get("stance_rows") or [])
    lines = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        lines.append(
            f"  {row.get('stance') or '-'}  {row.get('netloc') or ''}  {row.get('url') or ''}"
        )
    if not lines:
        lines.append("  (no stance rows)")
    extra = state.get("gate_reasons") or []
    if extra:
        lines.append("  gate: " + " | ".join(str(item) for item in extra))
    return lines


def _charge(spent: dict, row: dict) -> None:
    spent["tavily"] += int(row["tavily_live"])
    spent["gemini"] += int(row["gemini_live"])


def _show(label: str, phase: str, row: dict) -> None:
    print(
        f"{label} | {phase} | verdict={row['verdict']} | "
        f"search {row['tavily_cached']} cached / {row['tavily_live']} live"
        f" miss={row['tavily_miss']} | "
        f"gemini_live={row['gemini_live']} stance_calls={row['stance_calls']} | "
        f"gate: {row['gate'] or '-'}",
        flush=True,
    )


def main() -> int:
    spent = {"tavily": 0, "gemini": 0}
    print(f"calls_today at start: {calls_today()}", flush=True)
    failed = []
    wanted = {item.strip() for item in sys.argv[1:] if item.strip()}
    examples = [
        example for example in _TEXT_EXAMPLES
        if not wanted or example["title"] in wanted
    ]
    if wanted and not examples:
        print("no example matched: " + ", ".join(sorted(wanted)), flush=True)
        return 2
    for example in examples:
        label = example["title"]
        text = example["input"]
        stop = _budget(spent)
        if stop:
            print(stop, flush=True)
            return 2
        try:
            live = _run(text, cache_only=False)
        except (LLMQuotaError, SearchQuotaError) as exc:
            print(f"{label} | live | STOP {type(exc).__name__}: {exc}", flush=True)
            return 2
        _charge(spent, live)
        _show(label, "live", live)
        if live["verdict"] not in _DECIDED:
            stop = _budget(spent)
            if stop:
                print(stop, flush=True)
                print(f"{label} still {live['verdict']} before the second live run", flush=True)
                return 2
            try:
                live = _run(text, cache_only=False)
            except (LLMQuotaError, SearchQuotaError) as exc:
                print(f"{label} | live-2 | STOP {type(exc).__name__}: {exc}", flush=True)
                return 2
            _charge(spent, live)
            _show(label, "live-2", live)
            if live["verdict"] not in _DECIDED:
                print(f"STOP {label} still {live['verdict']}", flush=True)
                for line in _sources(live["thread_id"] or ""):
                    print(line, flush=True)
                failed.append(label)
                continue
        for phase in ("cache-1", "cache-2"):
            stop = _budget(spent)
            if stop:
                print(stop, flush=True)
                return 2
            try:
                cached = _run(text, cache_only=True)
            except (LLMQuotaError, SearchQuotaError) as exc:
                print(f"{label} | {phase} | STOP {type(exc).__name__}: {exc}", flush=True)
                return 2
            _charge(spent, cached)
            _show(label, phase, cached)
            if cached["verdict"] != live["verdict"] or cached["tavily_live"] or cached["stance_calls"]:
                print(
                    f"MISMATCH {label} {phase}: live={live['verdict']} "
                    f"cache={cached['verdict']} tavily_live={cached['tavily_live']} "
                    f"stance_calls={cached['stance_calls']}",
                    flush=True,
                )
                failed.append(f"{label} {phase}")
    print(
        f"TOTAL tavily_live={spent['tavily']} gemini_live={spent['gemini']}",
        flush=True,
    )
    if failed:
        print("FAILED " + ", ".join(failed), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
