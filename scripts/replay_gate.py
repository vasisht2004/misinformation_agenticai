"""Replay the gate on the latest checkpoint of every stored thread.

No model call and no search. The evidence is the checkpoint copy. The
verdict is the one assess would write from that table and from the
refute_kind already stored on the thread. Keys are removed before the
package is imported, and a live call is replaced with a raise.

The first pass uses the flags as they are set in config. Pass
``--flags`` to score another set, which turns the named flags on and
the other three calibration flags off.
"""

from __future__ import annotations

import argparse
import csv
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LABELS = ("False", "Misleading", "True")
FLAGS = (
    "TRUE_BAR_RELAXED",
    "TIER_FIXES",
    "G1_TABLE_EXT",
    "SHARED_SOURCE_IGNORE_QUOTES",
)
# The tier each named host had before TIER_FIXES. Printed, not fitted.
TIER_SITES = (
    ("BOOM", "https://boomlive.in/fact-check"),
    ("WebQoof", "https://www.thequint.com/news/webqoof"),
    ("NewsMeter", "https://newsmeter.in/fact-check"),
    ("YouTurn", "https://en.youturn.in/factcheck"),
    ("India Today fact check", "https://www.indiatoday.in/fact-check"),
    ("Fact Crescendo", "https://english.factcrescendo.com/fact-check"),
    ("Newschecker", "https://newschecker.in/fact-check"),
    ("DFRAC", "https://dfrac.org/fact-check"),
    ("Vishvas News", "https://www.vishvasnews.com/fact-check"),
    ("PTI fact check", "https://www.ptinews.com/fact-check"),
    ("Telugu Post", "https://telugupost.com/fact-check"),
    ("Digiteye", "https://digiteye.in/fact-check"),
    ("Lighthouse", "https://lighthousejournalism.com/fact-check"),
    ("First Check", "https://firstcheck.in/fact-check"),
    ("Factly", "https://factly.in/fact-check"),
    ("time.com", "https://time.com/story"),
    ("abc.net.au", "https://www.abc.net.au/news/story"),
)
_COUNTER_FILES = (
    ROOT / "data" / "cache" / "llm_daily_count.json",
    ROOT / "data" / "cache" / "search_monthly_count.json",
)
_SNAPSHOT: dict | None = None
FOCUS = "0ab825964c1e"


def _arm() -> None:
    """Drop the keys and freeze the quota files before a client can be built."""
    global _SNAPSHOT
    os.environ.pop("GEMINI_API_KEY", None)
    os.environ.pop("TAVILY_API_KEY", None)
    os.environ["SEARCH_CACHE_ONLY"] = "1"
    _SNAPSHOT = {
        path: path.read_bytes() if path.is_file() else None
        for path in _COUNTER_FILES
    }


def _counters_unchanged() -> None:
    if _SNAPSHOT is None:
        raise SystemExit("counter snapshot missing")
    current = {
        path: path.read_bytes() if path.is_file() else None
        for path in _COUNTER_FILES
    }
    if current != _SNAPSHOT:
        raise SystemExit("COUNTERS CHANGED")
    print("COUNTERS UNCHANGED")


def _tripwire() -> None:
    """A cache miss must raise. Importing the package must not call out."""
    import misinfo_agent.llm as llm
    import misinfo_agent.search as search

    # load_dotenv runs on import and would put a deleted key back.
    os.environ.pop("GEMINI_API_KEY", None)
    os.environ.pop("TAVILY_API_KEY", None)

    def _blocked(*_args, **_kwargs):
        raise SystemExit("live call blocked")

    llm._produce = _blocked
    search._real = _blocked


def _show(label) -> str:
    if label is None or str(label).strip() == "":
        return "—"
    return str(label).strip()


def _norm(label):
    if label is None:
        return None
    text = str(label).strip()
    return text or None


def _cell(value) -> str:
    return " ".join(str(value if value is not None else "—").split()).replace("|", "/")


def replay_verdict(state: dict, gated: dict):
    """The label assess would store. No model call.

    A failed assess call stored Unverifiable and must stay that way: the
    gate did not withhold it, the draft never arrived. A reused prior
    keeps the archive label. search_more has no verdict yet.
    """
    from misinfo_agent.assess import (
        ASSESS_API_FAILURE,
        _archive_verdict,
        _best,
        _core_id,
        _kinds_for_refuted,
        _photo_context,
        _verdict,
    )

    reasons = [str(item) for item in (state.get("gate_reasons") or [])]
    # The template path mentions a failed call and still keeps the rule's
    # label. Only the withhold path stores this sentence and this reason.
    if (
        state.get("unverifiable_reason") == "assess_api_error"
        or ASSESS_API_FAILURE in reasons
        or state.get("explanation") == ASSESS_API_FAILURE
    ):
        return "Unverifiable"
    if state.get("checkable") is False:
        return "Other"
    if state.get("route") == "reuse_prior":
        return _archive_verdict(_best(state))
    gate_name = gated.get("gate")
    if gate_name in {None, "search_more", "skipped"}:
        return None
    # assess leaves these empty. A finished non-blocking run then stores
    # Unverifiable. A blocking interrupt is still None, and that is the
    # verdict on that checkpoint.
    if gate_name in {"conflicting", "error"}:
        if state.get("review_status") in {"pending", "approved", "edited", "rejected"}:
            return "Unverifiable"
        if state.get("unverifiable_reason") in {"conflicting_credible_sources", "error"}:
            return "Unverifiable"
        return None
    view = dict(state)
    view["gate"] = gated.get("gate")
    view["gate_reasons"] = list(gated.get("gate_reasons") or [])
    view["atomic_status"] = dict(gated.get("atomic_status") or {})
    kinds: dict = {}
    for item in state.get("atomic_results") or []:
        if isinstance(item, dict):
            kinds[str(item.get("atomic_id") or "")] = item.get("refute_kind")
    if _photo_context(view):
        kinds[_core_id(view)] = "out_of_context"
    kinds = _kinds_for_refuted(view, kinds)
    # A refuted core with no stored category is not a verdict. The live
    # card says Unverifiable. The replay says the assess step has to be
    # run again, and the score leaves the thread out.
    core = _core_id(view)
    status = str((view.get("atomic_status") or {}).get(core) or "")
    if status == "refuted" and not kinds.get(core):
        return "needs assess"
    label, _caveats, _needs_human = _verdict(view, kinds, [])
    return label


def _load_gold() -> tuple[dict[str, str], dict[str, str]]:
    articles: dict[str, str] = {}
    path = ROOT / "data" / "eval" / "testset.csv"
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                articles[str(row.get("article_id") or "")] = str(row.get("label") or "")
    facts: dict[str, str] = {}
    path = ROOT / "data" / "eval" / "facts_testset.csv"
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                facts[str(row.get("id") or "")] = str(row.get("label") or "")
    return articles, facts


def _gold_for(thread_id: str, articles: dict[str, str], facts: dict[str, str]):
    parts = str(thread_id).split("-")
    # facts-f02-… and post16-f05-… and questionnaire-fact-f15-… all carry the id.
    for part in parts:
        if part in facts:
            kind = "16" if parts[0] == "facts" else None
            return facts[part], part, kind
    if len(parts) >= 2 and parts[1] in articles:
        return articles[parts[1]], parts[1], "50"
    return None, None, None


def _db_tag(path: Path) -> str:
    data = ROOT / "data"
    if path.parent == data:
        return "live"
    try:
        return str(path.parent.relative_to(data))
    except ValueError:
        return path.parent.name


def _load_db(path: Path) -> list[dict]:
    """Latest checkpoint of each thread. Read-only. No graph compile."""
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    serde = JsonPlusSerializer()
    uri = f"file:{path}?mode=ro"
    found = []
    with sqlite3.connect(uri, uri=True, timeout=30) as conn:
        tables = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='checkpoints'"
        ).fetchone()
        if not tables:
            return []
        rows = conn.execute(
            """
            SELECT c.thread_id, c.checkpoint_id, c.type, c.checkpoint
            FROM checkpoints AS c
            JOIN (
                SELECT thread_id, MAX(checkpoint_id) AS checkpoint_id
                FROM checkpoints
                WHERE checkpoint_ns = ''
                GROUP BY thread_id
            ) AS latest
              ON c.thread_id = latest.thread_id
             AND c.checkpoint_id = latest.checkpoint_id
             AND c.checkpoint_ns = ''
            """
        ).fetchall()
    tag = _db_tag(path)
    for thread_id, checkpoint_id, stored_type, blob in rows:
        if not thread_id or blob is None:
            continue
        try:
            payload = serde.loads_typed((stored_type or "msgpack", bytes(blob)))
        except Exception as exc:
            print(f"UNREADABLE {tag}:{thread_id} {type(exc).__name__}")
            continue
        values = payload.get("channel_values") if isinstance(payload, dict) else None
        if not isinstance(values, dict) or not values:
            continue
        found.append({
            "thread_id": str(thread_id),
            "checkpoint_id": str(checkpoint_id or ""),
            "db": str(path),
            "tag": tag,
            "state": values,
        })
    return found


def _judge(state: dict) -> tuple:
    """Run the gate with the leakage guard this thread was actually scored under.

    A blocked or allowed eval set EVAL_DROP_AFTER_CLAIM for the process.
    A demo thread and a facts thread did not. The file default is off,
    which would count a later page the eval had dropped.
    """
    import misinfo_agent.config as config
    from misinfo_agent.gate import gate

    marks = state.get("run_marks") if isinstance(state.get("run_marks"), dict) else {}
    previous = config.EVAL_DROP_AFTER_CLAIM
    config.EVAL_DROP_AFTER_CLAIM = "eval_sites" in marks
    try:
        gated = gate(state)
    finally:
        config.EVAL_DROP_AFTER_CLAIM = previous
    return replay_verdict(state, gated), gated


def _apply(names: set[str]) -> dict:
    import misinfo_agent.config as config

    saved = {name: getattr(config, name) for name in FLAGS}
    for name in FLAGS:
        setattr(config, name, name in names)
    return saved


def _restore(saved: dict) -> None:
    import misinfo_agent.config as config

    for name, value in saved.items():
        setattr(config, name, value)


def _score(records: list[dict], key: str) -> dict:
    golds = []
    preds = []
    for record in records:
        gold = record.get("gold")
        if gold not in LABELS:
            continue
        golds.append(gold)
        preds.append(record.get(key))
    decided = [index for index, label in enumerate(preds) if label in LABELS]
    correct3 = sum(1 for index in decided if preds[index] == golds[index])
    correct2 = sum(
        1
        for index in decided
        if (preds[index] == "True") == (golds[index] == "True")
    )
    n = len(decided)
    return {
        "n": len(golds),
        "decided": n,
        "correct3": correct3,
        "wrong3": n - correct3,
        "correct2": correct2,
        "wrong2": n - correct2,
    }


def _fmt_score(title: str, metrics: dict) -> str:
    return (
        f"{title}: n={metrics['n']} decided={metrics['decided']} "
        f"3-class correct={metrics['correct3']} wrong={metrics['wrong3']} "
        f"2-class correct={metrics['correct2']} wrong={metrics['wrong2']}"
    )


def _latest(records: list[dict], tag: str, kind: str) -> list[dict]:
    best: dict[str, dict] = {}
    for record in records:
        if record.get("tag") != tag or record.get("kind") != kind or not record.get("gold_id"):
            continue
        current = best.get(record["gold_id"])
        if current is None or record["checkpoint_id"] > current["checkpoint_id"]:
            best[record["gold_id"]] = record
    return [best[key] for key in sorted(best)]


def _changed_rows(records: list[dict], new_key: str) -> list[dict]:
    rows = [record for record in records if record.get("baseline") != record.get(new_key)]
    rows.sort(key=lambda record: (record["tag"], record["thread_id"]))
    return rows


def _gold_delta(records: list[dict], new_key: str) -> dict:
    """Counts against gold. A thread with no gold label is not in these."""
    unverifiable_to_decided = 0
    decided_to_different = 0
    newly_correct = 0
    newly_wrong = 0
    lost = 0
    for record in records:
        old = record.get("baseline")
        new = record.get(new_key)
        if old == "Unverifiable" and new in LABELS:
            unverifiable_to_decided += 1
        if old in LABELS and new != old:
            decided_to_different += 1
        gold = record.get("gold")
        if gold not in LABELS:
            continue
        was_correct = old in LABELS and old == gold
        now_correct = new in LABELS and new == gold
        was_wrong = old in LABELS and old != gold
        now_wrong = new in LABELS and new != gold
        if now_correct and not was_correct:
            newly_correct += 1
        if now_wrong and not was_wrong:
            newly_wrong += 1
        if was_correct and not now_correct:
            lost += 1
    return {
        "unverifiable_to_decided": unverifiable_to_decided,
        "decided_to_different": decided_to_different,
        "newly_correct": newly_correct,
        "newly_wrong": newly_wrong,
        "lost": lost,
    }


def _print_table(records: list[dict], new_key: str) -> None:
    print()
    print("| thread | claim | gold | old verdict | new verdict |")
    print("| --- | --- | --- | --- | --- |")
    rows = _changed_rows(records, new_key)
    if not rows:
        print("| — | — | — | — | — |")
        return
    for record in rows:
        thread = f"{record['tag']}:{record['thread_id']}"
        print(
            "| "
            + " | ".join(
                _cell(item)
                for item in (
                    thread,
                    record.get("claim") or "",
                    record.get("gold") or "—",
                    _show(record.get("baseline")),
                    _show(record.get(new_key)),
                )
            )
            + " |"
        )


def _print_summary(title: str, records: list[dict], new_key: str) -> None:
    delta = _gold_delta(records, new_key)
    print()
    print(title)
    print(
        f"Unverifiable to decided: {delta['unverifiable_to_decided']}. "
        f"Decided to a different verdict: {delta['decided_to_different']}."
    )
    print(
        f"Against gold: newly correct {delta['newly_correct']}, "
        f"newly wrong {delta['newly_wrong']}, "
        f"previously correct now lost {delta['lost']}."
    )


def _print_focus(records: list[dict], new_key: str) -> None:
    hits = [record for record in records if record.get("gold_id") == FOCUS]
    print()
    print(f"{FOCUS} ({len(hits)} thread(s))")
    if not hits:
        print("not in any stored checkpoint")
        return
    for record in hits:
        print(
            f"  {record['tag']}:{record['thread_id']} gold={record.get('gold')} "
            f"stored={_show(record.get('stored'))} "
            f"baseline={_show(record.get('baseline'))} "
            f"now={_show(record.get(new_key))}"
        )


def _print_tiers() -> None:
    import misinfo_agent.config as config
    from misinfo_agent.investigate import credibility_tier

    saved = config.TIER_FIXES
    config.TIER_FIXES = False
    print()
    print("Tier before TIER_FIXES (credibility_tier, flag off):")
    try:
        for name, url in TIER_SITES:
            print(f"  {name}: tier {credibility_tier(url)}  {url}")
    finally:
        config.TIER_FIXES = saved


def _blocked_rows() -> dict[str, dict]:
    """The published blocked card. The thread is the one with the same evidence."""
    path = ROOT / "data" / "eval" / "results_system_blocked.jsonl"
    found: dict[str, dict] = {}
    if not path.is_file():
        return found
    import json

    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            found[str(row.get("article_id") or "")] = row
    return found


def _evidence_ids(rows) -> set[str]:
    return {
        str(item.get("id"))
        for item in rows or []
        if isinstance(item, dict) and item.get("id")
    }


def _same_card(state: dict, row: dict) -> bool:
    if _norm(state.get("verdict")) != _norm(row.get("verdict")):
        return False
    if _evidence_ids(state.get("evidence")) != _evidence_ids(row.get("evidence")):
        return False
    try:
        return abs(float(state.get("confidence")) - float(row.get("confidence"))) <= 1e-6
    except (TypeError, ValueError):
        return False


def _canonical(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """One thread per scored claim.

    The 16 facts are the latest facts_runs thread for each id. The 50-claim
    set is the eval/runs thread that stored the published blocked card
    (same verdict, same confidence, same evidence ids). A later thread
    with the same label and different pages is a different run.
    """
    blocked = _blocked_rows()
    grouped: dict[str, list[dict]] = {}
    for record in records:
        if record.get("tag") != "eval/runs" or record.get("kind") != "50" or not record.get("gold_id"):
            continue
        grouped.setdefault(record["gold_id"], []).append(record)
    claims = []
    for gold_id in sorted(grouped):
        items = grouped[gold_id]
        row = blocked.get(gold_id) or {}
        matched = [item for item in items if _same_card(item["state"], row)]
        if not matched:
            # Same pages as the published card. A later assess write changes
            # the verdict and the confidence and leaves the evidence ids
            # alone, so the card is still this thread.
            published = _evidence_ids(row.get("evidence"))
            if published:
                matched = [
                    item for item in items
                    if _evidence_ids(item["state"].get("evidence")) == published
                ]
        if not matched:
            wanted = _norm(row.get("verdict"))
            matched = [item for item in items if _norm(item.get("stored")) == wanted]
        pool = matched or items
        claims.append(max(pool, key=lambda item: item["checkpoint_id"]))
    return claims, _latest(records, "eval/facts_runs", "16")


def _print_scores(records: list[dict], key: str) -> None:
    claims, facts = _canonical(records)
    print(_fmt_score("50-claim", _score(claims, key)))
    print(_fmt_score("16-fact", _score(facts, key)))
    both = _score(claims + facts, key)
    print(_fmt_score("combined", both))


def _baseline_report(records: list[dict]) -> None:
    mismatches = []
    status_mismatch = 0
    for record in records:
        stored_status = record["state"].get("atomic_status") or {}
        replay_status = (record.get("gated") or {}).get("atomic_status") or {}
        if stored_status != replay_status:
            status_mismatch += 1
            record["status_mismatch"] = True
        else:
            record["status_mismatch"] = False
        if _norm(record.get("stored")) != _norm(record.get("baseline")):
            mismatches.append(record)
    print()
    needs_assess = sum(1 for record in records if record.get("baseline") == "needs assess")
    print(
        f"BASELINE threads={len(records)} "
        f"verdict_mismatches={len(mismatches)} "
        f"atomic_status_mismatches={status_mismatch} "
        f"needs_assess={needs_assess}"
    )
    if not mismatches:
        print("Baseline reproduces every stored verdict.")
        return
    print("Stored verdict and the replayed current gate differ:")
    buckets: dict[tuple[str, str], int] = {}
    for record in mismatches:
        key = (_show(record.get("stored")), _show(record.get("baseline")))
        buckets[key] = buckets.get(key, 0) + 1
    for key in sorted(buckets, key=lambda item: (-buckets[item], item)):
        print(f"  {key[0]} -> {key[1]}: {buckets[key]}")
    mapping = [record for record in mismatches if not record["status_mismatch"]]
    print(
        f"Verdict mismatches with the same atomic_status (mapping): {len(mapping)}. "
        f"Verdict mismatches with a different atomic_status (gate): "
        f"{len(mismatches) - len(mapping)}."
    )
    shown = mismatches[:40]
    for record in shown:
        print(
            f"  {record['tag']}:{record['thread_id']} "
            f"stored={_show(record.get('stored'))} replay={_show(record.get('baseline'))} "
            f"status_changed={record['status_mismatch']} "
            f"gate={record['state'].get('gate')}->{(record.get('gated') or {}).get('gate')}"
        )
    if len(mismatches) > len(shown):
        print(f"  … {len(mismatches) - len(shown)} more")


def _run(flag_sets: list[tuple[str, set[str]]]) -> None:
    _tripwire()
    articles, facts = _load_gold()
    records = []
    for path in sorted((ROOT / "data").rglob("checkpoints.db")):
        loaded = _load_db(path)
        print(f"loaded {path.relative_to(ROOT)} threads={len(loaded)}", flush=True)
        records.extend(loaded)
    # The file defaults are the gate under test. Do not turn them off
    # for this pass: TIER_FIXES and G1_TABLE_EXT ship on.
    for record in records:
        label, gated = _judge(record["state"])
        gold, gold_id, kind = _gold_for(record["thread_id"], articles, facts)
        record["stored"] = _norm(record["state"].get("verdict"))
        record["baseline"] = _norm(label)
        record["gated"] = {
            "gate": gated.get("gate"),
            "atomic_status": dict(gated.get("atomic_status") or {}),
        }
        record["gold"] = gold
        record["gold_id"] = gold_id
        record["kind"] = kind
        record["claim"] = " ".join(str(record["state"].get("claim") or "").split())
    _baseline_report(records)
    print()
    print("Scores: published blocked card in eval/runs, and the latest facts_runs thread per fact.")
    _print_scores(records, "baseline")
    _print_focus(records, "baseline")
    _print_tiers()
    for title, names in flag_sets:
        print()
        print("=" * 72)
        print(title)
        saved = _apply(names)
        try:
            for record in records:
                label, _gated = _judge(record["state"])
                record["replay"] = _norm(label)
        finally:
            _restore(saved)
        _print_table(records, "replay")
        _print_summary("All stored threads", records, "replay")
        claims, facts_rows = _canonical(records)
        _print_summary("Canonical 50-claim + 16-fact", claims + facts_rows, "replay")
        _print_scores(records, "replay")
        _print_focus(records, "replay")
        delta = _gold_delta(claims + facts_rows, "replay")
        everywhere = _gold_delta(
            [record for record in records if record.get("gold") in LABELS],
            "replay",
        )
        keep = delta["lost"] == 0 and delta["newly_wrong"] == 0 and everywhere["lost"] == 0 and everywhere["newly_wrong"] == 0
        print(
            "Recommend: "
            + ("yes" if keep else "no")
            + " (zero previously correct lost and zero newly wrong, on the canonical set and on every other gold thread)."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay the gate on stored checkpoints.")
    parser.add_argument(
        "--flags",
        default="",
        help="Comma-separated calibration flags, or 'each' to run every flag alone and then all of them.",
    )
    args = parser.parse_args()
    asked = [part.strip() for part in args.flags.split(",") if part.strip()]
    flag_sets: list[tuple[str, set[str]]] = []
    if asked == ["each"]:
        for name in FLAGS:
            flag_sets.append((name, {name}))
        flag_sets.append(("ALL", set(FLAGS)))
    elif asked:
        unknown = [name for name in asked if name not in FLAGS and name != "ALL"]
        if unknown:
            raise SystemExit("unknown flag: " + ", ".join(unknown))
        if asked == ["ALL"]:
            flag_sets.append(("ALL", set(FLAGS)))
        else:
            flag_sets.append((", ".join(asked), set(asked)))
    _arm()
    try:
        _run(flag_sets)
    finally:
        if _SNAPSHOT is not None:
            _counters_unchanged()


if __name__ == "__main__":
    main()
