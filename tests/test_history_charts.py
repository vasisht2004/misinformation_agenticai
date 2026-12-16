"""History charts must not count an assess API failure as Unverifiable.

The failure is stored as Unverifiable, with one fixed sentence in
gate_reasons. The test writes that sentence into a checkpoint and does
not run the pipeline. Both charts read the same relabeled rows.
"""

import sqlite3

import pandas as pd
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from misinfo_agent.assess import ASSESS_API_FAILURE


def _checkpoint(reasons: list[str]) -> tuple[str, bytes]:
    serde = JsonPlusSerializer()
    return serde.dumps_typed({"channel_values": {"gate_reasons": list(reasons), "verdict": "Unverifiable"}})


def _write(path, rows: list[tuple[str, str, list[str]]]) -> None:
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE checkpoints (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                type TEXT,
                checkpoint BLOB
            )
            """
        )
        for thread_id, checkpoint_id, reasons in rows:
            stored_type, blob = _checkpoint(reasons)
            conn.execute(
                "INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, type, checkpoint) VALUES (?, '', ?, ?, ?)",
                (thread_id, checkpoint_id, stored_type, blob),
            )


def _chart_rows(chart) -> pd.DataFrame:
    data = chart.data
    if isinstance(data, pd.DataFrame):
        return data
    return pd.DataFrame(data)


def test_withheld_assess_error_is_not_counted_as_unverifiable(tmp_path, monkeypatch):
    from app import streamlit_app as app

    path = tmp_path / "checkpoints.db"
    # The earlier blob is a real thin-table Unverifiable. The later one
    # is the failure. Reading the first checkpoint would put the outage
    # back in the Unverifiable bucket.
    _write(path, [
        ("normal-run", "1", ["No two independent credible sources were found."]),
        ("withheld-run", "1", ["No two independent credible sources were found."]),
        ("withheld-run", "2", ["A1 had no draft.", ASSESS_API_FAILURE]),
    ])
    frame = pd.DataFrame([
        {
            "Time": "2026-12-01T00:00:00+00:00",
            "Claim": "A claim the sources did not settle",
            "Verdict": "Unverifiable",
            "Priority": "",
            "run_id": "normal-run",
        },
        {
            "Time": "2026-12-02T00:00:00+00:00",
            "Claim": "A claim whose assess call failed",
            "Verdict": "Unverifiable",
            "Priority": "",
            "run_id": "withheld-run",
        },
    ])
    drawn = []
    monkeypatch.setattr(app.st, "altair_chart", lambda chart, **kwargs: drawn.append(chart))
    monkeypatch.setattr(app.st, "caption", lambda *args, **kwargs: None)
    app._history_charts(frame, checkpoint_path=path)

    # The table keeps the stored label. Only the charts move the failure.
    assert list(frame["Verdict"]) == ["Unverifiable", "Unverifiable"]
    titles = [chart.title for chart in drawn]
    assert "Verdicts over time" in titles
    assert "Verdict mix" in titles
    for chart in drawn:
        rows = _chart_rows(chart)
        buckets = dict(zip(rows["run_id"], rows["Verdict"]))
        assert buckets["normal-run"] == "Unverifiable"
        assert buckets["withheld-run"] == "Withheld (error)"
        assert buckets["normal-run"] != buckets["withheld-run"]
        counts = rows["Verdict"].value_counts()
        assert int(counts["Unverifiable"]) == 1
        assert int(counts["Withheld (error)"]) == 1
    # Both charts take this scale. The failure bucket is the grey one.
    grey = app._VERDICT_COLORS[app._VERDICT_RANGE.index("Withheld (error)")]
    assert grey == "#9AA0A6"
    assert grey != app._VERDICT_COLORS[app._VERDICT_RANGE.index("Unverifiable")]
