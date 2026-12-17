"""Replay one stored demo run. The example buttons do not call the pipeline.

The assess prompt includes the claim date. For the RBI example the
evidence rows of the 18 Dec cache-only run were the same nine pages, in
the same order, as the run whose assess answer is cached. Only the date
line changed, from 2026-12-17 to 2026-12-18, so the cache key changed
and the verdict was withheld. Sorting the rows would not have kept that
key. The button therefore shows the thread that already has the verdict.

A claim typed into the box does not come through here.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import misinfo_agent.config as config
from app.pipeline_stream import _nodes_present


class ReplayError(RuntimeError):
    """The pinned thread is not in the checkpoint file."""


def load_pinned_run(thread_id: str, checkpoint_path: Path | str | None = None) -> dict:
    """The finished state of one stored run. No graph, no search, no model.

    The read is read-only. Compiling the graph would open the checkpoint
    writable, and a demo click must not take that lock or start a node.
    """
    ident = str(thread_id or "").strip()
    if not ident:
        raise ReplayError("This example has no stored run.")
    path = Path(checkpoint_path) if checkpoint_path else config.DATA_DIR / "checkpoints.db"
    if not path.is_file():
        raise ReplayError("No stored runs are on this machine.")
    payload = _latest_checkpoint(path, ident)
    values = payload.get("channel_values") if isinstance(payload, dict) else None
    if not isinstance(values, dict) or not values:
        raise ReplayError("That stored run has no finished state.")
    state = dict(values)
    result = state.get("result") if isinstance(state.get("result"), dict) else {}
    # Elapsed seconds are not stored per node. None is unfinished-clock,
    # which the row already treats as "done, no measurement".
    ran = [(name, None) for name in _nodes_present(state, {"status": "done"})]
    return {
        "thread_id": ident,
        "status": "done",
        "state": state,
        "result": result,
        "ran": ran,
    }


def _latest_checkpoint(path: Path, thread_id: str) -> dict:
    """The last root checkpoint for this thread. An older step is mid-run."""
    try:
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    except Exception as exc:
        raise ReplayError("The checkpoint reader is not installed.") from exc
    uri = f"file:{path}?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True, timeout=1) as conn:
            row = conn.execute(
                """
                SELECT type, checkpoint
                FROM checkpoints
                WHERE thread_id = ? AND checkpoint_ns = ''
                ORDER BY checkpoint_id DESC
                LIMIT 1
                """,
                (thread_id,),
            ).fetchone()
    except sqlite3.Error as exc:
        raise ReplayError("The stored run could not be read.") from exc
    if row is None or row[1] is None:
        raise ReplayError("That stored run is not on this machine.")
    try:
        loaded = JsonPlusSerializer().loads_typed((row[0] or "msgpack", bytes(row[1])))
    except Exception as exc:
        raise ReplayError("That stored run could not be read.") from exc
    if not isinstance(loaded, dict):
        raise ReplayError("That stored run could not be read.")
    return loaded
