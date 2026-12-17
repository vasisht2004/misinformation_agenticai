"""The example buttons replay a stored run. They do not rebuild the assess key.

The RBI cache miss was not a reshuffle of the evidence. The nine rows
were the same pages in the same order. The assess prompt's claim date
moved from 2026-12-17 to 2026-12-18, and that one line is part of the
cache key. These tests pin that fact and the replay reader.
"""

import sqlite3
from pathlib import Path

import pytest
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from app.demo_replay import ReplayError, load_pinned_run
from app.examples import LINK, PHOTO, TEXT
from misinfo_agent.assess import _prompt
from misinfo_agent.llm import _cache_path, _model_name
from misinfo_agent.assess import _Draft


def _rbi_state(claim_date: str) -> dict:
    return {
        "claim": "The Reserve Bank of India was established in 1935.",
        "claim_date": claim_date,
        "match_type": "none",
        "atomic_status": {"A1": "supported"},
        "atomic_claims": [{
            "id": "A1",
            "text": "The Reserve Bank of India was established in 1935.",
            "core": True,
            "checkable": True,
        }],
    }


def _rbi_rows() -> list[dict]:
    return [{
        "id": "E1",
        "atomic_id": "A1",
        "netloc": "rbi.org.in",
        "tier": 1,
        "stance": "supports",
        "published_date": None,
        "quote": "The Reserve Bank of India was established in 1935.",
    }]


def test_claim_date_changes_the_assess_key_when_the_rows_do_not(monkeypatch):
    # The suite turns the cache off so a test cannot replay a stale answer.
    # The key function is what the demo depends on, so this test turns it
    # back on and does not write a file.
    monkeypatch.setattr("misinfo_agent.llm.config.LLM_CACHE", True)
    rows = _rbi_rows()
    earlier = _prompt(_rbi_state("2026-12-17"), rows)
    later = _prompt(_rbi_state("2026-12-18"), rows)
    # The evidence block is the rows. A new day must not pretend the
    # pages changed.
    assert earlier.split("ATOMIC CLAIMS", 1)[1] == later.split("ATOMIC CLAIMS", 1)[1]
    assert "2026-12-17" in earlier and "2026-12-18" in later
    assert earlier != later
    left = _cache_path(_model_name(), "assess_v2", earlier, _Draft, None)
    right = _cache_path(_model_name(), "assess_v2", later, _Draft, None)
    assert left.name != right.name


def test_every_example_pins_a_stored_run():
    seen = set()
    for example in (*TEXT, *LINK, *PHOTO):
        ident = str(example.get("thread_id") or "").strip()
        assert ident, example["title"]
        assert ident not in seen
        seen.add(ident)
        assert example.get("expected")


def _write_checkpoint(path: Path, thread_id: str, values: dict) -> None:
    serde = JsonPlusSerializer()
    stored_type, blob = serde.dumps_typed({"channel_values": values})
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE checkpoints (
                thread_id TEXT,
                checkpoint_ns TEXT,
                checkpoint_id TEXT,
                parent_checkpoint_id TEXT,
                type TEXT,
                checkpoint BLOB,
                metadata BLOB
            )
            """
        )
        conn.execute(
            """
            INSERT INTO checkpoints
                (thread_id, checkpoint_ns, checkpoint_id, type, checkpoint)
            VALUES (?, '', '1', ?, ?)
            """,
            (thread_id, stored_type, blob),
        )


def test_replay_reads_the_stored_verdict_and_not_a_new_one(tmp_path):
    path = tmp_path / "checkpoints.db"
    _write_checkpoint(path, "thread-a", {
        "claim": "A stored claim",
        "verdict": "False",
        "text": "A stored claim",
        "route": "investigate",
        "match_type": "none",
        "evidence": [{"id": "E1", "url": "https://rbi.org.in/x", "stance": "refutes", "tier": 1}],
        "gate": "sufficient",
        "result": {"verdict": "False", "claim": "A stored claim"},
        "audit": {"run_id": "thread-a"},
    })
    loaded = load_pinned_run("thread-a", path)
    assert loaded["result"]["verdict"] == "False"
    assert loaded["state"]["verdict"] == "False"
    assert [name for name, _elapsed in loaded["ran"]][:4] == [
        "ingest", "extract", "prior_match", "investigate",
    ]
    with pytest.raises(ReplayError):
        load_pinned_run("missing", path)


def test_typed_claim_still_starts_a_pipeline_job():
    """Check claim is a real run. The example button is the only replay."""
    from streamlit.testing.v1 import AppTest

    script = """
import streamlit as st
from app import streamlit_app as app

def capture(job):
    st.session_state["captured"] = dict(job)

app._start_job = capture
st.session_state["claim_text"] = "A typed claim"
app._init_state()
app._submit_check("Text", None)
"""
    at = AppTest.from_string(script).run()
    assert not at.exception
    job = at.session_state["captured"]
    assert job["action"] == "check"
    assert job["text"] == "A typed claim"
    assert "thread_id" not in job


def test_pinned_examples_still_hold_their_verdict():
    """The ten buttons point at runs that are still on this machine.

    A checkout without data/checkpoints.db cannot replay. The reader
    test above covers that code. This one checks the pins themselves.
    """
    root = Path(__file__).resolve().parents[1]
    path = root / "data" / "checkpoints.db"
    if not path.is_file():
        pytest.skip("checkpoints.db is not on this machine")
    for example in (*TEXT, *LINK, *PHOTO):
        loaded = load_pinned_run(example["thread_id"], path)
        assert loaded["result"]["verdict"] == example["expected"]
        assert loaded["state"]["verdict"] == example["expected"]
