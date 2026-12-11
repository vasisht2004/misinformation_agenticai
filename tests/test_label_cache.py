"""Per-passage stance and repair labels, with no network.

The prompt cache keys the whole batch. These tests check the other
cache: one label per claim and passage, reused when the batch changes,
and still refused when the quote is not in the passage.
"""

import os
from pathlib import Path

import pytest

import misinfo_agent.config as config
from misinfo_agent.investigate import (
    Passage,
    _quote_in_passage,
    _repair_mismatches,
    apply_stance,
    judge_stance,
)
from misinfo_agent.llm import LLMError, call_structured, get_usage, reset_usage, set_fake


def _passage(passage_id, url, text, published="2024-03-01"):
    host = url.split("/")[2]
    return Passage(
        passage_id=passage_id,
        url=url,
        netloc=host,
        title="t",
        text=text,
        cos=0.8,
        published_date=published,
        fetched=True,
    )


def _repair_row(passage, reason, atomic="A1"):
    return {
        "passage": passage,
        "stance": "neutral",
        "quote": "",
        "reason": reason,
        "atomic_id": atomic,
    }


_CURE = "A review found garlic does not cure diabetes and the trials are thin."
_SMALL = "The effects are small and do not replace treatment for type 2 diabetes."
_NEW = "A later trial also found garlic does not cure diabetes."


def _stance_for(passage_id, quote, stance="refutes", atomic=None):
    row = {
        "passage_id": passage_id,
        "stance": stance,
        "quote": quote,
        "reason": "The page answers the claim",
    }
    if atomic is not None:
        row["atomic_id"] = atomic
    return row


def test_saved_repair_label_is_reused_with_no_gemini_call(monkeypatch):
    """A second repair of the same page does not ask Gemini again.

    Cache-only search mode must not turn this off. The label cache is
    about the model, not about Tavily.
    """
    monkeypatch.setenv("SEARCH_CACHE_ONLY", "1")
    page = _passage("P1", "https://www.who.int/news", _CURE)
    calls = []

    def fake(prompt, schema, images):
        calls.append(prompt)
        return {"judgements": [_stance_for("P1", "garlic does not cure diabetes")]}

    reset_usage()
    set_fake(fake)
    try:
        failed, note = _repair_mismatches(
            {"claim": "Garlic cures diabetes"},
            [_repair_row(page, "not a cure")],
        )
        assert failed == 0 and note == ""
        assert len(calls) == 1
        again = _passage("P7", "https://www.who.int/news", _CURE)
        row = _repair_row(again, "not a cure")

        def boom(prompt, schema, images):
            raise AssertionError("repair asked Gemini for a page it already labelled")

        set_fake(boom)
        failed, note = _repair_mismatches({"claim": "Garlic cures diabetes."}, [row])
    finally:
        set_fake(None)
    assert failed == 0 and note == ""
    assert row["stance"] == "refutes"
    assert row["repaired_from"] == "neutral"
    assert [item for item in get_usage() if item.get("purpose") == "stance_repair"]
    # The second call did not record another repair. One call, then the file.
    assert len([item for item in get_usage() if item.get("purpose") == "stance_repair"]) == 1


def test_changed_repair_batch_reuses_saved_labels_and_sends_only_the_new_page(monkeypatch, tmp_path):
    """A new neighbour is asked. The page already judged keeps its label.

    The prompt-cache file from the first batch is not rewritten. The
    label file is not stored under that directory.
    """
    monkeypatch.setattr(config, "LLM_CACHE", True)
    monkeypatch.setattr(config, "LLM_CACHE_DIR", tmp_path / "llm")
    monkeypatch.delenv("SEARCH_CACHE_ONLY", raising=False)
    first = _passage("P1", "https://www.who.int/news", _CURE)
    second = _passage("P2", "https://www.nih.gov/garlic", _SMALL)
    calls = []

    def fake(prompt, schema, images):
        calls.append(prompt)
        judgements = []
        if "P1" in prompt:
            judgements.append(_stance_for("P1", "garlic does not cure diabetes"))
        if "P2" in prompt:
            judgements.append(_stance_for("P2", "The effects are small"))
        if "P3" in prompt:
            # A different answer on purpose. It must not be applied to
            # the page that was already saved, because that page is not
            # in this prompt.
            judgements.append(_stance_for("P3", "garlic does not cure diabetes", stance="supports"))
        return {"judgements": judgements}

    reset_usage()
    set_fake(fake)
    try:
        rows = [
            _repair_row(first, "not a cure"),
            _repair_row(second, "only a small effect"),
        ]
        _repair_mismatches({"claim": "Garlic cures diabetes"}, rows)
        assert len(calls) == 1
        prompt_cache = list((tmp_path / "llm").glob("*.json"))
        assert len(prompt_cache) == 1
        original = prompt_cache[0].read_bytes()
        seen = _passage("P9", "https://www.who.int/news", _CURE)
        new = _passage("P3", "https://www.example.com/trial", _NEW)
        follow = [
            _repair_row(seen, "not a cure"),
            _repair_row(new, "does not"),
        ]
        _repair_mismatches({"claim": "Garlic cures diabetes"}, follow)
    finally:
        set_fake(None)
    assert len(calls) == 2
    # The saved page's window is not in the second prompt. The new page is.
    assert "trials are thin" not in calls[1]
    assert "passage_id: P9" not in calls[1]
    assert "later trial" in calls[1]
    assert "passage_id: P3" in calls[1]
    assert follow[0]["stance"] == "refutes"
    assert follow[1]["stance"] == "supports"
    assert prompt_cache[0].read_bytes() == original
    label_files = list((tmp_path / "label").rglob("*.json"))
    assert label_files
    llm_dir = str((tmp_path / "llm").resolve())
    assert all(llm_dir not in str(path.resolve()) for path in label_files)
    assert len(list((tmp_path / "llm").glob("*.json"))) == 2


def test_a_new_stance_passage_is_sent_and_a_saved_one_is_not(monkeypatch):
    """The first stance of a page is sticky, including when its id changes."""
    monkeypatch.setenv("SEARCH_CACHE_ONLY", "0")
    known = _passage("P1", "https://www.who.int/news", _CURE)
    other = _passage("P2", "https://www.nih.gov/garlic", _SMALL)
    calls = []

    def fake(prompt, schema, images):
        calls.append(prompt)
        judgements = []
        if "P1\n" in prompt:
            judgements.append(_stance_for("P1", "garlic does not cure diabetes"))
        if "P2\n" in prompt:
            judgements.append(_stance_for("P2", "The effects are small"))
        if "P4\n" in prompt:
            judgements.append(_stance_for("P4", "garlic does not cure diabetes", stance="supports"))
        return {"judgements": judgements}

    state = {"claim": "Garlic cures diabetes", "claim_date": "2026-11-18"}
    reset_usage()
    set_fake(fake)
    try:
        first = judge_stance(state, [known, other])
        labelled, failed = apply_stance("Garlic cures diabetes", [known, other], first.judgements)
        assert failed == 0
        assert [row["stance"] for row in labelled] == ["refutes", "refutes"]
        renumbered = _passage("P8", "https://www.who.int/news", _CURE)
        fresh = _passage("P4", "https://www.example.com/trial", _NEW)
        second = judge_stance(state, [renumbered, fresh])
        labelled, failed = apply_stance(
            "Garlic cures diabetes", [renumbered, fresh], second.judgements
        )
    finally:
        set_fake(None)
    assert len(calls) == 2
    assert "trials are thin" not in calls[1]
    assert "P8\n" not in calls[1]
    assert "later trial" in calls[1]
    assert "P4\n" in calls[1]
    assert failed == 0
    assert labelled[0]["stance"] == "refutes"
    assert labelled[0]["passage"].passage_id == "P8"
    assert labelled[1]["stance"] == "supports"
    same = _passage("P3", "https://www.who.int/news", _CURE)

    def boom(prompt, schema, images):
        raise AssertionError("stance asked Gemini for a page it already labelled")

    set_fake(boom)
    try:
        third = judge_stance(state, [same])
        labelled, _failed = apply_stance("Garlic cures diabetes", [same], third.judgements)
    finally:
        set_fake(None)
    assert labelled[0]["stance"] == "refutes"
    stance_calls = [row for row in get_usage() if row.get("purpose") == "stance"]
    assert len(stance_calls) == 2


def test_quote_must_still_be_in_the_passage_for_a_saved_label():
    """A stored refute whose quote is not on the page does not move the row.

    The file keeps what Gemini said. The rule that throws it out runs
    on the way back in, including the second time, when Gemini is not asked.
    """
    page = _passage("P1", "https://www.who.int/news", _CURE)
    calls = []

    def fake(prompt, schema, images):
        calls.append(schema.__name__)
        if schema.__name__ == "RepairBatch":
            return {"judgements": [_stance_for("P1", "this sentence was not on the page")]}
        return {"judgements": [_stance_for("P1", "this sentence was not on the page")]}

    state = {"claim": "Garlic cures diabetes", "claim_date": "2026-11-18"}
    set_fake(fake)
    try:
        batch = judge_stance(state, [page])
        labelled, failed = apply_stance("Garlic cures diabetes", [page], batch.judgements)
        repair = _repair_row(page, "not a cure")
        repair_failed, _note = _repair_mismatches(state, [repair])
        again = _passage("P2", "https://www.who.int/news", _CURE)
        def boom(prompt, schema, images):
            raise AssertionError("cached page was sent")

        set_fake(boom)
        batch = judge_stance(state, [again])
        labelled_again, failed_again = apply_stance("Garlic cures diabetes", [again], batch.judgements)
        repair_again = _repair_row(again, "not a cure")
        repair_failed_again, _note = _repair_mismatches(state, [repair_again])
    finally:
        set_fake(None)
    assert labelled[0]["stance"] == "neutral"
    assert labelled[0]["quote_unverified"] is True
    assert failed == 1
    assert repair["stance"] == "neutral"
    assert repair_failed == 1
    assert "repaired_from" not in repair
    assert labelled_again[0]["stance"] == "neutral"
    assert labelled_again[0]["quote_unverified"] is True
    assert failed_again == 1
    assert repair_again["stance"] == "neutral"
    assert repair_failed_again == 1
    assert calls == ["StanceBatch", "RepairBatch"]


def test_stance_and_repair_calls_use_temperature_zero(monkeypatch):
    import misinfo_agent.investigate as investigate

    seen = []

    def wrapped(prompt, schema, **kwargs):
        seen.append((kwargs.get("purpose"), kwargs.get("temperature")))
        return call_structured(prompt, schema, **kwargs)

    monkeypatch.setattr(investigate, "call_structured", wrapped)
    page = _passage("P1", "https://www.who.int/news", _CURE)
    set_fake(lambda prompt, schema, images: {"judgements": []})
    try:
        judge_stance({"claim": "Garlic cures diabetes", "claim_date": "2026-11-18"}, [page])
        _repair_mismatches(
            {"claim": "Garlic cures diabetes"},
            [_repair_row(page, "not a cure")],
        )
    finally:
        set_fake(None)
    assert seen == [("stance", 0.0), ("stance_repair", 0.0)]


def test_quote_match_allows_curly_quotes_spaces_and_a_trailing_ellipsis():
    passage = "A review found garlic does not cure diabetes and the trials are thin."
    assert _quote_in_passage("\u201cgarlic does not cure diabetes\u201d", passage)
    assert _quote_in_passage("garlic  does   not cure diabetes", passage)
    assert _quote_in_passage("garlic does not cure diabetes...", passage)
    assert _quote_in_passage("Garlic Does Not Cure Diabetes\u2026", passage)
    assert not _quote_in_passage("bananas cure diabetes", passage)


def test_api_error_never_becomes_a_stance_or_repair_label():
    """A 503 is not saved, and it does not move a row to refutes."""
    page = _passage("P1", "https://www.who.int/news", _CURE)
    state = {"claim": "Garlic cures diabetes", "claim_date": "2026-11-18"}
    label_dir = Path(os.environ["LABEL_CACHE_DIR"])

    def fake(prompt, schema, images):
        raise LLMError(schema.__name__, "503 UNAVAILABLE")

    set_fake(fake)
    try:
        with pytest.raises(LLMError):
            judge_stance(state, [page])
        row = _repair_row(page, "not a cure")
        _failed, note = _repair_mismatches(state, [row])
    finally:
        set_fake(None)
    assert row["stance"] == "neutral"
    assert "repaired_from" not in row
    assert "503" in note
    assert list(label_dir.rglob("*.json")) == []
