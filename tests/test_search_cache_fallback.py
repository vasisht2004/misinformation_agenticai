"""Older search files are read. They are not written again.

A refute file from before the claim's period was stripped, and an
official file from before the national hosts were added, must answer
today's lookup. Today's own key still wins. Nothing is stored under
the old spelling.
"""

from __future__ import annotations

import json
import logging

import pytest

import misinfo_agent.config as config
import misinfo_agent.search as search
from misinfo_agent.investigate import _official_domains


def _hit(url: str) -> dict:
    return {"url": url, "title": "t", "content": "c", "score": 0.5}


def _plant(query: str, include: list[str], url: str) -> None:
    """One cache file, hashed the way an old run wrote it."""
    path = search._cache_path(query, 5, include, [], "basic", None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"hits": [_hit(url)]}, ensure_ascii=False),
        encoding="utf-8",
    )


def _names() -> set[str]:
    root = config.SEARCH_CACHE_DIR
    if not root.is_dir():
        return set()
    return {path.name for path in root.iterdir()}


@pytest.fixture
def cache(monkeypatch):
    monkeypatch.setattr(config, "SEARCH_CACHE", True)
    monkeypatch.setattr(config, "BLOCK_FACTCHECK_SITES", False)
    monkeypatch.setenv("SEARCH_CACHE_ONLY", "1")

    def _refuse(*args, **kwargs):
        raise RuntimeError("Tavily was called")

    monkeypatch.setattr(search, "_real", _refuse)
    return config.SEARCH_CACHE_DIR


def test_refute_period_before_suffix_is_found(cache, caplog):
    today = (
        "Drinking raw garlic juice every morning cures Type 2 diabetes "
        "in 30 days fake OR false OR hoax OR misleading"
    )
    saved = (
        "Drinking raw garlic juice every morning cures Type 2 diabetes "
        "in 30 days. fake OR false OR hoax OR misleading"
    )
    _plant(saved, [], "https://example.com/old-refute")
    before = _names()
    caplog.set_level(logging.DEBUG, logger="misinfo_agent.search")
    hits = search.search(today, purpose="investigate_refute")
    assert [hit.url for hit in hits] == ["https://example.com/old-refute"]
    assert "search cache fallback refute-period" in caplog.text
    assert _names() == before


def test_refute_final_period_on_the_old_line_is_found(cache):
    # The reader already tries a period at the very end. That form of
    # the period-before-suffix line has to be tried too.
    today = (
        "Turkey issued an ultimatum fake OR false OR hoax OR misleading"
    )
    saved = (
        "Turkey issued an ultimatum. fake OR false OR hoax OR misleading."
    )
    _plant(saved, [], "https://example.com/old-refute-dot")
    hits = search.search(today, purpose="investigate_refute")
    assert [hit.url for hit in hits] == ["https://example.com/old-refute-dot"]


def test_official_topic_list_is_found(cache, caplog):
    query = "Kerala nine Kerala High Court POCSO Act Farman protected arrest ruling marriage"
    own = search._domain_list(config.OFFICIAL_DOMAINS["Crime & law"])
    # mha.gov.in is on the national list and on Crime's own list. The
    # old file keeps it. The census host is only on the longer list.
    assert "mha.gov.in" in own
    assert "censusindia.gov.in" not in own
    _plant(query, own, "https://example.com/old-official")
    before = _names()
    caplog.set_level(logging.DEBUG, logger="misinfo_agent.search")
    hits = search.search(
        query,
        purpose="investigate_official",
        include_domains=_official_domains("Crime & law"),
    )
    assert [hit.url for hit in hits] == ["https://example.com/old-official"]
    assert "search cache fallback official-sites" in caplog.text
    assert _names() == before


def test_exact_key_wins_over_fallbacks(cache, caplog):
    today = (
        "A claim about garlic fake OR false OR hoax OR misleading"
    )
    saved = (
        "A claim about garlic. fake OR false OR hoax OR misleading"
    )
    _plant(saved, [], "https://example.com/fallback")
    _plant(today.lower(), [], "https://example.com/exact")
    before = _names()
    caplog.set_level(logging.DEBUG, logger="misinfo_agent.search")
    hits = search.search(today, purpose="investigate_refute")
    assert [hit.url for hit in hits] == ["https://example.com/exact"]
    assert "search cache fallback" not in caplog.text
    assert _names() == before


def test_official_exact_key_wins_over_the_short_list(cache):
    query = "30 days Drinking garlic morning diabetes"
    own = search._domain_list(config.OFFICIAL_DOMAINS["Health"])
    long = search._domain_list(_official_domains("Health"))
    _plant(query, own, "https://example.com/short")
    _plant(query.lower(), long, "https://example.com/long")
    hits = search.search(
        query,
        purpose="investigate_official",
        include_domains=_official_domains("Health"),
    )
    assert [hit.url for hit in hits] == ["https://example.com/long"]
