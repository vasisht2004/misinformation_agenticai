"""Rumour-family rules on a tiny synthetic set.

No archive file and no network. Close copies form one family, an outlier
stays unclustered, centroids are unit length, and a name that uses a
verdict word is rejected. The model is a fake, so a quota stop and a
bad name can be checked without Gemini.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]


def _load():
    # scripts/ is not a package. Loading the file must not read the
    # parquet and must not start UMAP: both live under main().
    name = "build_families"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "build_families.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


build = _load()


def _axis(dim: int, index: int) -> np.ndarray:
    vector = np.zeros(dim, dtype=np.float64)
    vector[index] = 1.0
    return vector


def test_columns_do_not_include_the_article_body():
    assert "content" not in build.COLUMNS
    assert "primary_claim" in build.COLUMNS
    assert "form" in build.COLUMNS


def test_close_copies_form_one_family_and_outlier_is_unclustered():
    # Identical rows, not a noisy cloud. A little Gaussian noise on 20
    # points makes excess-of-mass keep a core of 15 and call the fringe
    # noise, which is a different property from the one under test.
    # Copies are the clean case of "the same claim".
    dim = 16
    close = _axis(dim, 0)
    outlier = _axis(dim, 1)
    emb = np.vstack([close] * 20 + [outlier])
    labels = build.cluster_reduced(emb, 15, 5)
    assert set(labels[:20].tolist()) == {labels[0]}
    assert int(labels[0]) != -1
    assert int(labels[-1]) == -1
    centroids, family_ids, degenerate = build.family_centroids(emb, labels)
    assert degenerate == []
    assert -1 not in family_ids
    assert family_ids == [int(labels[0])]
    norms = np.linalg.norm(centroids, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)
    assert np.allclose(centroids[0], close, atol=1e-6)


def test_two_families_stay_apart():
    # allow_single_cluster must not glue separate blobs together.
    dim = 16
    emb = np.vstack([_axis(dim, 0)] * 20 + [_axis(dim, 1)] * 20 + [_axis(dim, 2)])
    labels = build.cluster_reduced(emb, 15, 5)
    assert int(labels[-1]) == -1
    assert len(set(labels[:20].tolist())) == 1
    assert len(set(labels[20:40].tolist())) == 1
    assert int(labels[0]) != int(labels[20])
    assert int(labels[0]) != -1


def test_member_cosine_skips_noise_and_threshold_is_the_tenth_percentile():
    dim = 4
    emb = np.vstack([_axis(dim, 0)] * 2 + [_axis(dim, 1)])
    labels = np.array([0, 0, -1], dtype=np.int32)
    centroids, family_ids, _ = build.family_centroids(emb, labels)
    texts = ["same claim", "same claim", "other"]
    examples, cosines = build.closest_and_cosines(emb, labels, centroids, family_ids, texts, 8)
    assert cosines.shape == (2,)
    assert np.allclose(cosines, 1.0)
    assert examples[0] == ["same claim"]
    values = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    assert build.match_threshold(values) == pytest.approx(
        float(np.percentile(values, 10, method="linear"))
    )


def test_keywords_prefer_the_family_over_a_shared_word():
    claims = ["rbi bans note viral"] * 12 + ["vaccine causes autism viral"] * 12
    labels = np.array([0] * 12 + [1] * 12, dtype=np.int32)
    keywords = build.family_keywords(claims, labels, top_k=3)
    assert set(keywords[0]) == {"rbi", "bans", "note"}
    assert "viral" not in keywords[0]
    assert set(keywords[1]) == {"vaccine", "causes", "autism"}


def test_retry_boundaries_and_which_run_is_kept():
    on_cap = {"pct_unclustered": 60.0, "largest_share": 0.10, "n_families": 4}
    assert build.needs_retry(on_cap) is False
    assert build.needs_retry({"pct_unclustered": 60.01, "largest_share": 0.05, "n_families": 4})
    assert build.needs_retry({"pct_unclustered": 10.0, "largest_share": 0.11, "n_families": 4})

    inside = {"pct_unclustered": 20.0, "largest_share": 0.05, "n_families": 10}
    outside = {"pct_unclustered": 10.0, "largest_share": 0.50, "n_families": 30}
    assert build.keep_which(outside, inside) == "retry"
    assert build.keep_which(inside, outside) == "primary"

    # Both outside. 80% noise scores 0.80. 40% noise plus a 40% family
    # scores 0.40 + 0.30 = 0.70, so the retry wins.
    noisy = {"pct_unclustered": 80.0, "largest_share": 0.02, "n_families": 3}
    blob = {"pct_unclustered": 40.0, "largest_share": 0.40, "n_families": 3}
    assert build.keep_which(noisy, blob) == "retry"

    tied_a = {"pct_unclustered": 70.0, "largest_share": 0.05, "n_families": 4}
    tied_b = {"pct_unclustered": 70.0, "largest_share": 0.05, "n_families": 9}
    assert build.keep_which(tied_a, tied_b) == "retry"
    assert build.keep_which(tied_b, tied_a) == "primary"


def test_comeback_order_and_seeded_sample():
    rows = [
        {"family_id": 2, "n_distinct_years": 3, "size": 10},
        {"family_id": 1, "n_distinct_years": 5, "size": 4},
        {"family_id": 3, "n_distinct_years": 5, "size": 9},
        {"family_id": 4, "n_distinct_years": 5, "size": 9},
    ]
    assert [row["family_id"] for row in build.rank_comeback(rows)] == [3, 4, 1, 2]
    ids = list(range(30))
    assert build.sample_families(ids, 20, 7) == build.sample_families(list(reversed(ids)), 20, 7)
    assert build.sample_families(ids, 20, 7) != build.sample_families(ids, 20, 8)
    assert len(build.sample_families(ids, 20, 7)) == 20


def test_missing_year_is_read_from_the_date():
    frame = pd.DataFrame(
        {
            "year": [2020, None],
            "date": ["2020-01-01", "2019-05-01"],
        }
    )
    years, info = build.resolved_years(frame)
    assert [int(value) for value in years.tolist()] == [2020, 2019]
    assert info["year_filled_from_date"] == 1
    assert info["year_still_missing"] == 0


def test_mode_tie_is_alphabetical():
    assert build.top_label(pd.Series(["b", "a", "b", "a", None])) == "a"


def test_verdict_words_are_rejected_and_a_clean_name_is_kept():
    with pytest.raises(ValidationError):
        build.FamilyName(name="This story is false")
    with pytest.raises(ValidationError):
        build.FamilyName(name="FAKE notice from the bank")
    with pytest.raises(ValidationError):
        build.FamilyName(name="A misleading chart of votes")
    with pytest.raises(ValidationError):
        build.FamilyName(name="The claim is true")
    with pytest.raises(ValidationError):
        build.FamilyName(name="Government hoax on rations")
    with pytest.raises(ValidationError):
        build.FamilyName(name="one two three four five six seven")
    kept = build.FamilyName(name='  "RBI withdraws the 500 note"  ')
    assert kept.name == "RBI withdraws the 500 note"
    # Whole word, not a substring. falsehood is not on the ban list.
    assert build.FamilyName(name="A falsehood about rations").name == "A falsehood about rations"


def test_prompt_lists_the_banned_words_and_the_placeholder():
    text = (ROOT / "misinfo_agent" / "prompts" / "family_name_v1.txt").read_text(encoding="utf-8")
    for word in ("false", "fake", "hoax", "misleading", "true"):
        assert word in text.split() or word in text
    assert "__EXAMPLES__" in text
    rendered = build.render_prompt(["one claim", "two claim"])
    assert "__EXAMPLES__" not in rendered
    assert "1. one claim" in rendered
    assert "2. two claim" in rendered


def _naming_rows():
    return [
        {
            "family_id": 1,
            "size": 30,
            "name": "rbi note",
            "name_source": "keywords",
            "examples": ["RBI will withdraw the 500 note"] * 8,
        },
        {
            "family_id": 2,
            "size": 20,
            "name": "vaccine schedule",
            "name_source": "keywords",
            "examples": ["The vaccine schedule changed"] * 8,
        },
    ]


def test_a_verdict_name_keeps_the_keyword_name(monkeypatch):
    import misinfo_agent.config as config
    import misinfo_agent.llm as llm

    monkeypatch.setattr(config, "LLM_CACHE", False)
    monkeypatch.setattr(llm.time, "sleep", lambda _seconds: None)
    llm.reset_usage()

    def fake(prompt, schema, images):
        return {"name": "This story is false"}

    llm.set_fake(fake)
    try:
        rows = _naming_rows()
        result = build.name_largest_families(rows, limit=100)
        assert rows[0]["name"] == "rbi note"
        assert rows[0]["name_source"] == "keywords"
        assert rows[1]["name"] == "vaccine schedule"
        assert result["named"] == 0
        assert result["quota_stopped"] is False
        assert result["failed_calls"] == 2
    finally:
        llm.clear_fake()
        llm.reset_usage()


def test_quota_stops_before_the_next_family(monkeypatch):
    import misinfo_agent.config as config
    import misinfo_agent.llm as llm

    monkeypatch.setattr(config, "LLM_CACHE", False)
    llm.reset_usage()
    calls = {"n": 0}

    def fake(prompt, schema, images):
        calls["n"] += 1
        raise llm.LLMQuotaError("family_name", "daily cap")

    llm.set_fake(fake)
    try:
        rows = _naming_rows()
        result = build.name_largest_families(rows, limit=100)
        assert calls["n"] == 1
        assert result["quota_stopped"] is True
        assert result["named"] == 0
        assert rows[0]["name_source"] == "keywords"
        assert rows[1]["name"] == "vaccine schedule"
    finally:
        llm.clear_fake()
        llm.reset_usage()


def test_a_clean_model_name_replaces_the_keyword_name(monkeypatch):
    import misinfo_agent.config as config
    import misinfo_agent.llm as llm

    monkeypatch.setattr(config, "LLM_CACHE", False)
    llm.reset_usage()

    def fake(prompt, schema, images):
        if "500" in prompt:
            return {"name": "RBI withdraws 500 note"}
        return {"name": "Vaccine schedule change"}

    llm.set_fake(fake)
    try:
        rows = _naming_rows()
        result = build.name_largest_families(rows, limit=100)
        assert rows[0]["name"] == "RBI withdraws 500 note"
        assert rows[0]["name_source"] == "gemini"
        assert rows[1]["name"] == "Vaccine schedule change"
        assert result["named"] == 2
        assert result["gemini_calls_used"] == 2
    finally:
        llm.clear_fake()
        llm.reset_usage()


def test_tightness_cutoff_puts_most_mixed_families_below():
    # Four mixed families are loose, one is accidentally tight, and one
    # single-story family is loose. The score should hide the four and
    # keep the fourteen, rather than raise the bar until the tight mixed
    # family also falls and the single-story ones fall with it.
    medians = {}
    for family_id, value in zip(build.AUDITED_NO, (0.50, 0.55, 0.60, 0.62, 0.95)):
        medians[family_id] = value
    for family_id in build.AUDITED_YES:
        medians[family_id] = 0.84
    medians[build.AUDITED_YES[0]] = 0.40
    cutoff, detail = build.choose_tightness_cutoff(medians)
    assert detail["no_below"] == 4
    assert detail["yes_above"] == 14
    assert detail["no_above_ids"] == [build.AUDITED_NO[-1]]
    assert detail["yes_below_ids"] == [build.AUDITED_YES[0]]
    for family_id in build.AUDITED_NO[:4]:
        assert medians[family_id] < cutoff
    for family_id in build.AUDITED_YES[1:]:
        assert medians[family_id] >= cutoff
