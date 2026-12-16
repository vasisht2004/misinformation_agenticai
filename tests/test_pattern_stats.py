"""Arithmetic for the fact-check pattern report.

The five-row frame is the specification: a non-fact-check is dropped,
a repeated flag counts once, flag order does not create a second
combination, and a blank year is read from the date. Nothing here calls
a model or opens a socket. The archive test runs only when the parquet
is on disk; data/ is not in git.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    # scripts/ is not a package. Loading the file must not read the parquet.
    name = "pattern_stats"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "pattern_stats.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


stats = _load()


def _row(**overrides):
    base = {
        "is_fact_check": True,
        "date": "2020-01-01",
        "year": 2020,
        "domain": "Health",
        "manipulation_type": "Fabricated",
        "red_flags": ["Fear or outrage", "Sensational style"],
        "purpose": "Political",
        "claim_source": "Social media user",
        "form": "Image",
        "verdict": "False",
    }
    base.update(overrides)
    return base


def _frame():
    # Five fact-checks and one article Prompt A said is not a fact-check.
    # The 2024 row has no year, so the date has to supply it. Its flag is
    # stored twice. The finance row stores the same two flags in the
    # other order, as an array, which is how the parquet column arrives.
    # 2015 is inside the other sections and outside the year window.
    return pd.DataFrame(
        [
            _row(),
            _row(
                date="2020-06-01",
                domain="Finance & scams",
                manipulation_type="Impersonation or fake notice",
                red_flags=np.array(["Sensational style", "Fear or outrage"], dtype=object),
                purpose="Scam or financial gain",
                claim_source="Anonymous forward",
                form="Video",
            ),
            _row(
                is_fact_check=False,
                date="2021-01-01",
                year=2021,
                red_flags=["Urgency"],
                form="Text",
                verdict="Misleading",
            ),
            _row(
                date="2016-01-01",
                year=2016,
                domain="Sports",
                manipulation_type="Out of context",
                red_flags=None,
                purpose="Unclear or engagement",
                claim_source="News outlet",
                form="Text",
                verdict="True",
            ),
            _row(
                date="2024-03-01",
                year=None,
                manipulation_type="Edited or doctored",
                red_flags=["Urgency", "Urgency"],
                form="Audio",
            ),
            _row(
                date="2015-01-01",
                year=2015,
                domain="Society & other",
                manipulation_type="Other",
                red_flags=["Emotional appeal"],
                purpose="Satire or entertainment",
                claim_source="Unknown",
                form="Unknown",
                verdict="Other",
            ),
        ]
    )


def _report():
    return stats.build_report(_frame())


def test_columns_are_the_allowlist_and_exclude_the_article():
    assert stats.COLUMNS == (
        "is_fact_check",
        "date",
        "year",
        "domain",
        "manipulation_type",
        "red_flags",
        "purpose",
        "claim_source",
        "form",
        "verdict",
    )
    assert "content" not in stats.COLUMNS


def test_script_does_not_call_a_model_or_search():
    text = (ROOT / "scripts" / "pattern_stats.py").read_text(encoding="utf-8")
    assert "misinfo_agent.llm" not in text
    assert "misinfo_agent.search" not in text
    assert "tavily" not in text.casefold()


def test_load_reads_only_the_allowlist(monkeypatch):
    captured = {}

    def fake_read(path, columns):
        captured["columns"] = tuple(columns)
        return pd.DataFrame({name: [] for name in columns})

    monkeypatch.setattr(stats.pd, "read_parquet", fake_read)
    frame = stats.load_claims(Path("data/raw/classified_v2.parquet"))
    assert captured["columns"] == stats.COLUMNS
    assert "content" not in captured["columns"]
    assert list(frame.columns) == list(stats.COLUMNS)


def test_load_refuses_the_article_body(monkeypatch):
    monkeypatch.setattr(stats, "COLUMNS", ("content", "domain"))
    with pytest.raises(RuntimeError):
        stats.load_claims(Path("unused.parquet"))


def test_fact_check_filter_and_shares():
    report = _report()
    # The 2021 row is not a fact-check, so its Urgency flag cannot count.
    assert report.n == 5
    domain = {row.label: row for row in report.shares[0].rows}
    assert domain["Health"].count == 2
    assert domain["Health"].percent == 40.0
    assert domain["Finance & scams"].count == 1
    assert domain["Sports"].count == 1
    assert domain["Society & other"].count == 1
    assert domain["Politics & elections"].count == 0
    assert sum(row.count for row in report.shares[0].rows) == report.n
    # Count order, then Prompt A order on a tie. Society is listed before
    # Finance in the domain list, and both have one claim.
    assert [row.label for row in report.shares[0].rows[:4]] == [
        "Health",
        "Society & other",
        "Finance & scams",
        "Sports",
    ]


def test_repeated_flag_counts_once_and_order_is_one_combination():
    report = _report()
    flags = {row.label: row for row in report.flags.rows}
    assert flags["Fear or outrage"].count == 2
    assert flags["Fear or outrage"].percent == 40.0
    assert flags["Sensational style"].count == 2
    assert flags["Urgency"].count == 1
    assert flags["Urgency"].percent == 20.0
    assert report.flags.average == pytest.approx(1.2)
    assert report.flags.none_count == 1
    assert report.flags.none_percent == 20.0
    # The two Fear + Sensational rows were stored in opposite orders.
    assert report.combinations.distinct == 3
    assert report.combinations.rows[0].flags == ("Fear or outrage", "Sensational style")
    assert report.combinations.rows[0].count == 2
    assert report.combinations.rows[0].percent == 40.0
    assert [item.label for item in report.combinations.rows[0].manipulation] == [
        "Fabricated",
        "Impersonation or fake notice",
    ]
    assert [row.flags for row in report.combinations.rows[1:]] == [
        ("Urgency",),
        ("Emotional appeal",),
    ]
    assert all(row.flags for row in report.combinations.rows)


def test_year_window_uses_the_date_when_the_year_is_blank():
    report = _report()
    trend = report.manipulation_by_year
    assert trend.years == tuple(range(2016, 2027))
    assert trend.outside == 1
    by_year = dict(zip(trend.years, trend.counts))
    assert by_year[2016] == 1
    assert by_year[2020] == 2
    assert by_year[2024] == 1
    assert 2015 not in by_year
    labels = [label for label, _ in trend.rows]
    # Other is only on the 2015 claim, so it is not a column in the window.
    assert "Other" not in labels
    manip = {label: cells for label, cells in trend.rows}
    assert manip["Fabricated"][trend.years.index(2020)] == 50.0
    assert manip["Out of context"][trend.years.index(2016)] == 100.0
    assert manip["Edited or doctored"][trend.years.index(2024)] == 100.0
    assert manip["Fabricated"][trend.years.index(2017)] is None
    form = {label: cells for label, cells in report.form_by_year.rows}
    assert [label for label, _ in report.form_by_year.rows[:3]] == ["Image", "Video", "Text"]
    assert form["Image"][trend.years.index(2020)] == 50.0
    assert form["Video"][trend.years.index(2020)] == 50.0
    assert form["Text"][trend.years.index(2016)] == 100.0
    assert form["Audio"][trend.years.index(2024)] == 100.0
    covered = sum(form[label][trend.years.index(2020)] for label in form)
    assert covered == pytest.approx(100.0)


def test_health_and_finance_do_not_overlap_the_rest():
    report = _report()
    groups = {group.name: group for group in report.groups}
    assert [group.name for group in report.groups] == [
        "Health",
        "Finance & scams",
        "Everything else",
    ]
    assert groups["Health"].count == 2
    assert groups["Finance & scams"].count == 1
    # Sports and the 2015 society claim are the rest. The year window
    # does not remove a claim from this comparison.
    assert groups["Everything else"].count == 2
    assert sum(group.count for group in report.groups) == report.n
    assert [row.label for row in groups["Health"].manipulation] == [
        "Edited or doctored",
        "Fabricated",
    ]
    assert [row.label for row in groups["Finance & scams"].manipulation] == [
        "Impersonation or fake notice",
    ]
    finance_flags = {row.label: row.percent for row in groups["Finance & scams"].flags}
    assert finance_flags["Fear or outrage"] == 100.0
    assert finance_flags["Sensational style"] == 100.0
    assert [row.label for row in groups["Everything else"].manipulation] == [
        "Out of context",
        "Other",
    ]


def test_blank_domain_is_kept_and_lands_in_everything_else():
    frame = pd.DataFrame([_row(domain=None, red_flags=[])])
    report = stats.build_report(frame)
    domain = {row.label: row.count for row in report.shares[0].rows}
    assert domain["(blank)"] == 1
    assert report.groups[2].name == "Everything else"
    assert report.groups[2].count == 1
    assert report.groups[0].count == 0


def test_string_true_is_a_fact_check():
    frame = pd.DataFrame([_row(is_fact_check=" true "), _row(is_fact_check=None)])
    assert stats.build_report(frame).n == 1


def test_tie_at_the_cutoff_is_kept():
    tied = [stats.Share(f"t{index}", 5, 0.0) for index in range(6)]
    tied.append(stats.Share("smaller", 1, 0.0))
    assert len(stats._head(tied, 5)) == 6
    strict = [stats.Share(letter, count, 0.0) for letter, count in zip("abcdef", range(10, 4, -1))]
    assert [row.label for row in stats._head(strict, 5)] == list("abcde")


def test_markdown_leads_with_the_unvalidated_warning():
    text = stats.render(_frame())
    warning_at = text.index(stats.LABEL_WARNING)
    assert warning_at < text.index("## 1. Share of claims")
    assert "not yet human-validated" in text
    assert "Gemini-made (Prompt A)" in text
    assert "The article text (`content`) was not read." in text
    assert "No model was called and no web search was run." in text
    assert "weak columns" in text
    assert "| 2015 |" not in text
    assert "| 2016 |" in text
    assert "1 fact-check falls outside 2016–2026." in text


def test_empty_frame_still_states_the_warning():
    empty = pd.DataFrame({name: [] for name in stats.COLUMNS})
    text = stats.render(empty)
    assert stats.LABEL_WARNING in text
    assert "No fact-check rows" in text


@pytest.mark.skipif(
    not stats.config.CLASSIFIED_PATH.is_file(),
    reason="classified_v2.parquet is not in this checkout",
)
def test_archive_fact_checks_only():
    # The architecture's fact-check count. A filter that kept the other
    # articles, or a read that pulled the wrong file, fails here.
    report = stats.build_report(stats.load_claims(stats.config.CLASSIFIED_PATH))
    assert report.n == 52099
    assert sum(row.count for row in report.shares[0].rows) == report.n
    assert report.manipulation_by_year.outside == 0
    assert sum(report.manipulation_by_year.counts) == report.n
    assert report.manipulation_by_year.years == tuple(range(2016, 2027))
    groups = {group.name: group for group in report.groups}
    assert groups["Health"].count + groups["Finance & scams"].count + groups["Everything else"].count == report.n
    assert groups["Health"].count > 0
    assert groups["Finance & scams"].count > 0
    # Opposite list orders of the same two flags are one combination.
    # On this file that pair is larger than Sensational style alone.
    assert [row.flags for row in report.combinations.rows[:3]] == [
        ("Fear or outrage", "Sensational style"),
        ("Sensational style",),
        ("Fear or outrage",),
    ]
    manip_total = sum(item.percent for item in report.combinations.rows[0].manipulation)
    assert manip_total == pytest.approx(100.0)
    form = report.form_by_year
    busiest = max(range(len(form.counts)), key=lambda index: form.counts[index])
    assert sum(cells[busiest] for _, cells in form.rows) == pytest.approx(100.0)
    text = stats.render_report(report)
    assert text.index(stats.LABEL_WARNING) < text.index("## 1.")
    assert "52,099" in text
