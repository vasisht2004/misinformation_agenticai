"""Shares and trends in the fact-check labels.

The archive was labelled by Gemini with Prompt A. Those labels are not
human-validated, so the markdown says that before any number. This
script does not call a model and does not search the web. It reads
label columns only. The article body (`content`) is not requested:
the pattern is in the labels, and the body is large and unused.

Usage:
    python scripts/pattern_stats.py
"""

from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

import misinfo_agent.config as config  # noqa: E402

# The only columns this report is allowed to touch. `verdict` is on the
# list because this pass is allowed to see it; none of the five questions
# is a verdict split, so it is loaded and not tabulated. `content` is
# absent on purpose. A later edit that adds it fails closed in load_claims.
COLUMNS = (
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

# Prompt A order, from misinfo_agent/prompts/prompt_v4a.txt. These tuples
# are an order and a closed set, not a filter: a value that is not in the
# list is still counted and shown after the known labels. Dropping it
# would hide a label the prompt was not supposed to emit. Domain and the
# red-flag list live in config, so this report cannot drift from the
# lists the rest of the pipeline already uses.
MANIPULATION_TYPES = (
    "Out of context",
    "Edited or doctored",
    "Fabricated",
    "AI-generated",
    "Misattributed quote",
    "Impersonation or fake notice",
    "Misleading statistic",
    "Pseudo-science",
    "Satire taken as real",
    "Other",
)
PURPOSES = (
    "Political",
    "Communal or divisive",
    "Scam or financial gain",
    "Commercial promotion",
    "Health fear or false remedy",
    "Satire or entertainment",
    "Unclear or engagement",
)
CLAIM_SOURCES = (
    "Anonymous forward",
    "Social media user",
    "Politician or party",
    "Influencer or celebrity",
    "News outlet",
    "Fake official notice",
    "Unknown",
)
# Image, video, and text are the comparison the trend asks for, so they
# lead. Audio and Unknown stay, because a year that hid them would no
# longer add to 100 and the three named forms would look like the whole.
FORMS = ("Image", "Video", "Text", "Audio", "Unknown")

# The archive runs from 2016 through 11 Oct 2026. Every year in the
# window is a column, including a year with no rows, so a gap is visible
# instead of looking like the series jumped.
YEAR_MIN = 2016
YEAR_MAX = 2026
YEARS = tuple(range(YEAR_MIN, YEAR_MAX + 1))
YEAR_SET = set(YEARS)

# The question asks for the five most common flag combinations. The same
# cutoff is "top" in the Health / Finance comparison, so the word is a
# number rather than a judgement. A tie with that fifth count is kept.
TOP_N = 5

GROUP_HEALTH = "Health"
GROUP_FINANCE = "Finance & scams"
GROUP_REST = "Everything else"
GROUPS = (GROUP_HEALTH, GROUP_FINANCE, GROUP_REST)

# Exact sentence required at the top of the markdown. The labels are not
# a ground truth a later box should train on.
LABEL_WARNING = (
    "Labels are Gemini-made (Prompt A) and not yet human-validated."
)

OUTPUT_PATH = config.ROOT / "docs" / "pattern_stats.md"


@dataclass(frozen=True)
class Share:
    label: str
    count: int
    percent: float


@dataclass(frozen=True)
class ShareTable:
    title: str
    rows: tuple[Share, ...]


@dataclass(frozen=True)
class FlagSummary:
    rows: tuple[Share, ...]
    average: float
    none_count: int
    none_percent: float


@dataclass(frozen=True)
class YearTrend:
    years: tuple[int, ...]
    counts: tuple[int, ...]
    outside: int
    rows: tuple[tuple[str, tuple[float | None, ...]], ...]


@dataclass(frozen=True)
class ComboManip:
    label: str
    count: int
    percent: float


@dataclass(frozen=True)
class Combination:
    flags: tuple[str, ...]
    count: int
    percent: float
    manipulation: tuple[ComboManip, ...]


@dataclass(frozen=True)
class Combinations:
    distinct: int
    rows: tuple[Combination, ...]


@dataclass(frozen=True)
class GroupProfile:
    name: str
    count: int
    percent: float
    manipulation: tuple[Share, ...]
    flags: tuple[Share, ...]


@dataclass(frozen=True)
class Report:
    n: int
    shares: tuple[ShareTable, ...]
    flags: FlagSummary
    manipulation_by_year: YearTrend
    form_by_year: YearTrend
    combinations: Combinations
    groups: tuple[GroupProfile, ...]


def _is_fact_check(value) -> bool:
    """True only for a real yes.

    A missing value is not a fact-check. The archive stores a boolean.
    A string is accepted so a file that says "true" is not dropped, and
    so the word "false" is not kept merely because it is non-empty.
    """
    if isinstance(value, str):
        return value.strip().casefold() == "true"
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return bool(value)
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        return False
    return False


def _label(value) -> str:
    """One display string. A blank stays in the denominator.

    Dropping a missing label would make every share look as if it covered
    the whole set. "(blank)" is how a missing domain, form, or source
    remains visible. A numpy array must not be passed here: pd.isna on an
    array is an array, and its truth value is an error.
    """
    if value is None or isinstance(value, bool):
        return "(blank)"
    try:
        if pd.isna(value):
            return "(blank)"
    except (TypeError, ValueError):
        return "(blank)"
    text = str(value).strip()
    return text if text else "(blank)"


def _as_int(value) -> int | None:
    """A year, or None when the cell is empty or not integral.

    Bool is rejected first because bool is a subclass of int and True
    would otherwise become the year 1. A fractional float is rejected so
    2020.5 is not silently truncated into a trend column.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or not number.is_integer():  # NaN, or 2020.5
        return None
    return int(number)


def _trend_year(year, date) -> int | None:
    """Prefer the archive's year. Use the date only when the year is blank.

    The date column is an ISO string in this file. Only a leading
    four-digit year is accepted, which is also how an ISO timestamp
    begins. A written month is left out of the trend rather than guessed.
    """
    number = _as_int(year)
    if number is not None:
        return number
    if date is None:
        return None
    try:
        if isinstance(date, float) and pd.isna(date):
            return None
    except (TypeError, ValueError):
        return None
    text = str(date).strip()
    if len(text) >= 4 and text[:4].isdigit():
        return int(text[:4])
    return None


def _flag_sort_key(flag: str) -> tuple:
    """Prompt A order, then any unexpected flag alphabetically.

    The stored list order is not a ranking. Two articles can list the
    same two signs in opposite orders, and those must be one combination.
    """
    try:
        return (0, config.RED_FLAGS.index(flag), "")
    except ValueError:
        return (1, 0, flag)


def flag_tuple(value) -> tuple[str, ...]:
    """The distinct flags on one claim, in Prompt A order.

    An empty list, a missing cell, and a flag repeated in the same list
    are not several signs. Five claims list Sensational style twice; a
    repeated string is one warning sign. Order is normalised here so
    later counting can use the tuple as a key.
    """
    if value is None or isinstance(value, (bool, float, int)):
        return ()
    if isinstance(value, str):
        text = value.strip()
        return (text,) if text else ()
    try:
        if pd.isna(value):
            return ()
    except (TypeError, ValueError):
        # An array has no single missing-ness. It is a list of flags.
        pass
    try:
        items = list(value)
    except TypeError:
        return ()
    seen: list[str] = []
    for item in items:
        if item is None or isinstance(item, (bool, float)):
            continue
        text = str(item).strip()
        if text and text not in seen:
            seen.append(text)
    return tuple(sorted(seen, key=_flag_sort_key))


def _catalog_rank(label: str, catalog: tuple[str, ...]) -> int:
    try:
        return catalog.index(label)
    except ValueError:
        return len(catalog)


def _percent(count: int, total: int) -> float:
    if total == 0:
        return 0.0
    return 100.0 * count / total


def _sorted_shares(
    counts: Counter,
    total: int,
    catalog: tuple[str, ...],
    include_zeros: bool,
) -> tuple[Share, ...]:
    """Count descending. A tie follows the Prompt A list, then the label.

    Known labels are included at zero when include_zeros is set, so an
    allowed label that never occurs is visible. An unknown label is
    appended, never dropped.
    """
    names = list(catalog)
    for name in sorted(counts):
        if name not in names:
            names.append(name)
    rows = []
    for name in names:
        count = int(counts[name])
        if count == 0 and not include_zeros:
            continue
        rows.append(Share(name, count, _percent(count, total)))
    rows.sort(key=lambda row: (-row.count, _catalog_rank(row.label, catalog), row.label))
    return tuple(rows)


def _head(rows: tuple[Share, ...] | list[Share], n: int) -> tuple[Share, ...]:
    """The n largest positive counts, keeping a tie with the last place.

    The rows must already be in count order. A cutoff that broke ties by
    name would hide a label that is exactly as common as the one that
    made the list. Zero rows are not a "top" label.
    """
    chosen = [row for row in rows if row.count > 0]
    if n <= 0 or not chosen:
        return ()
    if len(chosen) <= n:
        return tuple(chosen)
    floor = chosen[n - 1].count
    return tuple(row for row in chosen if row.count >= floor)


def load_claims(path: Path) -> pd.DataFrame:
    """Read the allowlist and nothing else.

    Parquet is columnar. Passing columns= leaves the article body on
    disk. The closed check is there so adding `content` to COLUMNS fails
    here instead of quietly loading every article.
    """
    if "content" in COLUMNS:
        raise RuntimeError("refusing to read the article text")
    return pd.read_parquet(path, columns=list(COLUMNS))


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    """Fact-checks only, with a year and a normalised flag tuple.

    The copy is deliberate. The caller's frame is the parquet read, and
    this function must not grow columns on it. Rows that are not
    fact-checks are dropped before any share is computed: Prompt A marked
    them as not a fact-check, and the claim archive is the true rows.
    """
    missing = [name for name in COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"pattern stats expected columns {missing}")
    mask = frame["is_fact_check"].map(_is_fact_check)
    claims = frame.loc[mask].copy()
    for column in ("domain", "manipulation_type", "purpose", "claim_source", "form"):
        claims[column] = claims[column].map(_label)
    claims["flags"] = claims["red_flags"].map(flag_tuple)
    claims["trend_year"] = [
        _trend_year(year, date)
        for year, date in zip(claims["year"].tolist(), claims["date"].tolist())
    ]
    return claims


def _partition(labels: list[str], total: int, catalog: tuple[str, ...]) -> tuple[Share, ...]:
    return _sorted_shares(Counter(labels), total, catalog, include_zeros=True)


def _flag_summary(flag_lists: list[tuple[str, ...]], total: int) -> FlagSummary:
    """Presence, not a partition.

    A claim with two flags is in two rows, so the shares must not be read
    as adding to 100. The average uses the distinct count and treats a
    claim with no flags as zero, which is why the empty claims pull the
    mean below 1.
    """
    counts: Counter = Counter()
    none_count = 0
    for flags in flag_lists:
        if not flags:
            none_count += 1
            continue
        counts.update(flags)
    average = (sum(len(flags) for flags in flag_lists) / total) if total else 0.0
    rows = _sorted_shares(counts, total, config.RED_FLAGS, include_zeros=True)
    return FlagSummary(rows, average, none_count, _percent(none_count, total))


def _year_trend(
    years: list[int | None],
    labels: list[str],
    catalog: tuple[str, ...],
    required: tuple[str, ...],
) -> YearTrend:
    """Within-year percents. A year with no claims is an empty denominator.

    0% would mean the label did not occur in a year that has claims. An
    em dash, produced later from None, means there is nothing to divide
    by. Claims outside 2016–2026 stay in the other sections; they are
    counted here only so the markdown can say they were left out.
    """
    per_year = {year: Counter() for year in YEARS}
    n_by_year = {year: 0 for year in YEARS}
    outside = 0
    observed: set[str] = set()
    for year, label in zip(years, labels):
        if year not in YEAR_SET:
            outside += 1
            continue
        n_by_year[year] += 1
        per_year[year][label] += 1
        observed.add(label)
    names = list(required)
    for name in catalog:
        if name not in names and (name in observed or name in required):
            names.append(name)
    for name in sorted(observed):
        if name not in names:
            names.append(name)
    rows = []
    for name in names:
        cells = []
        for year in YEARS:
            if n_by_year[year] == 0:
                cells.append(None)
            else:
                cells.append(_percent(per_year[year][name], n_by_year[year]))
        rows.append((name, tuple(cells)))
    return YearTrend(
        YEARS,
        tuple(n_by_year[year] for year in YEARS),
        outside,
        tuple(rows),
    )


def _combinations(claims: pd.DataFrame, total: int) -> Combinations:
    """Exact flag sets, ignoring list order and the empty set.

    The empty set is the most common cell in the file. It is not a
    combination of flags; section 2 already counts claims that have none.
    A single flag is a combination of one: leaving singles out would hide
    the patterns that actually dominate. Manipulation shares are of the
    claims that carry that set, so each combination is its own denominator.
    """
    by_flags: dict[tuple[str, ...], Counter] = {}
    for flags, manip in zip(claims["flags"].tolist(), claims["manipulation_type"].tolist()):
        if not flags:
            continue
        by_flags.setdefault(flags, Counter())[manip] += 1
    # Count first. Equal counts use Prompt A flag order, not the alphabet,
    # so "Urgency" stays ahead of "Emotional appeal".
    ranked = sorted(
        by_flags.items(),
        key=lambda item: (
            -sum(item[1].values()),
            tuple(_flag_sort_key(flag) for flag in item[0]),
        ),
    )
    if len(ranked) > TOP_N:
        floor = sum(ranked[TOP_N - 1][1].values())
        ranked_top = [item for item in ranked if sum(item[1].values()) >= floor]
    else:
        ranked_top = ranked
    rows = []
    for flags, manip_counts in ranked_top:
        count = sum(manip_counts.values())
        manip_rows = _sorted_shares(manip_counts, count, MANIPULATION_TYPES, include_zeros=False)
        manipulation = tuple(
            ComboManip(row.label, row.count, row.percent) for row in manip_rows
        )
        rows.append(Combination(flags, count, _percent(count, total), manipulation))
    return Combinations(len(by_flags), tuple(rows))


def _group_name(domain: str) -> str:
    """Health and Finance are exact domain strings. Everything else is one bucket.

    A different spelling falls into everything else and still appears in
    the domain share, which is the check that the label drifted. The two
    named groups do not overlap, and a claim is never in both.
    """
    if domain == GROUP_HEALTH:
        return GROUP_HEALTH
    if domain == GROUP_FINANCE:
        return GROUP_FINANCE
    return GROUP_REST


def _groups(claims: pd.DataFrame, total: int) -> tuple[GroupProfile, ...]:
    profiles = []
    for name in GROUPS:
        part = claims[claims["group"] == name]
        count = len(part)
        manip = _head(
            _sorted_shares(
                Counter(part["manipulation_type"].tolist()),
                count,
                MANIPULATION_TYPES,
                include_zeros=False,
            ),
            TOP_N,
        )
        flag_counts: Counter = Counter()
        for flags in part["flags"].tolist():
            flag_counts.update(flags)
        flags = _head(
            _sorted_shares(flag_counts, count, config.RED_FLAGS, include_zeros=False),
            TOP_N,
        )
        profiles.append(GroupProfile(name, count, _percent(count, total), manip, flags))
    return tuple(profiles)


def build_report(frame: pd.DataFrame) -> Report:
    """All five sections from one fact-check frame."""
    claims = prepare(frame)
    total = len(claims)
    if total == 0:
        empty_year = YearTrend(YEARS, tuple(0 for _ in YEARS), 0, ())
        return Report(
            0,
            (),
            FlagSummary((), 0.0, 0, 0.0),
            empty_year,
            empty_year,
            Combinations(0, ()),
            (),
        )
    claims["group"] = claims["domain"].map(_group_name)
    flag_lists = claims["flags"].tolist()
    shares = (
        ShareTable("Domain", _partition(claims["domain"].tolist(), total, config.DOMAINS)),
        ShareTable("Manipulation type", _partition(claims["manipulation_type"].tolist(), total, MANIPULATION_TYPES)),
        ShareTable("Purpose", _partition(claims["purpose"].tolist(), total, PURPOSES)),
        ShareTable("Claim source", _partition(claims["claim_source"].tolist(), total, CLAIM_SOURCES)),
        ShareTable("Form", _partition(claims["form"].tolist(), total, FORMS)),
    )
    return Report(
        n=total,
        shares=shares,
        flags=_flag_summary(flag_lists, total),
        manipulation_by_year=_year_trend(
            claims["trend_year"].tolist(),
            claims["manipulation_type"].tolist(),
            MANIPULATION_TYPES,
            (),
        ),
        form_by_year=_year_trend(
            claims["trend_year"].tolist(),
            claims["form"].tolist(),
            FORMS,
            FORMS,
        ),
        combinations=_combinations(claims, total),
        groups=_groups(claims, total),
    )


def _cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _fmt_n(count: int) -> str:
    return f"{count:,}"


def _fmt_pct(value: float) -> str:
    return f"{value:.1f}%"


def _md_table(headers: list[str], rows: list[list[str]], right: set[int] | None = None) -> list[str]:
    right = right or set()
    sep = ["---:" if index in right else "---" for index in range(len(headers))]
    lines = [
        "| " + " | ".join(_cell(header) for header in headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(cell) for cell in row) + " |")
    return lines


def _share_table(table: ShareTable) -> list[str]:
    rows = [[row.label, _fmt_n(row.count), _fmt_pct(row.percent)] for row in table.rows]
    return [f"### {table.title}", ""] + _md_table(
        [table.title, "Claims", "Share"],
        rows,
        right={1, 2},
    )


def _window_note(outside: int) -> str:
    if outside == 0:
        return (
            "Every fact-check falls in 2016–2026, so these tables use the "
            "same claims as the other sections."
        )
    if outside == 1:
        head = "1 fact-check falls outside 2016–2026."
    else:
        head = f"{_fmt_n(outside)} fact-checks fall outside 2016–2026."
    return (
        f"{head} Those claims stay in the other sections and are left out of these two tables."
    )


def _year_table(title: str, trend: YearTrend) -> list[str]:
    headers = [title, *[str(year) for year in trend.years]]
    count_row = ["Fact-checks", *[_fmt_n(count) for count in trend.counts]]
    body = [count_row]
    for label, cells in trend.rows:
        shown = ["—" if cell is None else _fmt_pct(cell) for cell in cells]
        body.append([label, *shown])
    right = set(range(1, len(headers)))
    return [f"### {title}", ""] + _md_table(headers, body, right=right)


def _combo_block(index: int, combo: Combination) -> list[str]:
    joined = " + ".join(combo.flags)
    lines = [
        f"### {index}. {joined}",
        "",
        (
            f"{_fmt_n(combo.count)} claims ({_fmt_pct(combo.percent)} of fact-checks)."
        ),
        "",
    ]
    rows = [
        [item.label, _fmt_n(item.count), _fmt_pct(item.percent)]
        for item in combo.manipulation
    ]
    lines.extend(
        _md_table(
            ["Manipulation type", "Claims", "Share of this combination"],
            rows,
            right={1, 2},
        )
    )
    return lines


def _group_block(profile: GroupProfile) -> list[str]:
    lines = [
        f"### {profile.name}",
        "",
        f"{_fmt_n(profile.count)} claims ({_fmt_pct(profile.percent)} of fact-checks).",
        "",
    ]
    if profile.count == 0:
        lines.append("No claims in this group.")
        return lines
    lines.append("Manipulation types (five largest):")
    lines.append("")
    lines.extend(
        _md_table(
            ["Manipulation type", "Claims", "Share of this group"],
            [[row.label, _fmt_n(row.count), _fmt_pct(row.percent)] for row in profile.manipulation],
            right={1, 2},
        )
    )
    lines.append("")
    lines.append("Red flags (five largest):")
    lines.append("")
    lines.extend(
        _md_table(
            ["Red flag", "Claims", "Share of this group"],
            [[row.label, _fmt_n(row.count), _fmt_pct(row.percent)] for row in profile.flags],
            right={1, 2},
        )
    )
    return lines


def render_report(report: Report) -> str:
    """Markdown. The unvalidated-label warning is the first sentence."""
    lines = [
        "# Pattern statistics for the fact-check archive",
        "",
        f"**{LABEL_WARNING}**",
        "",
        (
            f"Fact-checks only (`is_fact_check` is true): {_fmt_n(report.n)} claims "
            "from `data/raw/classified_v2.parquet`. "
            "The article text (`content`) was not read. "
            "No model was called and no web search was run."
        ),
        "",
    ]
    if report.n == 0:
        lines.append("No fact-check rows, so there are no shares to report.")
        lines.append("")
        return "\n".join(lines)
    lines.extend(
        [
            "## 1. Share of claims",
            "",
            (
                "Each table is one label per claim. The share is the count divided by "
                f"the {_fmt_n(report.n)} fact-checks. A label from Prompt A with no claims "
                "is listed at zero, and a value outside that list is listed too. "
                "Rows are ordered by count. A tie follows the Prompt A order."
            ),
            "",
            (
                "`purpose` and `claim_source` are weak columns in the architecture. "
                "They are counted here because this report asks for them."
            ),
            "",
        ]
    )
    for table in report.shares:
        lines.extend(_share_table(table))
        lines.append("")
    lines.extend(
        [
            "## 2. Red flags",
            "",
            (
                "The share is the percent of fact-checks that include the flag. "
                "A claim can carry more than one flag, so the shares do not sum to 100. "
                "The same flag listed twice on one claim counts once. "
                "The average is the mean number of distinct flags, and a claim with "
                "none counts as zero."
            ),
            "",
            f"Average flags per claim: {report.flags.average:.2f}.",
            "",
            (
                f"Claims with no red flags: {_fmt_n(report.flags.none_count)} "
                f"({_fmt_pct(report.flags.none_percent)})."
            ),
            "",
        ]
    )
    lines.extend(
        _md_table(
            ["Red flag", "Claims", "Share of fact-checks"],
            [[row.label, _fmt_n(row.count), _fmt_pct(row.percent)] for row in report.flags.rows],
            right={1, 2},
        )
    )
    lines.extend(
        [
            "",
            "## 3. Trends by year, 2016–2026",
            "",
            (
                "Each percent is of that year's fact-checks. The Fact-checks row is the "
                "denominator. A year in the window with no fact-checks shows an em dash "
                "rather than 0%, because 0% would mean the label was absent in a year "
                "that has claims. Shares are rounded to one decimal place, so a year "
                "can add to 99.9 or 100.1."
            ),
            "",
            _window_note(report.manipulation_by_year.outside),
            "",
            (
                "Image, video, and text are the first three form rows. Audio and Unknown "
                "stay in the table so a year's form shares still cover every claim."
            ),
            "",
        ]
    )
    lines.extend(_year_table("Manipulation type", report.manipulation_by_year))
    lines.append("")
    lines.extend(_year_table("Form", report.form_by_year))
    lines.extend(
        [
            "",
            "## 4. Five most common red-flag combinations",
            "",
            (
                "A combination is the set of distinct red flags on one claim. "
                "The stored order is ignored, because the same flags were written "
                "both ways, and the display order is the Prompt A list. "
                "A single flag counts as a combination. Claims with no flags do not: "
                f"there are {_fmt_n(report.flags.none_count)} of those, counted in section 2. "
                f"{_fmt_n(report.combinations.distinct)} distinct non-empty combinations "
                "appear in the fact-checks. The five largest are below, and a tie with "
                "the fifth count is kept. Each manipulation table uses only the claims "
                "that carry that combination."
            ),
            "",
        ]
    )
    for index, combo in enumerate(report.combinations.rows, start=1):
        lines.extend(_combo_block(index, combo))
        lines.append("")
    lines.extend(
        [
            "## 5. Health and Finance & scams vs everything else",
            "",
            (
                "Health and Finance & scams are those domain labels, matched exactly. "
                "Every other fact-check, including a blank domain, is everything else. "
                "A claim is in one group. Top means the five largest counts in the group, "
                "and a tie with that fifth count is kept. Manipulation shares partition "
                "the group. A red-flag share is the percent of the group that carries "
                "the flag, so those shares do not sum to 100."
            ),
            "",
        ]
    )
    for profile in report.groups:
        lines.extend(_group_block(profile))
        lines.append("")
    return "\n".join(lines)


def render(frame: pd.DataFrame) -> str:
    return render_report(build_report(frame))


def main() -> None:
    text = render(load_claims(config.CLASSIFIED_PATH))
    # config.ROOT is the repo, not the cwd, so the file lands in docs/
    # even when this script is started from another directory.
    OUTPUT_PATH.write_text(text, encoding="utf-8")
    sys.stdout.write(text if text.endswith("\n") else text + "\n")


if __name__ == "__main__":
    main()
