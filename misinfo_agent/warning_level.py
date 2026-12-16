"""How suspicious the message looks. Not a verdict.

Box 6 has already said whether the nearest archive row is the same
claim, a similar one, or neither. Box 5 has already attached a tight
rumour family and, sometimes, a photo hint. This module reads those
and the wording, and writes one small dict onto patterns["warning"].

The number is a sum of fixed points. High is 5 or more, Medium is 2
to 4, Low is 0 or 1. The card shows that band under the verdict for
False, Misleading, and Unverifiable. True and Other hide it. The
verdict, the gate, the confidence score, and decide do not read it:
a shouted true claim is still true, and a quiet false one is still false.
"""

from __future__ import annotations

import misinfo_agent.config as config
from misinfo_agent.ingest import VAGUE_AUTHORITY_LABELS, vague_authority_in_text

# The card shows the band for these three. True and Other hide the band
# and the warning-sign details. A missing verdict hides it too.
SHOW_VERDICTS = frozenset({"False", "Misleading", "Unverifiable"})

# Archive labels that add memory points. "False" and "Misleading" are
# both a fact-checker's rejection. True does not make the new message
# look suspicious.
_ARCHIVE_FALSE = frozenset({"false", "misleading"})

AUTHORITY_FLAG = "Fake or vague authority"

WARNING_FOOTER = (
    "Based on how this message is built and past fact-checks. This is not the verdict."
)

# A span kind that already has a red-flag label. Counting both would
# score one shout twice. Conspiracy and a non-miracle certainty word
# have no label, so they stay as their own sign.
_SPAN_FLAG = {
    "urgency": "Urgency",
    "share_request": "Call to forward",
    "forwarded_label": "Unverifiable source",
    "authority": AUTHORITY_FLAG,
    "caps": "Sensational style",
    "exclaim": "Sensational style",
    "emoji": "Sensational style",
}


def show_warning(verdict) -> bool:
    """False and Misleading and Unverifiable show the band. True and Other do not."""
    return str(verdict or "").strip() in SHOW_VERDICTS


def vague_authority(state: dict | None) -> bool:
    """True when a vague phrase is in the message or in the spans.

    A stored mention of "RBI" is not enough. The phrase list is the
    same one ingest uses, so a named office cannot light this on its own.
    """
    state = state if isinstance(state, dict) else {}
    signals = state.get("style_signals") if isinstance(state.get("style_signals"), dict) else {}
    for span in signals.get("matched_spans") or []:
        if not isinstance(span, dict) or span.get("kind") != "authority":
            continue
        label = str(span.get("label") or "").strip()
        text = str(span.get("text") or "")
        if label in VAGUE_AUTHORITY_LABELS or vague_authority_in_text(text):
            return True
    for mention in signals.get("authority_mentions") or []:
        label = str(mention or "").strip()
        if label in VAGUE_AUTHORITY_LABELS or vague_authority_in_text(label):
            return True
    blob = "\n".join(
        str(state.get(key) or "")
        for key in ("raw_input", "text", "claim", "match_text", "caption")
    )
    return vague_authority_in_text(blob)


def displayed_flags(flags, state: dict | None = None) -> list[str]:
    """Red-flag labels for the card. The stored list is not edited.

    "Fake or vague authority" is shown only when a vague phrase is
    present. A model that stamped that label on "RBI" still keeps the
    label on the state; the card simply does not print it.
    """
    vague = vague_authority(state)
    shown = []
    for flag in flags or []:
        label = str(flag or "").strip()
        if not label:
            continue
        if label == AUTHORITY_FLAG and not vague:
            continue
        shown.append(label)
    return shown


def keep_span(span: dict) -> bool:
    """A named-office span is not a highlighted word. A vague phrase is."""
    if not isinstance(span, dict):
        return False
    if span.get("kind") != "authority":
        return True
    label = str(span.get("label") or "").strip()
    text = str(span.get("text") or "")
    return label in VAGUE_AUTHORITY_LABELS or vague_authority_in_text(text)


def storyline_line(family: dict | None) -> str:
    """The one sentence under the expander for a matched family.

    A Gemini name is a short title, so it can be quoted as the rumour.
    A keyword name is joined tokens ("rbi bans note"). Quoting that
    reads as a broken sentence. The closest member claim is a real
    wording of the same story, which is what a reader can recognise.
    """
    if not isinstance(family, dict):
        return ""
    source = str(family.get("name_source") or "").strip().casefold()
    if source != "gemini":
        claim = str(family.get("closest_claim") or "").strip()
        if not claim:
            examples = family.get("examples") or []
            if examples and isinstance(examples[0], dict):
                claim = str(examples[0].get("claim") or "").strip()
        if claim:
            return f'Recurring rumour like: "{claim}"'
    name = str(family.get("name") or "").strip()
    if not name:
        return ""
    size = family.get("size")
    try:
        size_text = str(int(size))
    except (TypeError, ValueError):
        size_text = str(size or "0")
    year = family.get("first_year")
    year_text = str(year) if year else "an earlier year"
    return f"Recurring rumour: '{name}' — fact-checked {size_text} times since {year_text}"


def score(state: dict | None) -> dict:
    """Points, a band, and at most three reasons, highest points first.

    Each reason is one group: the archive match, the family, the photo
    hint, or the wording. A group that scores 0 is left out. The wording
    group is capped so five banner words cannot look like a fact-check.
    """
    state = state if isinstance(state, dict) else {}
    groups: list[tuple[int, int, str]] = []
    memory_points, memory_reason = _memory(state)
    groups.append((memory_points, 0, memory_reason))
    # The year bonus is the same history as a false archive hit on f13
    # (a true landing, similar to a false Chandrayaan check, inside a
    # family fact-checked since 2019). Adding it on top of the archive
    # points made that true fact High. A family with no archive hit
    # still gets the extra point.
    family_points, family_reason = _family(state, memory_already=memory_points > 0)
    groups.append((family_points, 1, family_reason))
    photo_points, photo_reason = _photo(state)
    groups.append((photo_points, 2, photo_reason))
    word_points, word_reason = _wording(state)
    groups.append((word_points, 3, word_reason))
    total = memory_points + family_points + photo_points + word_points
    ranked = [item for item in groups if item[0] > 0 and item[2]]
    ranked.sort(key=lambda item: (-item[0], item[1]))
    reasons = [item[2] for item in ranked[:3]]
    return {"level": level_for(total), "points": total, "reasons": reasons}


def level_for(points: int) -> str:
    """High at 5, Medium from 2 to 4, Low at 0 or 1."""
    try:
        total = int(points)
    except (TypeError, ValueError):
        total = 0
    if total >= config.WARN_LEVEL_HIGH:
        return "High"
    if total >= config.WARN_LEVEL_MEDIUM:
        return "Medium"
    return "Low"


def attach(state: dict, decision: dict | None = None) -> dict:
    """patterns with warning filled in. The caller's dicts are not mutated.

    Called at the end of box 6, once match_type exists. Family and the
    photo hint are copied through so replacing the patterns key does
    not drop them. The warning key is computed from the merged view and
    is not one of the inputs to that computation.
    """
    patterns: dict = {}
    raw = state.get("patterns") if isinstance(state, dict) else None
    if isinstance(raw, dict):
        patterns.update(raw)
    patterns.pop("warning", None)
    merged = dict(state or {})
    if isinstance(decision, dict):
        for key, value in decision.items():
            if key != "patterns":
                merged[key] = value
    merged["patterns"] = patterns
    scored = score(merged)
    patterns["warning"] = scored
    return patterns


def _memory(state: dict) -> tuple[int, str]:
    """Exact false archive row is 4. Similar, and still at least TAU_LOW, is 2.

    An exact row says the new claim is very similar to that fact-check.
    A similar row says it is on the same topic. A True archive row adds
    nothing: agreeing with a fact-check is not a warning. A match box 6
    called "none" adds nothing even if the cosine is high, because the
    detail rule already refused it.
    """
    kind = str(state.get("match_type") or "").strip().casefold()
    best = state.get("best_match") if isinstance(state.get("best_match"), dict) else {}
    if not best or _archive_verdict(best) not in _ARCHIVE_FALSE:
        return 0, ""
    cosine = _cosine(best)
    if kind == "exact":
        points = config.WARN_EXACT_FALSE
        lead = "Very similar to"
    elif kind == "similar" and cosine >= config.TAU_LOW:
        points = config.WARN_SIMILAR_FALSE
        lead = "On the same topic as"
    else:
        return 0, ""
    site = str(best.get("site") or "").strip() or "a fact-checker"
    year = _year(best)
    return points, f"{lead} a claim fact-checked as false by {site} in {year}"


def _family(state: dict, *, memory_already: bool = False) -> tuple[int, str]:
    """A tight family is 2, plus 1 when it spans three or more years.

    Only a family that cleared both cutoffs is stored. A missing family
    is 0, which is also what a missing patterns directory produces.
    The extra year point is skipped when the archive match already
    scored: on the true Chandrayaan-3 landing that bonus and the similar
    false hit were the same cluster, and together they reached High.
    """
    patterns = state.get("patterns") if isinstance(state.get("patterns"), dict) else {}
    family = patterns.get("family") if isinstance(patterns.get("family"), dict) else None
    if family is None:
        return 0, ""
    points = config.WARN_FAMILY
    try:
        years = int(family.get("n_distinct_years") or 0)
    except (TypeError, ValueError):
        years = 0
    if years >= config.WARN_FAMILY_YEARS and not memory_already:
        points += config.WARN_FAMILY_LONG
    try:
        size = int(family.get("size") or 0)
    except (TypeError, ValueError):
        size = 0
    year = family.get("first_year")
    year_text = str(year) if year else "an earlier year"
    reason = f"Part of a rumour storyline fact-checked {size} times since {year_text}"
    return points, reason


def _photo(state: dict) -> tuple[int, str]:
    """The one photo sentence. Any other trick class never reaches this dict."""
    patterns = state.get("patterns") if isinstance(state.get("patterns"), dict) else {}
    photo = patterns.get("photo_hint")
    if not isinstance(photo, dict):
        return 0, ""
    return config.WARN_PHOTO, "Looks like an old photo or video reused"


def _wording(state: dict) -> tuple[int, str]:
    """Distinct signs after named offices are ignored. Heavy signs are 2. Cap 3.

    The reason names at most two signs, the heavier ones first, in lower
    case and joined with "and": "Uses urgency and sensational style".
    The cap is on the points, not on how many signs exist, so the
    sentence can name two while the group still stops at 3.
    """
    found = _signs(state)
    if not found:
        return 0, ""
    total = min(config.WARN_WORDING_CAP, sum(found.values()))
    ordered = sorted(found, key=lambda name: (-found[name], _flag_index(name), name))
    named = [name.casefold() for name in ordered[:2]]
    if len(named) == 1:
        reason = f"Uses {named[0]}"
    else:
        reason = f"Uses {named[0]} and {named[1]}"
    return total, reason


def _signs(state: dict) -> dict[str, int]:
    """One entry per distinct sign. A span and its flag are the same sign."""
    vague = vague_authority(state)
    found: dict[str, int] = {}
    for flag in state.get("red_flags") or []:
        label = str(flag or "").strip()
        if label == AUTHORITY_FLAG and not vague:
            continue
        if label in config.RED_FLAGS or label in config.WARN_HEAVY_SIGNS:
            found.setdefault(label, _sign_points(label))
    signals = state.get("style_signals") if isinstance(state.get("style_signals"), dict) else {}
    for span in signals.get("matched_spans") or []:
        if not isinstance(span, dict) or not keep_span(span):
            continue
        mapped = _span_name(span)
        if mapped:
            if mapped == AUTHORITY_FLAG and not vague:
                continue
            found.setdefault(mapped, _sign_points(mapped))
            continue
        # A conspiracy phrase or a certainty word that is not a miracle
        # claim. It is a sign on the card and it has no red-flag label.
        label = str(span.get("label") or "").strip()
        if label and label not in VAGUE_AUTHORITY_LABELS:
            found.setdefault(label, config.WARN_SIGN)
    return found


def _span_name(span: dict) -> str | None:
    kind = str(span.get("kind") or "")
    if kind == "certainty":
        from misinfo_agent.extract import _MIRACLE_WORDS

        word = str(span.get("label") or "").strip()
        if word in _MIRACLE_WORDS:
            return "Miracle or absolute claim"
        return None
    if kind == "conspiracy":
        return None
    return _SPAN_FLAG.get(kind)


def _sign_points(name: str) -> int:
    if name in config.WARN_HEAVY_SIGNS:
        return config.WARN_SIGN_HEAVY
    return config.WARN_SIGN


def _flag_index(name: str) -> int:
    try:
        return config.RED_FLAGS.index(name)
    except ValueError:
        return len(config.RED_FLAGS)


def _archive_verdict(best: dict) -> str:
    """verdict_norm is the cleaned label. verdict is the fallback."""
    for key in ("verdict_norm", "verdict"):
        text = str(best.get(key) or "").strip()
        if text:
            return text.casefold()
    return ""


def _cosine(best: dict) -> float:
    try:
        return float(best.get("dense_cos") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _year(best: dict) -> str:
    text = str(best.get("date") or "").strip()
    if len(text) >= 4 and text[:4].isdigit():
        return text[:4]
    year = best.get("year")
    try:
        if year is None or year == "":
            return "an earlier year"
        return str(int(year))
    except (TypeError, ValueError):
        return "an earlier year"
