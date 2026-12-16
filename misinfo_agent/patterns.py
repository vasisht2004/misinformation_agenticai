"""Rumour-family match and one photo hint. Neither is a verdict.

Box 5 already embeds the claim. This module reads that vector, compares
it with the saved family centroids and the trick model, and returns a
small dict. The vector is not written onto the state.

A family is shown only when two bars both clear: the cosine to the
nearest centroid is at least the match threshold, and that family's
median member-to-centroid cosine is at least the tightness cutoff. The
cutoff is what hides the mixed families from the human audit. A photo
hint is shown only when the trick model's top class is exactly
"Out of context" and its probability is at least the threshold in
trick_meta.json. Every other class, however sure, is silence.

If any file under data/patterns is missing, both functions return None
and one warning is logged. The rest of the app still runs.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

import misinfo_agent.config as config

log = logging.getLogger(__name__)

# The only class the card is allowed to mention. The model knows nine
# others. Naming them would read as a verdict about how the claim was made.
OUT_OF_CONTEXT = "Out of context"

_PATTERNS = config.DATA_DIR / "patterns"
_FILES = (
    _PATTERNS / "family_centroids.npy",
    _PATTERNS / "family_centroids_ids.json",
    _PATTERNS / "family_summary.csv",
    _PATTERNS / "family_meta.json",
    _PATTERNS / "family_tightness.csv",
    _PATTERNS / "claim_families.parquet",
    _PATTERNS / "trick_model.joblib",
    _PATTERNS / "trick_meta.json",
)

# None: not loaded yet. False: tried and failed, do not try again.
# A later call in the same process stays quiet. Tests call reset_cache.
_CACHE: "_Index | False | None" = None
_WARNED = False


@dataclass
class _Index:
    """What a lookup needs after the files have been read once."""

    centroids: np.ndarray
    family_ids: np.ndarray
    match_threshold: float
    tightness_cutoff: float
    # Family ids whose median member cosine clears the cutoff.
    tight: set[int]
    summary: dict[int, dict]
    # family id per archive row, same order as emb.npy. -1 is noise.
    labels: np.ndarray
    model: object
    classes: list[str]
    photo_threshold: float


def reset_cache() -> None:
    """Drop the loaded index. Tests use this. The app does not."""
    global _CACHE, _WARNED
    _CACHE = None
    _WARNED = False


def _warn_once(message: str) -> None:
    """One warning for the whole process. A missing file is not a loop."""
    global _WARNED
    if _WARNED:
        return
    _WARNED = True
    log.warning("%s", message)


def _load() -> _Index | None:
    """Read data/patterns once. None, with one warning, if any file is missing."""
    global _CACHE
    if _CACHE is False:
        return None
    if _CACHE is not None:
        return _CACHE
    missing = [path.name for path in _FILES if not path.is_file()]
    if missing:
        _warn_once("pattern layer off; missing " + ", ".join(missing))
        _CACHE = False
        return None
    try:
        index = _read()
    except Exception as exc:
        # A corrupt file is the same as a missing one for the card: the
        # check continues, and the section is simply absent.
        _warn_once(f"pattern layer off; could not read data/patterns ({type(exc).__name__})")
        _CACHE = False
        return None
    _CACHE = index
    return index


def _read() -> _Index:
    centroids = np.load(_FILES[0])
    family_ids = np.asarray(json.loads(_FILES[1].read_text(encoding="utf-8")), dtype=np.int64)
    if int(centroids.shape[0]) != int(family_ids.shape[0]):
        raise ValueError("centroid rows do not match family ids")
    meta = json.loads(_FILES[3].read_text(encoding="utf-8"))
    match_threshold = float(meta["match_threshold"])
    tightness_cutoff = float(meta["tightness_cutoff"])
    tightness = pd.read_csv(_FILES[4])
    tight = set()
    for family_id, median in zip(tightness["family_id"], tightness["median_cosine"]):
        # Pass is >=. The audited single-story families sit on this side.
        if float(median) >= tightness_cutoff:
            tight.add(int(family_id))
    summary = _summaries(tight)
    labels = pd.read_parquet(_FILES[5], columns=["family_id"])["family_id"].to_numpy()
    import joblib

    blob = joblib.load(_FILES[6])
    model = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    # classes_ is the column order of predict_proba. The prompt order in
    # trick_meta.json is a different sequence; using it would name the
    # wrong trick.
    classes = [str(name) for name in model.classes_]
    trick_meta = json.loads(_FILES[7].read_text(encoding="utf-8"))
    return _Index(
        centroids=np.asarray(centroids, dtype=np.float64),
        family_ids=family_ids,
        match_threshold=match_threshold,
        tightness_cutoff=tightness_cutoff,
        tight=tight,
        summary=summary,
        labels=np.asarray(labels),
        model=model,
        classes=classes,
        photo_threshold=float(trick_meta["chosen_threshold"]),
    )


def _summaries(tight: set[int]) -> dict[int, dict]:
    """Name, size, years, and the top trick's share, for families we might show.

    The share is not in family_summary.csv. It is the fraction of this
    family's archive rows whose manipulation_type equals the summary's
    top label. The count uses that one column of meta.parquet, joined by
    row order to claim_families. The article body is not read.
    """
    frame = pd.read_csv(_FILES[2])
    shares = _shares()
    out: dict[int, dict] = {}
    for record in frame.to_dict(orient="records"):
        family_id = int(record["family_id"])
        if family_id not in tight:
            continue
        label = str(record.get("top_manipulation_type") or "").strip()
        share = shares.get((family_id, label))
        out[family_id] = {
            "name": str(record.get("name") or "").strip(),
            # "gemini" is a model sentence. "keywords" is the joined
            # tokens. The card quotes a member claim for the second.
            "name_source": _cell(record.get("name_source")),
            "size": int(record.get("size") or 0),
            "first_year": _year(record.get("first_year")),
            "n_distinct_years": int(record.get("n_distinct_years") or 0),
            "manipulation_type": label,
            "share": share,
            # The centroid's nearest distinct wording. The query's own
            # nearest member replaces this when the archive is open.
            "closest_claim": _cell(record.get("example_1")),
        }
    return out


def _shares() -> dict[tuple[int, str], float]:
    """Count of each (family, manipulation_type) divided by the family size."""
    if not config.META_PARQUET_PATH.is_file():
        return {}
    labels = pd.read_parquet(_FILES[5], columns=["family_id"])["family_id"].to_numpy()
    kinds = pd.read_parquet(config.META_PARQUET_PATH, columns=["manipulation_type"])
    kinds = kinds["manipulation_type"].astype(str).to_numpy()
    if int(labels.shape[0]) != int(kinds.shape[0]):
        return {}
    keep = labels >= 0
    paired = pd.DataFrame({"family_id": labels[keep], "manipulation_type": kinds[keep]})
    counts = paired.groupby(["family_id", "manipulation_type"], sort=False).size()
    sizes = paired.groupby("family_id", sort=False).size()
    shares: dict[tuple[int, str], float] = {}
    for (family_id, kind), count in counts.items():
        size = int(sizes.loc[family_id])
        if size:
            shares[(int(family_id), str(kind))] = float(count) / float(size)
    return shares


def _year(value) -> int | None:
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def family_for(vector) -> dict | None:
    """Nearest tight family, or None.

    The dict is what the card prints: the name, how often the story was
    fact-checked, the most common trick and its share, and the two
    archive rows closest to this claim. It is a rumour, not a finding.
    """
    if not config.PATTERNS_ENABLED:
        return None
    index = _load()
    if index is None:
        return None
    return _match_family(vector, index)


def photo_hint(vector) -> dict | None:
    """Out of context, above the stored threshold. Every other class is None."""
    if not config.PATTERNS_ENABLED:
        return None
    index = _load()
    if index is None:
        return None
    return _match_photo(vector, index)


def _unit(vector) -> np.ndarray | None:
    array = np.asarray(vector, dtype=np.float64).reshape(-1)
    if array.size == 0:
        return None
    norm = float(np.linalg.norm(array))
    if norm <= 0.0:
        return None
    return array / norm


def _match_family(vector, index: _Index) -> dict | None:
    """The decision, split out so a test can pass a tiny index."""
    unit = _unit(vector)
    if unit is None or unit.shape[0] != index.centroids.shape[1]:
        return None
    # Centroids are stored unit-length, so the dot is a cosine.
    dots = index.centroids @ unit
    best = int(np.argmax(dots))
    cosine = float(dots[best])
    if cosine < index.match_threshold:
        return None
    family_id = int(index.family_ids[best])
    # A mixed family can still be the nearest centroid. The tightness
    # bar is what keeps it off the card.
    if family_id not in index.tight:
        return None
    info = index.summary.get(family_id)
    if not info or not info.get("name"):
        return None
    examples = _closest_members(family_id, unit, index)
    # Closest to this claim, not merely to the centroid. example_1 is
    # the fallback when the archive row cannot be read.
    closest = ""
    if examples:
        closest = str(examples[0].get("claim") or "").strip()
    if not closest:
        closest = str(info.get("closest_claim") or "").strip()
    return {
        "family_id": family_id,
        "name": info["name"],
        "name_source": str(info.get("name_source") or ""),
        "closest_claim": closest,
        "size": info["size"],
        "first_year": info["first_year"],
        "n_distinct_years": info["n_distinct_years"],
        "manipulation_type": info["manipulation_type"],
        "share": info["share"],
        "cosine": cosine,
        "examples": examples,
    }


def _closest_members(family_id: int, unit: np.ndarray, index: _Index) -> list[dict]:
    """Two archive rows of this family, closest to the claim on the original vectors.

    Only this family's rows are dotted. That is a few hundred by 1024,
    not the whole archive and not a pairwise matrix. The rows come from
    the memory box's own matrix, which is already loaded and already
    aligned with claim_families.
    """
    try:
        from misinfo_agent.memory import get_memory

        memory = get_memory()
        rows = np.flatnonzero(index.labels == family_id)
        if rows.size == 0 or memory.E.shape[0] != index.labels.shape[0]:
            return []
        block = np.asarray(memory.E[rows], dtype=np.float64)
        scores = block @ unit
        # Stable: an equal cosine keeps the earlier archive row.
        order = np.argsort(-scores, kind="mergesort")[:2]
        chosen = []
        for slot in order:
            row = int(rows[int(slot)])
            record = memory.meta.iloc[row]
            chosen.append(
                {
                    "site": _cell(record.get("site")),
                    "date": _cell_date(record.get("date")),
                    "url": _cell(record.get("url")),
                    "true_version": _cell(record.get("true_version")),
                    # The circulated wording. The card quotes this when
                    # the family has no Gemini name. true_version stays
                    # on the dict and is not that sentence.
                    "claim": _cell(record.get("primary_claim")),
                }
            )
        return chosen
    except Exception:
        # The family line can still be shown. The links are the part that
        # needed the archive open.
        _warn_once("pattern layer could not read the two past fact-checks")
        return []


def _cell(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _cell_date(value) -> str:
    text = _cell(value)
    if len(text) >= 10 and text[4:5] == "-":
        return text[:10]
    return text


def _match_photo(vector, index: _Index) -> dict | None:
    unit = _unit(vector)
    if unit is None:
        return None
    try:
        proba = np.asarray(index.model.predict_proba(unit.reshape(1, -1))[0], dtype=np.float64)
    except Exception:
        _warn_once("pattern layer could not score the photo hint")
        return None
    if proba.size != len(index.classes) or proba.size == 0:
        return None
    top = int(np.argmax(proba))
    label = index.classes[top]
    probability = float(proba[top])
    # Any other top class is dropped, even at 0.99. The card has one
    # sentence, and it is only true for a reused photo.
    if label != OUT_OF_CONTEXT or probability < index.photo_threshold:
        return None
    return {"manipulation_type": label, "probability": probability}
