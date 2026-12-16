"""Guess which trick a claim uses, from its meaning vector.

This is a hint for the result card. It is not a verdict. The archive is
the set of claims fact-checkers wrote about, the labels were produced by
Gemini, and they have not been hand-checked. A linear model on that
label cannot decide truth. Box 12 still decides from evidence.

The vectors are the box 5 memory: ``data/memory/emb.npy``, one
L2-normalised 1024-d BGE-M3 row per claim, in the same order as
``data/memory/meta.parquet``. Cosine similarity is therefore a dot
product. Nothing here loads article text, and nothing builds an
N × N matrix over the 52,099 claims.

Run from the repo root:

    .venv/bin/python scripts/train_trick_model.py

The fit writes ``data/patterns/trick_model.joblib`` and
``data/patterns/trick_meta.json``. The red-flag model is optional and
writes ``data/patterns/trick_redflags.joblib`` only when it finishes.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import traceback
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.multiclass import OneVsRestClassifier

import misinfo_agent.config as config

# Prompt A order, the same tuple scripts/pattern_stats.py uses. Copied
# rather than imported so training does not depend on a report script.
# A label Gemini was not supposed to emit is still kept: dropping it
# would hide a class the prompt drifted into. It is appended, sorted,
# after this list.
PROMPT_MANIPULATION_TYPES = (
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

# The task says to drop an empty or unknown label. "Other" is one of the
# ten Prompt A classes, so it is not in this set. Matching is case-folded
# and stripped: a future export that writes "Unknown" or "N/A" should
# not become its own class.
UNKNOWN_MANIPULATION_LABELS = frozenset(
    {"", "unknown", "none", "n/a", "na", "null", "nan"}
)

# The only columns read from the memory table. `content` and
# `primary_claim` are absent on purpose. article_id and domain are on
# the list the task named and are not features: the guess has to come
# from the meaning vector, and an id would leak the row.
META_COLUMNS = [
    "article_id",
    "year",
    "domain",
    "manipulation_type",
    "red_flags",
    "form",
]

# Train is every year up to and including 2023. 2024 is the only
# validation year. 2025 and 2026 are the test window the rest of the
# project uses. A later year is excluded rather than folded into test,
# because the task named 2025-2026 and a 2027 row was not part of that
# agreement.
TRAIN_MAX_YEAR = 2023
VALIDATION_YEAR = 2024
TEST_YEARS = (2025, 2026)

C_GRID = (0.1, 1.0, 10.0)
# Gaps smaller than this on validation macro-F1 are treated as a tie.
# A ten-fold change in C that moves the fourth decimal is noise next to
# labels that have not been hand-checked, and the tie goes to the
# smaller C (the stronger penalty).
C_TIE_EPSILON = 1e-4

# Lowest shown-set accuracy the card is willing to attach a trick hint
# to. Searched on validation only.
MIN_SHOWN_ACCURACY = 0.80
# Hundredths, so 0.40 + 0.05 * i does not drift through binary floats.
CONFIDENCE_GRID = tuple(round(0.40 + 0.05 * i, 2) for i in range(11))
# The task also wants this operating point reported even when the
# searched threshold is a different one.
ALSO_REPORT_THRESHOLD = 0.60

# Scores for one chunk are chunk_rows × n_train float32. At 256 and
# ~31k train rows that is about 32 MB, thrown away before the next
# chunk. A full test × train matrix would be about 1.6 GB today and is
# the thing the memory rule forbids once the archive grows.
NEIGHBOUR_CHUNK_ROWS = 256

MAX_ITER = 2000
# Forms the task asked for. Any other form that shows up in the test
# years (Audio, Unknown) is reported as well, otherwise the form rows
# would not add up to the test total.
REQUESTED_FORMS = ("Image", "Video", "Text")

PATTERNS_DIR = config.DATA_DIR / "patterns"
MODEL_PATH = PATTERNS_DIR / "trick_model.joblib"
META_PATH = PATTERNS_DIR / "trick_meta.json"
REDFLAG_PATH = PATTERNS_DIR / "trick_redflags.joblib"


def is_known_manipulation_label(value) -> bool:
    """True when the cell is a real class name, including "Other".

    pandas NA, None, a blank, and the unknown-words set are not classes.
    An array or a list in this column is a broken cell, not a label, so
    it is dropped rather than stringified into garbage.
    """
    if value is None:
        return False
    if isinstance(value, (list, tuple, np.ndarray, dict)):
        return False
    try:
        missing = bool(pd.isna(value))
    except (TypeError, ValueError):
        return False
    if missing:
        return False
    text = str(value).strip()
    return text.casefold() not in UNKNOWN_MANIPULATION_LABELS


def assign_split(year) -> str:
    """Place one claim. 2025 and every later year are never "train".

    A missing year is "excluded". Putting it in train would teach the
    model a claim we cannot date, and the time split is the only thing
    that stops a 2026 wording pattern leaking backwards.
    """
    try:
        missing = bool(pd.isna(year))
    except (TypeError, ValueError):
        return "excluded"
    if missing:
        return "excluded"
    try:
        year_int = int(year)
    except (TypeError, ValueError):
        return "excluded"
    if year_int <= TRAIN_MAX_YEAR:
        return "train"
    if year_int == VALIDATION_YEAR:
        return "validation"
    if year_int in TEST_YEARS:
        return "test"
    return "excluded"


def class_order(labels) -> list[str]:
    """Prompt A order, then any unexpected label A–Z.

    The model itself sorts class names (sklearn's classes_). Reports
    use this order so a table reads in the same order as the prompt
    that defined the labels. Unexpected labels stay visible at the end.
    """
    present = {str(label) for label in labels}
    ordered = [name for name in PROMPT_MANIPULATION_TYPES if name in present]
    extra = sorted(present.difference(ordered))
    return ordered + extra


def make_classifier(C: float) -> LogisticRegression:
    """Multinomial logistic regression at one C.

    scikit-learn 1.8 removed the ``multi_class`` argument. On the
    installed 1.9, three or more classes take the ``lbfgs`` path that
    minimises ``HalfMultinomialLoss`` (softmax). ``liblinear`` is
    one-versus-rest and is not this model. ``class_weight="balanced"``
    is what stops "Out of context" (about three in five rows) from
    being the only class the loss cares about. ``random_state`` is
    fixed so a rerun does not move solver tie-breaks.
    """
    return LogisticRegression(
        C=float(C),
        class_weight="balanced",
        solver="lbfgs",
        max_iter=MAX_ITER,
        random_state=0,
    )


def fit_classifier(C: float, features, labels):
    """Fit one classifier and record whether 2000 steps were enough.

    Hitting the iteration cap is not a failed run. The task set 2000
    as the budget. The warning is kept in the report so a reader can
    see the fit stopped early.
    """
    classifier = make_classifier(C)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        started = time.perf_counter()
        classifier.fit(features, labels)
        elapsed = time.perf_counter() - started
    n_iter = [int(value) for value in np.atleast_1d(classifier.n_iter_)]
    return classifier, {
        "C": float(C),
        "seconds": round(elapsed, 1),
        "n_iter": n_iter,
        "converged": all(value < MAX_ITER for value in n_iter),
        "warnings": [str(item.message) for item in caught],
    }


def nearest_labels(train_x, train_y, query_x, chunk_rows: int = NEIGHBOUR_CHUNK_ROWS):
    """Label of the closest train claim, cosine, one chunk at a time.

    Both sides are unit-length, so cosine is the dot product. The score
    matrix for a chunk is freed before the next chunk starts. ``argmax``
    returns the first maximum, which is the earlier train row in archive
    order. That tie-break does not look at the query label.
    """
    train_y = np.asarray(train_y)
    train_x = np.ascontiguousarray(train_x, dtype=np.float32)
    n_query = int(query_x.shape[0])
    out = np.empty(n_query, dtype=object)
    for start in range(0, n_query, chunk_rows):
        stop = min(start + chunk_rows, n_query)
        block = np.ascontiguousarray(query_x[start:stop], dtype=np.float32)
        scores = block @ train_x.T
        winners = np.argmax(scores, axis=1)
        out[start:stop] = train_y[winners]
        del scores
    return out


def predict_labels_and_confidence(classifier, features):
    """Hard label and the probability of that label.

    The hard label is the argmax of ``predict_proba``. On an exact tie
    the earlier column wins. Those columns are ``classifier.classes_``
    (sklearn sorts the names). The hint uses this same argmax, so the
    confusion matrix and the card describe one decision.
    """
    probabilities = classifier.predict_proba(features)
    winners = np.argmax(probabilities, axis=1)
    classes = np.asarray(classifier.classes_, dtype=object)
    labels = classes[winners]
    confidence = probabilities[np.arange(len(probabilities)), winners]
    return labels, confidence.astype(float)


def hint_label(probabilities, classes, threshold: float):
    """The class to show, or None when the claim is below the threshold.

    Below the threshold the card gets no trick hint. A probability equal
    to the threshold is shown: the search defined "shown" as at or above
    the cut. This function never returns a verdict.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    classes = list(classes)
    if probabilities.ndim != 1 or len(probabilities) != len(classes):
        raise ValueError("probabilities must be one row aligned with classes")
    winner = int(np.argmax(probabilities))
    if float(probabilities[winner]) < float(threshold):
        return None
    return classes[winner]


def coverage_stats(is_correct, confidence, threshold: float) -> dict:
    """How many rows would be shown at this cut, and how many of those are right.

    Accuracy is None when nothing is shown. That cut cannot satisfy the
    80% rule, because there is no shown set to be 80% correct.
    """
    is_correct = np.asarray(is_correct, dtype=bool)
    confidence = np.asarray(confidence, dtype=float)
    shown = confidence >= float(threshold)
    n_rows = int(len(is_correct))
    n_shown = int(shown.sum())
    accuracy = float(is_correct[shown].mean()) if n_shown else None
    return {
        "threshold": float(threshold),
        "n": n_rows,
        "n_shown": n_shown,
        "coverage": (n_shown / n_rows) if n_rows else None,
        "accuracy": accuracy,
    }


def threshold_decision(is_correct, confidence, min_accuracy: float = MIN_SHOWN_ACCURACY) -> dict:
    """Pick the operating threshold from a validation score vector.

    Walk the grid from low to high. The first cut whose shown rows are
    at least ``min_accuracy`` correct is the one we keep: it is the
    lowest cut that still meets the bar, so the card shows a hint as
    often as that bar allows.

    A millionth of a point is allowed under the bar so a shown set whose
    accuracy is exactly 80% is not rejected because the mean landed on
    the wrong side of a binary float.

    If no cut makes the bar, keep the cut with the highest shown-set
    accuracy, and on a tie the higher cut. Showing fewer hints is the
    safer failure for a string that will be printed next to a claim.
    If every cut shows nobody (every probability is under 0.40), use
    0.90, the top of the grid.
    """
    grid = []
    chosen = None
    fallback_accuracy = None
    fallback_threshold = None
    for threshold in CONFIDENCE_GRID:
        stats = coverage_stats(is_correct, confidence, threshold)
        accuracy = stats["accuracy"]
        meets = accuracy is not None and accuracy + 1e-9 >= float(min_accuracy)
        stats["meets_target"] = bool(meets)
        grid.append(stats)
        if meets and chosen is None:
            chosen = float(threshold)
        if accuracy is None:
            continue
        better = fallback_accuracy is None or accuracy > fallback_accuracy + 1e-12
        tied = (
            fallback_accuracy is not None
            and abs(accuracy - fallback_accuracy) <= 1e-12
            and float(threshold) > float(fallback_threshold)
        )
        if better or tied:
            fallback_accuracy = accuracy
            fallback_threshold = float(threshold)
    met_target = chosen is not None
    if not met_target:
        chosen = float(fallback_threshold) if fallback_threshold is not None else float(CONFIDENCE_GRID[-1])
    return {
        "threshold": float(chosen),
        "met_target": met_target,
        "min_accuracy": float(min_accuracy),
        "grid": grid,
    }


def choose_confidence_threshold(is_correct, confidence, min_accuracy: float = MIN_SHOWN_ACCURACY) -> float:
    """The threshold alone. Tests check that it lands inside the grid."""
    return float(threshold_decision(is_correct, confidence, min_accuracy)["threshold"])


def classification_numbers(y_true, y_pred, labels) -> dict:
    """Accuracy, macro-F1, per-class precision/recall/F1, confusion matrix.

    Macro-F1 always divides by the full label list. A class with no
    support in this slice scores 0 (``zero_division=0``) and still takes
    its seat. That is harsher than dropping empty classes, and it is
    what makes a year-slice comparable to the full test number: the
    model does not get a higher macro-F1 just because a rare class
    happened to be absent. An empty slice returns null metrics rather
    than letting sklearn divide by zero.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_rows = int(len(y_true))
    if n_rows == 0:
        return {
            "n": 0,
            "accuracy": None,
            "macro_f1": None,
            "per_class": [],
            "confusion_matrix": [],
            "labels": list(labels),
        }
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(labels),
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(labels))
    per_class = []
    for index, name in enumerate(labels):
        per_class.append(
            {
                "label": name,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
        )
    return {
        "n": n_rows,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)
        ),
        "per_class": per_class,
        "confusion_matrix": matrix.astype(int).tolist(),
        "labels": list(labels),
    }


def majority_label(labels, preference: list[str]) -> str:
    """Most common train label. A tie follows Prompt A order.

    The mode is taken on the train split only. Refitting it on 2024
    would turn the baseline into a second tuned model. Prompt A order
    makes a tie independent of which row pandas happens to see first.
    """
    labels = np.asarray(labels)
    values, counts = np.unique(labels, return_counts=True)
    best = int(counts.max())
    tied = {str(value) for value, count in zip(values, counts) if int(count) == best}
    for name in preference:
        if name in tied:
            return name
    return sorted(tied)[0]


def slice_reports(y_true, y_pred, years, forms, labels) -> dict:
    """The same metrics on 2025, 2026, and each form.

    Requested forms come first even if a form has no rows, so the report
    always has Image, Video, and Text. Other forms follow in first-seen
    order.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    years = np.asarray(years)
    forms = np.asarray(forms)
    by_year = {}
    for year in TEST_YEARS:
        mask = years == year
        by_year[str(year)] = classification_numbers(y_true[mask], y_pred[mask], labels)
    seen = []
    for form in list(REQUESTED_FORMS) + [str(value) for value in forms.tolist()]:
        if form not in seen:
            seen.append(form)
    by_form = {}
    for form in seen:
        mask = forms == form
        by_form[form] = classification_numbers(y_true[mask], y_pred[mask], labels)
    return {"by_year": by_year, "by_form": by_form}


def rank_classes(per_class: list[dict]) -> dict:
    """Three highest and three lowest F1 scores.

    Ties break toward the class with more test rows, then the name.
    A rare class with a lucky 1.0 on two rows still ranks above a
    large class with a lower F1; support is only the tie-break, because
    the question is which tricks the model can and cannot separate.
    """
    best = sorted(per_class, key=lambda row: (-row["f1"], -row["support"], row["label"]))
    worst = sorted(per_class, key=lambda row: (row["f1"], -row["support"], row["label"]))
    return {"best": best[:3], "worst": worst[:3]}


def sha256_file(path: Path) -> str:
    """Checksum of the file bytes, not of a decoded column.

    A rebuild that rewrites the parquet with the same labels and a
    different row order would still change this hash. The embedding
    file is not hashed: the task asked for meta.parquet, and hashing
    204 MB on every run is not what that sentence asked for.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_flags(value):
    """Yield flag strings from one cell.

    The parquet stores a numpy array. A bare string is one flag, not a
    sequence of characters. Null and an empty array yield nothing,
    which is the all-negative row the "always no flag" baseline predicts.
    """
    if value is None:
        return
    if isinstance(value, str):
        text = value.strip()
        if text:
            yield text
        return
    try:
        missing = bool(pd.isna(value))
    except (TypeError, ValueError):
        missing = False
    if missing:
        return
    for item in value:
        if item is None:
            continue
        try:
            if bool(pd.isna(item)):
                continue
        except (TypeError, ValueError):
            pass
        text = str(item).strip()
        if text:
            yield text


def flag_matrix(values, flag_names: tuple[str, ...]):
    """Binary matrix in config.RED_FLAGS order, plus a count of unknown strings.

    An unknown string does not grow a twelfth column. A typo in one row
    would otherwise become a class the app cannot show. Duplicates in
    one cell count once: the label is "this flag is present", not "how
    many times Gemini repeated it".
    """
    index = {name: position for position, name in enumerate(flag_names)}
    matrix = np.zeros((len(values), len(flag_names)), dtype=np.int8)
    unknown = 0
    for row_index, value in enumerate(values):
        for flag in iter_flags(value):
            column = index.get(flag)
            if column is None:
                unknown += 1
                continue
            matrix[row_index, column] = 1
    return matrix, unknown


def select_C(train_x, train_y, val_x, val_y, labels):
    """Fit each C on train. Keep the one with the best validation macro-F1.

    The validation year is not in these fits. A later refit on
    train+validation uses the winning C and is a different object, so
    the score that chose C is not a score of the model that saw 2024.
    """
    search = []
    winner = None
    winning_model = None
    for C in C_GRID:
        print(f"fitting C={C} on train", flush=True)
        classifier, info = fit_classifier(C, train_x, train_y)
        predicted, _confidence = predict_labels_and_confidence(classifier, val_x)
        score = classification_numbers(val_y, predicted, labels)
        info["validation_macro_f1"] = score["macro_f1"]
        info["validation_accuracy"] = score["accuracy"]
        search.append(info)
        print(
            f"  C={C} validation macro-F1={score['macro_f1']:.4f} "
            f"accuracy={score['accuracy']:.4f} seconds={info['seconds']}",
            flush=True,
        )
        if winner is None or score["macro_f1"] > winner["validation_macro_f1"] + C_TIE_EPSILON:
            winner = info
            winning_model = classifier
    return winning_model, search, float(winner["C"])


def top_confusions(numbers: dict, limit: int = 8) -> list[dict]:
    """Largest off-diagonal cells, so the write-up can say what is mixed up."""
    labels = numbers["labels"]
    matrix = numbers["confusion_matrix"]
    pairs = []
    for true_index, true_name in enumerate(labels):
        for pred_index, pred_name in enumerate(labels):
            if true_index == pred_index:
                continue
            count = int(matrix[true_index][pred_index])
            if count:
                pairs.append({"n": count, "true": true_name, "predicted": pred_name})
    pairs.sort(key=lambda item: (-item["n"], item["true"], item["predicted"]))
    return pairs[:limit]


def load_aligned():
    """Memory table and vectors, row-aligned, without the article body.

    The two files are not re-sorted and not re-joined. Box 5 wrote them
    in one order. Sorting either side would pair a claim with someone
    else's vector and the model would train on that lie.
    """
    meta_path = config.META_PARQUET_PATH
    emb_path = config.EMB_NPY_PATH
    if not meta_path.is_file() or not emb_path.is_file():
        raise SystemExit(f"missing memory files under {config.MEMORY_DIR}")
    checksum = sha256_file(meta_path)
    meta = pd.read_parquet(meta_path, columns=META_COLUMNS)
    # mmap so a failed shape check does not copy 204 MB first. The three
    # split blocks are copied below and the map is then closed.
    emb = np.load(emb_path, mmap_mode="r")
    if emb.ndim != 2 or emb.shape[1] != 1024:
        raise SystemExit(f"expected emb.npy to be (n, 1024), got {emb.shape}")
    if len(meta) != emb.shape[0]:
        raise SystemExit(
            f"meta rows ({len(meta)}) and emb rows ({emb.shape[0]}) differ; "
            "refusing to guess an alignment"
        )
    return meta, emb, checksum


def split_blocks(meta, emb):
    """Drop unknown labels, cut by year, copy the three feature blocks."""
    print("manipulation_type value counts (before the drop):", flush=True)
    print(meta["manipulation_type"].value_counts(dropna=False).to_string(), flush=True)
    known = meta["manipulation_type"].map(is_known_manipulation_label).to_numpy()
    n_dropped = int((~known).sum())
    dropped_values = meta.loc[~known, "manipulation_type"]
    print(
        f"dropped {n_dropped} rows with an empty or unknown manipulation_type",
        flush=True,
    )
    if n_dropped:
        print(dropped_values.value_counts(dropna=False).to_string(), flush=True)
    # `row` is the position in emb.npy. It is stored as a column because
    # a later filter must not depend on the dataframe index still being
    # that position. Resetting the index and then indexing emb with it
    # would pair each claim with the wrong vector.
    frame = meta.iloc[np.flatnonzero(known)].copy()
    frame["row"] = np.flatnonzero(known)
    frame["split"] = frame["year"].map(assign_split)
    n_excluded = int((frame["split"] == "excluded").sum())
    print(
        f"excluded {n_excluded} rows whose year is outside train/validation/test",
        flush=True,
    )
    frame = frame.loc[frame["split"] != "excluded"].reset_index(drop=True)
    labels = class_order(frame["manipulation_type"].tolist())
    print(f"kept {len(labels)} classes: {labels}", flush=True)
    print("class counts per split:", flush=True)
    counts = pd.crosstab(frame["manipulation_type"], frame["split"])
    counts = counts.reindex(index=labels, columns=["train", "validation", "test"], fill_value=0)
    print(counts.to_string(), flush=True)
    print(counts.sum().to_string(), flush=True)

    def block(name: str):
        part = frame.loc[frame["split"] == name]
        idx = part["row"].to_numpy()
        features = np.ascontiguousarray(emb[idx], dtype=np.float32)
        target = part["manipulation_type"].to_numpy()
        years = part["year"].to_numpy()
        forms = part["form"].to_numpy()
        flags = part["red_flags"].tolist()
        if len(features) != len(target):
            raise RuntimeError(f"{name} features and labels drifted apart")
        return features, target, years, forms, flags

    blocks = {name: block(name) for name in ("train", "validation", "test")}
    split = frame["split"].to_numpy()
    # The dot-product neighbour is only a cosine while rows stay unit
    # length. Record the drift on a stride of the train block. Do not
    # re-normalise: a silent fix would hide a bad memory build, and the
    # logistic regression would then see different numbers from the file.
    train_features = blocks["train"][0]
    stride = max(len(train_features) // 1000, 1)
    norms = np.linalg.norm(train_features[::stride], axis=1)
    max_norm_drift = float(np.max(np.abs(norms - 1.0))) if len(norms) else None
    print(f"train vector norm drift (sample) {max_norm_drift}", flush=True)
    info = {
        "rows_in_memory": int(len(meta)),
        "dropped_unknown_label": n_dropped,
        "dropped_label_values": [str(value) for value in dropped_values.unique().tolist()],
        "excluded_year": n_excluded,
        "train_norm_drift_sample": max_norm_drift,
        "classes_prompt_order": labels,
        "split_counts": {
            "train": int((split == "train").sum()),
            "validation": int((split == "validation").sum()),
            "test": int((split == "test").sum()),
        },
        "class_counts": {
            label: {
                name: int(counts.loc[label, name])
                for name in ("train", "validation", "test")
            }
            for label in labels
        },
    }
    return blocks, labels, info


def evaluate_predictions(y_true, y_pred, years, forms, labels) -> dict:
    overall = classification_numbers(y_true, y_pred, labels)
    slices = slice_reports(y_true, y_pred, years, forms, labels)
    overall["top_confusions"] = top_confusions(overall)
    overall["ranked"] = rank_classes(overall["per_class"])
    return {"overall": overall, **slices}


def fit_red_flags(blocks):
    """One-versus-rest logistic regression for the 11 red flags.

    Same year cut and the same C grid as the trick model. The decision
    at 0.5 is logistic regression's own cut. The task does not ask for
    a second probability gate on flags. ``n_jobs=1`` keeps every flag
    inside this process: OneVsRest would otherwise fork one process per
    flag while another agent is using this folder. The flag list is
    ``config.RED_FLAGS``, not the trick-class list.
    """
    flag_names = tuple(config.RED_FLAGS)
    packed = {}
    unknown = 0
    for name, block in blocks.items():
        matrix, unknown_here = flag_matrix(block[4], flag_names)
        packed[name] = matrix
        unknown += unknown_here
        positives = matrix.sum(axis=0)
        print(
            f"red flags {name}: rows={len(matrix)} unknown_strings_so_far={unknown} "
            f"positives={positives.tolist()}",
            flush=True,
        )
    train_x, val_x = blocks["train"][0], blocks["validation"][0]
    search = []
    winner = None
    for C in C_GRID:
        print(f"red flags: fitting C={C}", flush=True)
        base = make_classifier(C)
        model = OneVsRestClassifier(base, n_jobs=1)
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(train_x, packed["train"])
        elapsed = time.perf_counter() - started
        predicted = model.predict(val_x)
        score = float(
            f1_score(packed["validation"], predicted, average="macro", zero_division=0)
        )
        info = {
            "C": float(C),
            "seconds": round(elapsed, 1),
            "validation_macro_f1": score,
            "warnings": [str(item.message) for item in caught],
        }
        search.append(info)
        print(f"  red flags C={C} validation macro-F1={score:.4f}", flush=True)
        if winner is None or score > winner["validation_macro_f1"] + C_TIE_EPSILON:
            winner = info
            winning = model
    chosen_C = float(winner["C"])
    print(f"red flags: refitting C={chosen_C} on train+validation", flush=True)
    final = OneVsRestClassifier(make_classifier(chosen_C), n_jobs=1)
    x_fit = np.concatenate([train_x, val_x], axis=0)
    y_fit = np.concatenate([packed["train"], packed["validation"]], axis=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        started = time.perf_counter()
        final.fit(x_fit, y_fit)
        elapsed = time.perf_counter() - started
    refit_warnings = [str(item.message) for item in caught]
    test_pred = final.predict(blocks["test"][0])
    y_test = packed["test"]
    per_flag = []
    for index, name in enumerate(flag_names):
        truth = y_test[:, index]
        guess = test_pred[:, index]
        baseline = np.zeros(len(truth), dtype=np.int8)
        # average="binary" returns support=None. The positive count is
        # the test support the table needs; sklearn only fills support
        # when average is None.
        precision, recall, f1, _ignored = precision_recall_fscore_support(
            truth, guess, average="binary", zero_division=0, pos_label=1
        )
        baseline_f1 = float(f1_score(truth, baseline, average="binary", zero_division=0, pos_label=1))
        per_flag.append(
            {
                "flag": name,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "baseline_always_no_f1": baseline_f1,
                "support": int(np.sum(truth)),
                "train_positives": int(packed["train"][:, index].sum()),
                "validation_positives": int(packed["validation"][:, index].sum()),
            }
        )
    macro = float(f1_score(y_test, test_pred, average="macro", zero_division=0))
    baseline_macro = float(
        np.mean([row["baseline_always_no_f1"] for row in per_flag]) if per_flag else 0.0
    )
    PATTERNS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": final,
        "flags": list(flag_names),
        "C": chosen_C,
        "decision_threshold": 0.5,
        "purpose": "Hint only. A red-flag probability is not a verdict.",
    }
    import joblib

    joblib.dump(bundle, REDFLAG_PATH)
    return {
        "status": "ok",
        "path": str(REDFLAG_PATH.relative_to(ROOT)),
        "C": chosen_C,
        "C_search": search,
        "refit_seconds": round(elapsed, 1),
        "refit_warnings": refit_warnings,
        "unknown_flag_strings": int(unknown),
        "test_macro_f1": macro,
        "baseline_always_no_macro_f1": baseline_macro,
        "per_flag": per_flag,
    }


def main() -> None:
    import joblib
    from datetime import datetime

    started = time.perf_counter()
    meta, emb, checksum = load_aligned()
    blocks, labels, info = split_blocks(meta, emb)
    del meta
    del emb

    train_x, train_y, train_years, _train_forms, _train_flags = blocks["train"]
    val_x, val_y, val_years, _val_forms, _val_flags = blocks["validation"]
    test_x, test_y, test_years, test_forms, _test_flags = blocks["test"]
    # The unit tests cover assign_split. This is the same rule on the
    # rows that are about to be fit, so a filter bug cannot train on 2025.
    if len(train_years) and int(np.max(train_years)) > TRAIN_MAX_YEAR:
        raise RuntimeError("train split contains a year after 2023")
    if len(val_years) and not np.all(val_years == VALIDATION_YEAR):
        raise RuntimeError("validation split is not only 2024")
    if len(test_years) and not set(int(year) for year in np.unique(test_years)).issubset(TEST_YEARS):
        raise RuntimeError("test split is not only 2025-2026")

    mode = majority_label(train_y, labels)
    mode_share = float(np.mean(train_y == mode))
    print(f"majority baseline (train mode): {mode} ({mode_share:.3f} of train)", flush=True)
    majority_pred = np.full(len(test_y), mode, dtype=object)

    print("nearest neighbour on test, against train only", flush=True)
    neighbour_pred = nearest_labels(train_x, train_y, test_x)

    train_model, search, chosen_C = select_C(train_x, train_y, val_x, val_y, labels)
    print(f"chosen C={chosen_C}", flush=True)
    val_pred, val_confidence = predict_labels_and_confidence(train_model, val_x)
    decision = threshold_decision(val_pred == val_y, val_confidence)
    chosen_threshold = float(decision["threshold"])
    print(
        f"validation threshold={chosen_threshold} met_80={decision['met_target']}",
        flush=True,
    )

    print(f"refitting C={chosen_C} on train+validation", flush=True)
    x_fit = np.concatenate([train_x, val_x], axis=0)
    y_fit = np.concatenate([train_y, val_y], axis=0)
    final, refit_info = fit_classifier(chosen_C, x_fit, y_fit)
    test_pred, test_confidence = predict_labels_and_confidence(final, test_x)

    model_report = evaluate_predictions(test_y, test_pred, test_years, test_forms, labels)
    majority_report = evaluate_predictions(test_y, majority_pred, test_years, test_forms, labels)
    neighbour_report = evaluate_predictions(
        test_y, neighbour_pred, test_years, test_forms, labels
    )
    test_threshold = {
        "chosen": coverage_stats(test_pred == test_y, test_confidence, chosen_threshold),
        "at_0.6": coverage_stats(test_pred == test_y, test_confidence, ALSO_REPORT_THRESHOLD),
    }
    # The full test grid is cheap once the probabilities exist, and it
    # is the only way to see the chosen cut next to its neighbours
    # without fitting again.
    test_threshold["grid"] = [
        coverage_stats(test_pred == test_y, test_confidence, threshold)
        for threshold in CONFIDENCE_GRID
    ]

    trained_on = datetime.now().astimezone()
    report = {
        "purpose": "Hint for the result card. Not a verdict.",
        "training_date": trained_on.date().isoformat(),
        "training_timestamp": trained_on.isoformat(timespec="seconds"),
        "meta_parquet_sha256": checksum,
        "embedding": "data/memory/emb.npy BGE-M3 unit vectors, 1024-d",
        "features": "embedding only",
        "sklearn": __import__("sklearn").__version__,
        "classes": list(final.classes_),
        "classes_prompt_order": labels,
        "chosen_C": chosen_C,
        "chosen_threshold": chosen_threshold,
        "threshold_met_validation_target": decision["met_target"],
        "C_search": search,
        "refit": refit_info,
        "majority_class": mode,
        "majority_train_share": mode_share,
        "data": info,
        "validation_threshold": decision,
        "test_metrics": {
            "model": model_report,
            "majority": majority_report,
            "nearest_neighbour": neighbour_report,
        },
        "test_threshold": test_threshold,
        "red_flags": {"status": "not_run"},
    }

    PATTERNS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": final,
        "classes": list(final.classes_),
        "threshold": chosen_threshold,
        "C": chosen_C,
        "purpose": "Hint for the result card. Not a verdict. Below threshold, return no hint.",
    }
    joblib.dump(bundle, MODEL_PATH)
    META_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {MODEL_PATH}", flush=True)
    print(f"wrote {META_PATH}", flush=True)

    try:
        report["red_flags"] = fit_red_flags(blocks)
    except Exception as exc:
        traceback.print_exc()
        report["red_flags"] = {
            "status": "skipped",
            "reason": f"{type(exc).__name__}: {exc}",
        }
        if REDFLAG_PATH.exists():
            # A half-written file would look like a model the app could load.
            REDFLAG_PATH.unlink()
        print("red flags skipped", flush=True)
    META_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    model_overall = model_report["overall"]
    print("--- short ---", flush=True)
    print(
        f"test n={model_overall['n']} model acc={model_overall['accuracy']:.4f} "
        f"macroF1={model_overall['macro_f1']:.4f}",
        flush=True,
    )
    print(
        f"majority acc={majority_report['overall']['accuracy']:.4f} "
        f"macroF1={majority_report['overall']['macro_f1']:.4f}",
        flush=True,
    )
    print(
        f"nearest acc={neighbour_report['overall']['accuracy']:.4f} "
        f"macroF1={neighbour_report['overall']['macro_f1']:.4f}",
        flush=True,
    )
    shown = test_threshold["chosen"]
    also = test_threshold["at_0.6"]
    print(
        f"threshold={chosen_threshold} coverage={shown['coverage']} accuracy={shown['accuracy']}",
        flush=True,
    )
    print(f"threshold=0.6 coverage={also['coverage']} accuracy={also['accuracy']}", flush=True)
    print("best", model_overall["ranked"]["best"], flush=True)
    print("worst", model_overall["ranked"]["worst"], flush=True)
    print(f"red_flags {report['red_flags'].get('status')}", flush=True)
    print(f"elapsed_s {time.perf_counter() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
