"""Split and hint rules for the trick model, on synthetic rows.

Nothing here reads ``data/``. The memory files are gitignored, and the
rules that must not leak a future year into training are pure functions
of the year and of a probability vector. The real fit is
``scripts/train_trick_model.py``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load():
    # scripts/ is not a package. Loading the file must not fit a model
    # and must not open the parquet. main() is behind __name__.
    name = "train_trick_model"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "train_trick_model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


model = _load()


def test_split_never_puts_2025_or_later_in_training():
    for year in range(2025, 2036):
        assert model.assign_split(year) != "train"
    assert model.assign_split(2023) == "train"
    assert model.assign_split(2016) == "train"
    assert model.assign_split(2024) == "validation"
    assert model.assign_split(2025) == "test"
    assert model.assign_split(2026) == "test"
    # A year the task did not name is not pushed into train either.
    assert model.assign_split(2027) == "excluded"
    assert model.assign_split(float("nan")) == "excluded"

    years = np.array([2019, 2023, 2024, 2025, 2026, 2027])
    names = np.array([model.assign_split(int(year)) for year in years])
    train_years = years[names == "train"]
    assert len(train_years) > 0
    assert int(train_years.max()) <= 2023
    assert not np.any(train_years >= 2025)


def test_threshold_search_returns_a_value_in_range():
    # Six wrong guesses at confidence 0.50, four correct at 0.70.
    # At 0.40, 0.45 and 0.50 every row is shown and accuracy is 0.40.
    # From 0.55 upward only the four correct rows remain, so the lowest
    # cut that clears 80% is 0.55.
    is_correct = np.array([False] * 6 + [True] * 4)
    confidence = np.array([0.50] * 6 + [0.70] * 4)
    chosen = model.choose_confidence_threshold(is_correct, confidence)
    assert chosen == 0.55
    assert chosen in model.CONFIDENCE_GRID
    assert 0.40 <= chosen <= 0.90

    # Nothing reaches 80%. The value must still be inside the grid.
    # Every cut has the same accuracy, so the safer (higher) cut wins.
    weak = model.choose_confidence_threshold(
        np.array([True, False, False, False]),
        np.array([0.99, 0.99, 0.99, 0.99]),
    )
    assert weak in model.CONFIDENCE_GRID
    assert 0.40 <= weak <= 0.90
    assert weak == 0.90


def test_predictions_below_the_threshold_return_no_hint():
    classes = ["Fabricated", "Out of context"]
    # 0.55 is the top probability and it is under 0.60, so the card
    # stays quiet. The function must not fall back to the argmax.
    assert model.hint_label([0.45, 0.55], classes, threshold=0.60) is None
    # Equal to the cut is shown. The search counted those rows as shown.
    assert model.hint_label([0.40, 0.60], classes, threshold=0.60) == "Out of context"
    assert model.hint_label([0.90, 0.10], classes, threshold=0.60) == "Fabricated"


def test_unknown_labels_drop_and_other_is_kept():
    assert not model.is_known_manipulation_label(None)
    assert not model.is_known_manipulation_label("")
    assert not model.is_known_manipulation_label("   ")
    assert not model.is_known_manipulation_label("Unknown")
    assert not model.is_known_manipulation_label("n/a")
    # "Other" is a Prompt A class. Dropping it would hide a real bucket.
    assert model.is_known_manipulation_label("Other")
    assert model.is_known_manipulation_label("Out of context")


def test_nearest_neighbour_chunks_match_the_full_dot():
    # Tiny on purpose. This checks the chunk loop against one dense dot
    # on a toy matrix. It is not the memory, and it is not N × N over
    # the archive.
    generator = np.random.default_rng(0)
    train = generator.normal(size=(6, 4)).astype(np.float32)
    train /= np.linalg.norm(train, axis=1, keepdims=True)
    query = generator.normal(size=(5, 4)).astype(np.float32)
    query /= np.linalg.norm(query, axis=1, keepdims=True)
    labels = np.array(["a", "b", "c", "a", "b", "c"], dtype=object)
    got = model.nearest_labels(train, labels, query, chunk_rows=2)
    expected = labels[np.argmax(query @ train.T, axis=1)]
    assert list(got) == list(expected)


def test_logistic_constructor_fits_three_classes_without_multi_class():
    # The installed sklearn removed multi_class. This locks the call the
    # training script ships: lbfgs, balanced, a probability row that
    # sums to one.
    features = np.array(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.1, 0.2], [0.8, 0.1]],
        dtype=float,
    )
    target = np.array(["a", "b", "c", "a", "b", "c"])
    classifier = model.make_classifier(C=1.0)
    classifier.fit(features, target)
    assert set(classifier.classes_) == {"a", "b", "c"}
    probabilities = classifier.predict_proba(features[:1])
    assert probabilities.shape == (1, 3)
    assert abs(float(probabilities.sum()) - 1.0) < 1e-6
