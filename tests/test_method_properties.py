# Copyright (c) 2026 Jakub Więckowski

"""
Properties that every ranking method has to satisfy, independently of its
numerical reference example:

- an alternative that is the best one on every criterion is ranked first,
- an alternative that is the worst one on every criterion is ranked last,
- both hold for benefit and cost criteria, so a method that ignores the
  criteria types or ranks in the wrong direction fails.
"""

import numpy as np
import pytest

import pyfdm.methods as methods
from pyfdm.utils import minmax_normalization

# Alternatives A2-A5 of the test matrix. None of them is the worst one on
# every criterion for either orientation of the criteria types.
OTHERS = np.array([
    [5, 4, 3],
    [3, 3, 5],
    [4, 5, 6],
    [6, 6, 4],
], dtype=float)

TYPES = np.array([1, -1, 1])
WEIGHTS = np.array([0.3, 0.3, 0.4])

# Methods whose default settings cannot handle cost criteria and that have
# to be configured for this test.
CONFIGURED = {
    "fMAIRCA": lambda: methods.fMAIRCA(normalization=minmax_normalization),
    "fWSM": lambda: methods.fWSM(normalization=minmax_normalization),
    "fWPM": lambda: methods.fWPM(normalization=minmax_normalization),
}

# fAROMAN reproduces Čubranić-Dobrodolac et al. (2023), where a min-max
# normalization that reverses cost criteria is averaged with a vector
# normalization that does not, so the published method violates dominance.
VIOLATES_DOMINANCE = {
    "fAROMAN": "the published fuzzy AROMAN averages a type-aware and a type-agnostic normalization",
}

# fCOCOSO divides by the smallest weighted sum, which is zero when one
# alternative is the worst one on every criterion.
FAILS_FOR_DOMINATED = {
    **VIOLATES_DOMINANCE,
    "fCOCOSO": "division by the zero minimum weighted sum",
}

METHOD_NAMES = sorted(
    name for name in dir(methods)
    if name.startswith("f") and isinstance(getattr(methods, name), type)
)


def known_failures(failures):
    """Mark the methods with known failures as expected failures.

    Not strict, since a method may still pass for one orientation of the
    criteria types.
    """
    return [
        pytest.param(name, marks=pytest.mark.xfail(strict=False, reason=failures[name]))
        if name in failures else name
        for name in METHOD_NAMES
    ]


def to_tfn(values):
    """Turn crisp values into symmetric TFNs (x - 0.5, x, x + 0.5)."""
    values = np.asarray(values, dtype=float)
    return np.stack([values - 0.5, values, values + 0.5], axis=-1)


def matrix_with(first_row):
    return to_tfn(np.vstack([first_row, OTHERS]))


def best_row(types):
    """Values better than all others on every criterion."""
    return np.where(types == 1, OTHERS.max(axis=0) + 1, OTHERS.min(axis=0) - 1)


def worst_row(types):
    """Values worse than all others on every criterion."""
    return np.where(types == 1, OTHERS.min(axis=0) - 1, OTHERS.max(axis=0) + 1)


def evaluate(name, matrix, types):
    method = CONFIGURED[name]() if name in CONFIGURED else getattr(methods, name)()
    kwargs = {}
    if name == "fRIM":
        # RIM uses a reference ideal instead of the criteria types
        ideal = np.where(types[:, None] == 1, matrix.max(axis=0), matrix.min(axis=0))
        kwargs = {"lower_reference": ideal, "upper_reference": ideal}
    method(matrix, WEIGHTS, types, **kwargs)
    ranking = method.rank()
    if isinstance(ranking, tuple):
        # fVIKOR ranks by S, R and Q; Q is the compromise ranking
        ranking = ranking[-1]
    return np.asarray(ranking)


@pytest.mark.parametrize("orientation", [1, -1], ids=["types", "reversed_types"])
@pytest.mark.parametrize("name", known_failures(VIOLATES_DOMINANCE))
def test_dominant_alternative_is_ranked_first(name, orientation):
    types = orientation * TYPES
    matrix = matrix_with(best_row(types))

    ranking = evaluate(name, matrix, types)

    assert ranking[0] == 1, f"{name} ranked the dominant alternative {ranking[0]}: {ranking}"
    assert np.sum(ranking == 1) == 1, f"{name} ranked other alternatives together with the dominant one: {ranking}"


@pytest.mark.parametrize("orientation", [1, -1], ids=["types", "reversed_types"])
@pytest.mark.parametrize("name", known_failures(FAILS_FOR_DOMINATED))
def test_dominated_alternative_is_ranked_last(name, orientation):
    types = orientation * TYPES
    matrix = matrix_with(worst_row(types))

    ranking = evaluate(name, matrix, types)

    m = matrix.shape[0]
    assert ranking[0] == m, f"{name} ranked the dominated alternative {ranking[0]}: {ranking}"
    assert np.sum(ranking == m) == 1, f"{name} ranked other alternatives together with the dominated one: {ranking}"
