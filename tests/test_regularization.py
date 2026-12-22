"""Regression checks for the optional Shannon objectives and public API."""

import numpy as np
import pytest
import ctmap

# Unequal masses and three types distinguish normalized and raw entropy.
COUNTS = np.array(
    [
        [60, 0, 0],
        [50, 1, 0],
        [55, 0, 0],
        [0, 27, 1],
        [0, 20, 2],
        [1, 35, 0],
        [62, 0, 1],
        [10, 5, 2],
        [30, 1, 0],
        [64, 2, 0],
        [12, 30, 2],
    ]
)
TYPES = list("AAABBBACABB")


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (
            "entropy",
            [[0.15379047, 0.76385593, 0.08235363], [0.8832196, 0.07339247, 0.04338783]],
        ),
        (
            "entropy_floor",
            [[0.12512937, 0.819235, 0.05563551], [0.90612966, 0.06163809, 0.03223219]],
        ),
    ],
)
def test_original_jax_profiles(mode, expected):
    result = ctmap.fit_counts(
        COUNTS,
        TYPES,
        n_components=2,
        seed=7,
        alpha=70,
        regularization=mode,
        entropy_floor=0.78,
        max_iter=6,
        m_step_iter=70,
    )
    assert result.regularization == mode
    assert result.hill_floor is None
    assert result.entropy_floor == (0.78 if mode == "entropy_floor" else None)
    np.testing.assert_allclose(result.profiles, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize(
    ("mode", "canonical"),
    [
        ("shannon", "entropy"),
        ("shannon_floor", "entropy_floor"),
        ("simpson_floor", "hill_floor"),
        (None, "none"),
    ],
)
def test_aliases_and_coordinate_input(mode, canonical):
    options = dict(n_components=2, n_neighbors=3, max_iter=2, pilot_iter=1, m_step_iter=5)
    result = ctmap.fit(np.arange(len(TYPES))[:, None], TYPES, regularization=mode, **options)
    assert result.regularization == canonical
    if canonical == "none":
        assert result.alpha == 0
    else:
        assert result.alpha > 0
    if canonical == "entropy_floor":
        assert result.entropy_floor == 0.30


def test_zero_entropy_floor_has_no_penalty():
    options = dict(n_components=2, max_iter=2, m_step_iter=12)
    a = ctmap.fit_counts(
        COUNTS, TYPES, **options, regularization="entropy_floor", entropy_floor=0, alpha=70
    )
    b = ctmap.fit_counts(COUNTS, TYPES, **options, regularization="none")
    np.testing.assert_allclose(a.profiles, b.profiles, atol=1e-6)


@pytest.mark.parametrize("threshold", [-0.1, 1.01, np.nan])
def test_invalid_entropy_floor(threshold):
    with pytest.raises(ValueError, match="entropy_floor"):
        ctmap.fit_counts(
            COUNTS,
            TYPES,
            n_components=2,
            regularization="entropy_floor",
            entropy_floor=threshold,
        )


def test_no_silent_fallback():
    with pytest.raises(ValueError, match="regularization"):
        ctmap.fit_counts(COUNTS, TYPES, n_components=2, regularization="unknown")
