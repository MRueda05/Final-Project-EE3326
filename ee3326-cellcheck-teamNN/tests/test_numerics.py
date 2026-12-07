"""Unit tests for cellcheck.numerics."""

import numpy as np
import pytest

from cellcheck import numerics


def test_rolling_median():
    result = numerics.rolling_median([1, 5, 2, 8, 3], 3)
    np.testing.assert_array_equal(result, [2, 5, 3])


@pytest.mark.parametrize("window", [0, 4])
def test_rolling_median_rejects_invalid_window(window):
    with pytest.raises(ValueError):
        numerics.rolling_median([1, 2, 3], window)


def test_zscore_outliers_finds_outlier():
    result = numerics.zscore_outliers([0, 0, 0, 10], z=1)
    np.testing.assert_array_equal(result, [False, False, False, True])


def test_zscore_outliers_handles_flat_signal():
    result = numerics.zscore_outliers([4, 4, 4])
    np.testing.assert_array_equal(result, [False, False, False])


def test_fit_degradation_for_straight_line():
    result = numerics.fit_degradation(
        [0, 1, 2], [5, 4.5, 4], degree=1
    )
    np.testing.assert_allclose(result, [-0.5, 5], atol=1e-10)


def test_predict_eol_cycle():
    # Capacity = 5 - 0.001 * cycle. EOL is 4 Ah.
    result = numerics.predict_eol_cycle([-0.001, 5], nominal_ah=5)
    assert result == pytest.approx(1000)


def test_predict_eol_cycle_returns_nan_without_positive_root():
    result = numerics.predict_eol_cycle([0.001, 5], nominal_ah=5)
    assert np.isnan(result)


def test_predict_eol_cycle_does_not_modify_coefficients():
    coefficients = [-0.001, 5]
    numerics.predict_eol_cycle(coefficients, nominal_ah=5)
    assert coefficients == [-0.001, 5]


def test_remaining_useful_life():
    result = numerics.remaining_useful_life(
        [0, 100, 200], [5, 4.9, 4.8], nominal_ah=5, degree=1
    )
    assert result == pytest.approx(800)


def test_remaining_useful_life_is_zero_past_eol():
    result = numerics.remaining_useful_life(
        [0, 500, 1500], [5, 4.5, 3.5], nominal_ah=5, degree=1
    )
    assert result == pytest.approx(0)
