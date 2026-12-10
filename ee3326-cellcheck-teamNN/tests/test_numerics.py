"""Unit tests for cellcheck.numerics."""
import pytest

import numpy as np
from cellcheck.numerics import (
    capacity_fade_rate,
    fit_polynomial,
    moving_average,
    remaining_useful_life,
    smooth_capacity,
)


# Author: Asaiah Hubbard
def test_rolling_median_window_and_errors():
    out = rolling_median([1.0, 2.0, 3.0, 4.0], window=2)
    print("   rolling_median([1,2,3,4], window=2) =", out, "(expected [1.5 2.5 3.5])")
    assert np.allclose(out, [1.5, 2.5, 3.5])
    check_raises(ValueError, rolling_median, [1.0, 2.0], window=0)
    check_raises(ValueError, rolling_median, [1.0, 2.0], window=5)


# Author: Asaiah Hubbard
def test_zscore_outliers_flags_spike():
    x = np.array([5.0] * 20 + [9.0])
    mask = zscore_outliers(x)
    print("   outliers flagged:", int(mask.sum()), "| last value flagged:", bool(mask[-1]), "(expected 1 / True)")
    assert mask.sum() == 1
    assert mask[-1]


# Author: Asaiah Hubbard
def test_fit_degradation_recovers_line():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([1.0, 3.0, 5.0])
    coeffs = fit_degradation(x, y, degree=1)
    print("   coefficients:", coeffs, "(expected [2. 1.], i.e. y = 2x + 1)")
    assert np.allclose(coeffs, [2.0, 1.0])


# Author: Asaiah Hubbard
def test_predict_eol_cycle_linear():
    # capacity = 5.0 - 0.02 * cycle  ->  reaches 80 % of 5.0 Ah (4.0 Ah) at cycle 50
    eol = predict_eol_cycle([-0.02, 5.0], nominal_ah=5.0)
    print("   predicted EOL cycle:", eol, "(expected 50.0)")
    assert close(eol, 50.0)


# Author: Asaiah Hubbard
def test_remaining_useful_life():
    cycles = np.array([0, 100, 200])
    caps = np.array([5.0, 4.5, 4.0])
    rul = remaining_useful_life(cycles, caps, nominal_ah=5.0, threshold_pct=80)
    print("   RUL:", rul, "cycles (expected 0: capacity is already at the 80 % line of 4.0 Ah)")
    assert close(rul, 0.0)


# Author: Marco Rueda
def test_rolling_median_sliding_windows():
    from cellcheck.numerics import rolling_median

    result = rolling_median([1, 5, 2, 8, 3], 3)
    np.testing.assert_array_equal(result, [2, 5, 3])


# Author: Marco Rueda
def test_predict_eol_cycle_without_positive_root():
    from cellcheck.numerics import predict_eol_cycle

    result = predict_eol_cycle([0.001, 5], nominal_ah=5)
    assert np.isnan(result)

# Author: Marco Rueda
def test_zscore_outliers_constant_signal():
    from cellcheck.numerics import zscore_outliers

    result = zscore_outliers([4, 4, 4])
    np.testing.assert_array_equal(result, [False, False, False])
