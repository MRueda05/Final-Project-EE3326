"""Unit tests for cellcheck.basics."""
import pytest

from cellcheck import basics


def test_battery_calculations():
    assert basics.soh_percent(4.5, 5) == pytest.approx(90)
    assert basics.c_rate(10, 5) == pytest.approx(2)
    assert basics.energy_wh(5, 3.7) == pytest.approx(18.5)
    assert basics.charge_time_hours(5, 2, efficiency=1) == pytest.approx(2.5)


@pytest.mark.parametrize(
    ("soh", "expected"),
    [(79.9, "End-of-Life"), (80, "Degraded"), (90, "Healthy")],
)
def test_health_status_thresholds(soh, expected):
    assert basics.health_status(soh) == expected


def test_first_cycle_below_skips_exact_threshold():
    assert basics.first_cycle_below([5, 4, 3.9], 5) == 2


def test_first_cycle_below_returns_none_without_crossing():
    assert basics.first_cycle_below([5, 4], 5) is None


def test_temperature_limits_are_inclusive():
    assert basics.count_temperature_violations([-1, 0, 45, 46]) == 2


def test_status_counts_includes_categories_with_no_matches():
    assert basics.status_counts([90, 95, 80]) == {
        "Healthy": 2,
        "Degraded": 1,
        "End-of-Life": 0,
    }


def test_soh_percent_rejects_zero_nominal_capacity():
    with pytest.raises(ValueError):
        basics.soh_percent(4.5, 0)


def test_charge_time_uses_default_efficiency():
    assert basics.charge_time_hours(3.8, 2) == pytest.approx(2)


@pytest.mark.parametrize(
    ("current_a", "efficiency"),
    [(0, 0.95), (2, 0), (2, 1.01)],
)
def test_charge_time_rejects_invalid_inputs(current_a, efficiency):
    with pytest.raises(ValueError):
        basics.charge_time_hours(5, current_a, efficiency)


def test_health_status_rejects_values_above_120():
    with pytest.raises(ValueError):
        basics.health_status(121)


def test_temperature_violations_use_custom_limits():
    assert basics.count_temperature_violations([4, 5, 30, 31], low=5, high=30) == 2
