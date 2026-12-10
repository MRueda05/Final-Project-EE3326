"""Tests for the battery models. Author: Marco Rueda."""

import numpy as np
import pandas as pd
import pytest

from cellcheck.models import BatteryCell, BatteryPack, CycleHistory, FleetAnalyzer, LFPCell, NCACell, NMCCell


@pytest.fixture
def history():
    return CycleHistory(pd.DataFrame({
        "cycle": [200, 0, 100],
        "capacity_ah": [4.0, 5.0, 4.5],
        "internal_resistance_mohm": [12, 10, 11],
        "avg_temp_c": [25, 23, 24],
    }))


def test_history_sorts_and_returns_measurements(history):
    assert len(history) == 3
    np.testing.assert_array_equal(history.cycles(), [0, 100, 200])
    np.testing.assert_allclose(history.capacity(), [5, 4.5, 4])
    np.testing.assert_allclose(history.resistance(), [10, 11, 12])
    np.testing.assert_allclose(history.temperatures(), [23, 24, 25])
    assert history.latest()["cycle"] == 200


def test_history_requires_columns():
    with pytest.raises(ValueError):
        CycleHistory(pd.DataFrame({"cycle": [0]}))


def test_cell_rejects_bad_inputs():
    with pytest.raises(TypeError):
        BatteryCell("C01", 5)
    with pytest.raises(ValueError):
        NMCCell("C01", 0)
    cell = NMCCell("C01", 5)
    with pytest.raises(TypeError):
        cell.attach_history({})
    with pytest.raises(RuntimeError):
        cell.current_capacity()


@pytest.mark.parametrize("cell_class,chemistry,voltage,max_temp", [
    (NMCCell, "NMC", 3.7, 45),
    (LFPCell, "LFP", 3.2, 55),
    (NCACell, "NCA", 3.6, 45),
])
def test_cell_chemistry_and_health(cell_class, chemistry, voltage, max_temp, history):
    cell = cell_class("C01", 5.0)
    cell.attach_history(history)
    assert cell.chemistry == chemistry
    assert cell.nominal_voltage_v == voltage
    assert cell.soh() == pytest.approx(80)
    assert cell.status() == "Degraded"
    assert cell.energy_wh() == pytest.approx(4 * voltage)
    assert cell.is_temperature_safe(max_temp)
    assert not cell.is_temperature_safe(max_temp + 1)


def test_pack_uses_weakest_capacity(history):
    cell = NMCCell("C01", 5)
    cell.attach_history(history)
    pack = BatteryPack("pack", [cell, cell], 2, 1)
    assert pack.voltage_v == pytest.approx(7.4)
    assert pack.capacity_ah == pytest.approx(4)
    assert pack.energy_kwh == pytest.approx(0.0296)
    assert pack.weakest_cell() is cell
    assert list(pack) == [cell, cell]
    assert len(pack) == 2


def test_pack_rejects_bad_size_and_mixed_chemistry():
    with pytest.raises(ValueError):
        BatteryPack("pack", [NMCCell("C1", 5)], 2, 1)
    with pytest.raises(ValueError):
        BatteryPack("pack", [NMCCell("C1", 5), LFPCell("C2", 5)], 2, 1)


def test_fleet_factory_ranking_and_attention():
    measurements = pd.DataFrame({
        "cell_id": ["C1", "C2"], "cycle": [0, 0],
        "capacity_ah": [5, 3.5], "internal_resistance_mohm": [10, 12],
        "avg_temp_c": [25, 25],
    })
    metadata = pd.DataFrame({
        "cell_id": ["C1", "C2"], "chemistry": ["NMC", "LFP"],
        "nominal_capacity_ah": [5, 5],
    })
    fleet = FleetAnalyzer.from_dataframes(measurements, metadata)
    assert len(fleet) == 2
    assert fleet["C2"].chemistry == "LFP"
    assert [cell.cell_id for cell in fleet.rank_by_health()] == ["C2", "C1"]
    assert fleet.cells_needing_attention() == ["C2"]
    with pytest.raises(TypeError):
        fleet.add_cell("C3")


def test_cell_predicts_remaining_life():
    cell = NMCCell("C1", 5)
    cell.attach_history(CycleHistory(pd.DataFrame({
        "cycle": [0, 100, 200, 300],
        "capacity_ah": [5.0, 4.9, 4.8, 4.7],
        "internal_resistance_mohm": [10, 11, 12, 13],
        "avg_temp_c": [25, 25, 25, 25],
    })))
    assert cell.predict_rul() == pytest.approx(700)

