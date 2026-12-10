"""Unit tests for cellcheck.models."""
import pytest

# Author: <Adam>
def test_chemistry_properties_per_subclass():
    cells = [NMCCell("A", 5.0), LFPCell("B", 3.0), NCACell("C", 4.8)]
    assert [c.chemistry for c in cells] == ["NMC", "LFP", "NCA"]
    assert [c.nominal_voltage_v for c in cells] == [3.7, 3.2, 3.6]
    assert [c.max_temp_c for c in cells] == [45, 55, 45]
  
def test_abstract_base_class_cannot_be_instantiated():
    with pytest.raises(TypeError):
        BatteryCell("X", 5.0)

def test_battery_cell_validation_errors():
    with pytest.raises(ValueError):
        NMCCell("A", 0)
    cell = NMCCell("A", 5.0)
    with pytest.raises(RuntimeError):                          # no history attached yet
        cell.current_capacity()
    with pytest.raises(TypeError):                             # a plain DataFrame is not a CycleHistory
        cell.attach_history(pd.DataFrame())
