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

def test_cells_sort_and_min_use_soh(make_cell):
    a = make_cell(NMCCell, "A", 5.0, [5.0, 4.5])
    b = make_cell(NMCCell, "B", 5.0, [5.0, 3.9])
    d = make_cell(NMCCell, "D", 5.0, [5.0, 4.8])
    assert [c.cell_id for c in sorted([a, b, d])] == ["B", "A", "D"]
    assert min([a, b, d]) is b

