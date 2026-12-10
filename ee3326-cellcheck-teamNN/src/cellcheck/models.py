"""Part E: object-oriented battery model.

Implementation by Marco Rueda, based on the project notebook's specifications.
"""

from abc import ABC, abstractmethod

from .basics import energy_wh, health_status, soh_percent
from .numerics import remaining_useful_life


class CycleHistory:
    """Store a cell's cycle measurements in chronological order."""

    REQUIRED = ("cycle", "capacity_ah", "internal_resistance_mohm", "avg_temp_c")

    def __init__(self, df):
        missing = [column for column in self.REQUIRED if column not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(missing)}")
        self.df = df.sort_values("cycle").reset_index(drop=True).copy()

    def __len__(self):
        return len(self.df)

    def cycles(self):
        """Return cycle numbers."""
        return self.df["cycle"].to_numpy()

    def capacity(self):
        """Return measured capacities in ampere-hours."""
        return self.df["capacity_ah"].to_numpy(dtype=float)

    def resistance(self):
        """Return internal resistance measurements in milliohms."""
        return self.df["internal_resistance_mohm"].to_numpy(dtype=float)

    def temperatures(self):
        """Return average temperatures in degrees Celsius."""
        return self.df["avg_temp_c"].to_numpy(dtype=float)

    def latest(self):
        """Return the most recent measurement as a dictionary."""
        return self.df.iloc[-1].to_dict()


class BatteryCell(ABC):
    """Abstract lithium-ion cell with an optional measurement history."""

    def __init__(self, cell_id, nominal_capacity_ah):
        if nominal_capacity_ah <= 0:
            raise ValueError("nominal_capacity_ah must be positive")
        self.cell_id = cell_id
        self.nominal_capacity_ah = nominal_capacity_ah
        self.history = None

    @property
    @abstractmethod
    def chemistry(self):
        """Cell chemistry name."""

    @property
    @abstractmethod
    def nominal_voltage_v(self):
        """Nominal voltage in volts."""

    @property
    @abstractmethod
    def max_temp_c(self):
        """Maximum safe temperature in degrees Celsius."""

    def attach_history(self, history):
        """Attach a CycleHistory to this cell."""
        if not isinstance(history, CycleHistory):
            raise TypeError("history must be a CycleHistory")
        self.history = history

    def current_capacity(self):
        """Return the most recent capacity in ampere-hours."""
        if self.history is None:
            raise RuntimeError("cell has no history")
        return float(self.history.capacity()[-1])

    def soh(self):
        """Return state of health as a percentage."""
        return soh_percent(self.current_capacity(), self.nominal_capacity_ah)

    def status(self):
        """Return the health classification."""
        return health_status(self.soh())

    def energy_wh(self):
        """Return estimated energy in watt-hours."""
        return energy_wh(self.current_capacity(), self.nominal_voltage_v)

    def is_temperature_safe(self, temp_c):
        """Return whether temperature falls within the cell's safe range."""
        return 0 <= temp_c <= self.max_temp_c

    def predict_rul(self, threshold_pct=80):
        """Predict cycles remaining before the requested health threshold."""
        if self.history is None:
            raise RuntimeError("cell has no history")
        return remaining_useful_life(
            self.history.cycles(), self.history.capacity(),
            self.nominal_capacity_ah, threshold_pct,
        )

    def __repr__(self):
        return f"{type(self).__name__}({self.cell_id!r}, {self.nominal_capacity_ah} Ah)"

    def __lt__(self, other):
        if not isinstance(other, BatteryCell):
            return NotImplemented
        return self.soh() < other.soh()


class NMCCell(BatteryCell):
    """Nickel-manganese-cobalt cell, following the provided example."""

    @property
    def chemistry(self):
        return "NMC"

    @property
    def nominal_voltage_v(self):
        return 3.7

    @property
    def max_temp_c(self):
        return 45


class LFPCell(BatteryCell):
    """Lithium-iron-phosphate cell."""

    @property
    def chemistry(self):
        return "LFP"

    @property
    def nominal_voltage_v(self):
        return 3.2

    @property
    def max_temp_c(self):
        return 55


class NCACell(BatteryCell):
    """Nickel-cobalt-aluminium cell."""

    @property
    def chemistry(self):
        return "NCA"

    @property
    def nominal_voltage_v(self):
        return 3.6

    @property
    def max_temp_c(self):
        return 45


class BatteryPack:
    """A series-parallel pack of cells with the same chemistry."""

    def __init__(self, name, cells, series, parallel):
        cells = list(cells)
        if series <= 0 or parallel <= 0 or len(cells) != series * parallel:
            raise ValueError("cell count must match positive series and parallel sizes")
        if len({cell.chemistry for cell in cells}) > 1:
            raise ValueError("all cells must have the same chemistry")
        self.name = name
        self.cells = cells
        self.series = series
        self.parallel = parallel

    @property
    def voltage_v(self):
        """Return the nominal pack voltage."""
        return self.series * self.cells[0].nominal_voltage_v

    @property
    def capacity_ah(self):
        """Return the pack capacity limited by the weakest cell."""
        return self.parallel * min(cell.current_capacity() for cell in self.cells)

    @property
    def energy_kwh(self):
        """Return nominal pack energy in kilowatt-hours."""
        return self.voltage_v * self.capacity_ah / 1000

    def weakest_cell(self):
        """Return the cell with the lowest state of health."""
        return min(self.cells)

    def __len__(self):
        return len(self.cells)

    def __iter__(self):
        return iter(self.cells)


class FleetAnalyzer:
    """Manage and compare battery cells by identifier."""

    def __init__(self):
        self.cells = {}

    def add_cell(self, cell):
        """Add or replace a cell in the fleet."""
        if not isinstance(cell, BatteryCell):
            raise TypeError("cell must be a BatteryCell")
        self.cells[cell.cell_id] = cell

    def __len__(self):
        return len(self.cells)

    def __getitem__(self, cell_id):
        return self.cells[cell_id]

    def rank_by_health(self):
        """Return cells ordered from weakest to healthiest."""
        return sorted(self.cells.values())

    def cells_needing_attention(self):
        """Return sorted identifiers of cells that are not healthy."""
        return sorted(cid for cid, cell in self.cells.items() if cell.status() != "Healthy")

    @classmethod
    def from_dataframes(cls, clean_df, cells_df):
        """Build a fleet from cleaned measurements and cell metadata."""
        factory = {"NMC": NMCCell, "LFP": LFPCell, "NCA": NCACell}
        fleet = cls()
        for _, info in cells_df.iterrows():
            cell = factory[info["chemistry"]](info["cell_id"], float(info["nominal_capacity_ah"]))
            cell.attach_history(CycleHistory(clean_df[clean_df["cell_id"] == info["cell_id"]]))
            fleet.add_cell(cell)
        return fleet

