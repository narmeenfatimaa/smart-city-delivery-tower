"""Group metadata, default twist parameters, and stamping utilities for CS-370 OEL."""

from oel_instance import stamp as _oel_stamp

MEMBERS = [
    ("Narmeen Fatima", "504271"),
    ("Usaid Rauf", "534737"),
    ("Faique Mustafa", "534731"),
]

CMS_IDS = [cms for _, cms in MEMBERS]

# Risk-zone layout: the city is cut into ZONES_PER_SIDE x ZONES_PER_SIDE zones (zone id = row * k + col).
# Change it here (or `set ZONES_PER_SIDE=4`) and risk.py / simulator.py / integration.py / app.py follow.
import os as _os
ZONES_PER_SIDE = int(_os.getenv("ZONES_PER_SIDE", "3"))
N_ZONES = ZONES_PER_SIDE ** 2

# Default parameters for assigned twists + proposed 3rd twist (overridable at viva via CLI)
DEFAULT_NUM_TELEPORTS = 3
DEFAULT_TELEPORT_COST = 4.0
DEFAULT_TOLL_DENSITY = 0.14
DEFAULT_TOLL_BUDGET = 4
DEFAULT_DRAG_ALPHA = 0.25

PROPOSED_TWIST_NAME = "cargo_weight_energy_drag"
PROPOSED_TWIST_DESCRIPTION = (
    "Cargo-Weight Energy Drag: Each undelivered parcel carried aboard the autonomous delivery "
    "agent adds payload mass that increases propulsion energy cost on every action. When carrying "
    "u undelivered parcels, any grid move onto a cell with base terrain cost c_base (or a teleport "
    "jump with base cost c_tp) incurs an effective traversal cost of c_base * (1 + alpha * u) "
    "with drag coefficient alpha = 0.25. Delivering a parcel immediately reduces u by 1 for all "
    "subsequent actions, making total route cost strictly dependent on delivery order and "
    "rewarding routes that shed mass early."
)


def get_stamp() -> str:
    """Return the mandatory identification line containing full names and CMS IDs."""
    return _oel_stamp(MEMBERS)
