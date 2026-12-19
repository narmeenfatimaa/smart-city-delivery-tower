"""schedule_interface.py -- the plug-in point for Person 2's CSP scheduler (Task 2).

Person 2 only has to provide a function with EXACTLY this signature and register it:

    def generate_schedule(parcels: List[Parcel], vehicles: List[Vehicle], disruption: Optional[dict] = None) -> Schedule

    from schedule_interface import register_scheduler
    register_scheduler(my_csp_generate_schedule)        # simulator.py now uses the CSP instead of the mock

Contract
--------
Parcel  : pid, stop (r,c), tw_start, tw_end (inclusive slots), special in {None,'hazmat','fragile',...}
Vehicle : vid, capacity (parcels per vehicle per slot), capabilities, unavailable_slots (e.g. breakdown)
disruption (None for the day's first schedule, otherwise a dict):
    {"type": "vehicle_breakdown"|"depot_outage"|"rival_swarm", "slot": <current slot = earliest usable slot>,
     "target": <event target from the instance>, "blocked_slots": [slots in which the depot cannot be used]}
    Only still-undelivered parcels are passed on a reschedule.  A parcel whose window already expired may only be
    scheduled late; schedulers should still place it as soon as possible rather than drop it.
Return  : Schedule(assignment={pid: (vid, slot)}, unassigned=[pids]); one (vid, slot) pair = one delivery trip.
Constants (horizon_slots, charging_bays, ...) come from oel_bridge.get_bridge().ext.
Travel-time rule 2(d): use oel_bridge.cost(a, b).
The mock below is a greedy earliest-deadline-first scheduler that honours windows, capabilities, capacity, depot
bays and unavailability -- good enough to run Task 4 standalone, NOT a CSP.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

import oel_bridge as ob

Cell = Tuple[int, int]


@dataclass
class Parcel:
    pid: int
    stop: Cell
    tw_start: int
    tw_end: int
    special: Optional[str] = None


@dataclass
class Vehicle:
    vid: int
    capacity: int
    capabilities: List[str]
    unavailable_slots: Set[int] = field(default_factory=set)


@dataclass
class Schedule:
    assignment: Dict[int, Tuple[int, int]] = field(default_factory=dict)
    unassigned: List[int] = field(default_factory=list)
    solver: str = "mock-greedy-EDF"

    def trips(self) -> Dict[Tuple[int, int], List[int]]:
        out: Dict[Tuple[int, int], List[int]] = {}
        for pid, (vid, slot) in self.assignment.items():
            out.setdefault((vid, slot), []).append(pid)
        return out


def mock_generate_schedule(parcels: List[Parcel], vehicles: List[Vehicle], disruption: Optional[dict] = None) -> Schedule:
    ext = ob.get_bridge().ext
    H, bays = int(ext["horizon_slots"]), int(ext["charging_bays"])
    cur = int(disruption["slot"]) if disruption else 0
    blocked = set(disruption.get("blocked_slots", [])) if disruption else set()
    load: Dict[Tuple[int, int], int] = {}
    depot: Dict[int, Set[int]] = {}
    sch = Schedule()
    for p in sorted(parcels, key=lambda p: (p.tw_end, p.tw_start, p.pid)):
        lo = max(cur, p.tw_start)
        slots = list(range(lo, p.tw_end + 1)) or list(range(cur, H))       # expired window -> best-effort late slot
        best = None
        for t in slots:
            if t in blocked:
                continue
            for v in vehicles:
                if t in v.unavailable_slots or load.get((v.vid, t), 0) >= v.capacity:
                    continue
                if p.special and p.special not in v.capabilities:
                    continue
                used = depot.setdefault(t, set())
                if v.vid not in used and len(used) >= bays:
                    continue
                key = (0 if (v.vid, t) in load else 1, t, v.vid)           # join an existing trip first, then earliest
                if best is None or key < best[0]:
                    best = (key, v.vid, t)
        if best is None:
            sch.unassigned.append(p.pid)
            continue
        _, vid, t = best
        sch.assignment[p.pid] = (vid, t)
        load[(vid, t)] = load.get((vid, t), 0) + 1
        depot.setdefault(t, set()).add(vid)
    return sch


_REG: Dict[str, Callable] = {"fn": mock_generate_schedule}


def register_scheduler(fn: Callable) -> None:
    """Person 2 calls this once to replace the mock with the real CSP solver."""
    _REG["fn"] = fn


def generate_schedule(parcels: List[Parcel], vehicles: List[Vehicle], disruption: Optional[dict] = None) -> Schedule:
    return _REG["fn"](parcels, vehicles, disruption)
