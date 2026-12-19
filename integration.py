"""integration.py -- the glue between Person 1 (planner / rival / risk / simulator) and Person 2 (CSP / dispatcher / UI).

1. csp_schedule / use_csp()   : plugs scheduler.generate_schedule (backtracking+MRV+FC) into simulator.py
2. live_tools()               : the four dispatcher tools (plan_route, simulate, reschedule, query_risk) backed by real code
3. write_snapshots()          : JSON files the Streamlit dashboard shows (risk, rival, routes)
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np

import oel_bridge as ob
from config import ZONES_PER_SIDE
import risk as rk
import rival as rv
import schedule_interface as si
import scheduler as csp
import simulator as sim

STATS = {"csp_calls": 0, "csp_success": 0, "mock_fallbacks": 0, "cache_hits": 0}
_CACHE: Dict[str, si.Schedule] = {}


# ============================================================================ 1. CSP <-> simulator
def csp_schedule(parcels: List[si.Parcel], vehicles: List[si.Vehicle], disruption: Optional[dict] = None) -> si.Schedule:
    """Adapter: simulator types -> scheduler.generate_schedule -> simulator Schedule.

    * windows are clamped to the current slot (a parcel can no longer be delivered in the past);
      a parcel whose window already expired gets [now, end of day] so it is delivered late, not dropped;
    * vehicles that are broken for the rest of the day are not offered to the CSP;
    * if the CSP finds no solution (timeout / infeasible after a disruption) the greedy mock is used and counted.
    """
    br = ob.get_bridge()
    H = int(br.ext["horizon_slots"])
    cur = int(disruption["slot"]) if disruption else 0
    veh = [v for v in vehicles if not set(range(cur, H)) <= v.unavailable_slots]
    pd_ = [{"id": str(p.pid), "destination": tuple(p.stop), "parcel_class": p.special or "standard", "weight": 1,
            "window_start": max(p.tw_start, cur), "window_end": p.tw_end if p.tw_end >= cur else H - 1} for p in parcels]
    vd = [{"id": v.vid, "capacity": v.capacity, "capabilities": list(v.capabilities)} for v in veh]
    dis = {k: disruption[k] for k in ("type", "target", "slot")} if disruption else None
    key = json.dumps([pd_, vd, dis], sort_keys=True, default=str)
    if key in _CACHE:                                    # C1 and C2 ask the identical question
        STATS["cache_hits"] += 1
        return _CACHE[key]
    STATS["csp_calls"] += 1
    csp.set_cost_function(br.cost)                       # Person 2 constraint (d) now uses OEL cost(a, b)
    out = csp.generate_schedule(pd_, vd, dis)
    relaxed = 0
    if not out["success"] and dis and dis["type"] == "depot_outage":
        # Hard windows that close inside the blocked slots are infeasible (e.g. a hazmat parcel when the only other
        # capable vehicle is broken).  Relax ONLY those windows to 'deliver late' and let the CSP solve again.
        last_blocked = cur + int(dis["target"]) - 1
        for p in pd_:
            if p["window_end"] <= last_blocked:
                p["window_end"], relaxed = H - 1, relaxed + 1
        out = csp.generate_schedule(pd_, vd, dis)
    if out["success"]:
        STATS["csp_success"] += 1
        STATS["relaxed_parcels"] = STATS.get("relaxed_parcels", 0) + relaxed
        sched = si.Schedule({int(k): (int(v[0]), int(v[1])) for k, v in out["assignments"].items()}, [],
                            "CSP backtracking+MRV+forward-checking" + (f" (+{relaxed} expired windows relaxed)" if relaxed else ""))
    else:
        STATS["mock_fallbacks"] += 1
        sched = si.mock_generate_schedule(parcels, vehicles, disruption)
        sched.solver = "mock-fallback (CSP: " + out["message"] + ")"
    _CACHE[key] = sched
    return sched


def use_csp() -> None:
    si.register_scheduler(csp_schedule)


# ============================================================================ 2. dispatcher tools
_STATE: dict = {}


def regions(k: int = ZONES_PER_SIDE) -> dict:
    """Named zone groups for a k x k zone grid (zone id = row * k + col)."""
    return {"north": [c for c in range(k)], "south": [(k - 1) * k + c for c in range(k)],
            "west": [r * k for r in range(k)], "east": [r * k + k - 1 for r in range(k)], "all": list(range(k * k))}


REGIONS = regions(ZONES_PER_SIDE)          # kept for backwards compatibility


def risk_model() -> rk.RiskModel:
    if "model" not in _STATE:
        cpts, _ = rk.learn_cpts(rk.simulate_worlds(10000, np.random.default_rng(2024)))
        _STATE["model"] = rk.RiskModel(ob.get_bridge(), cpts)
    return _STATE["model"]


def live_context(conditions: Optional[dict] = None, zones: Optional[List[int]] = None) -> rk.Context:
    """'Right now' = day 0, slot 3 of the simulator, optionally overridden by the dispatcher's conditions."""
    ctx = sim.make_day(0, ob.get_bridge())[1].ctx(3)
    if conditions:
        w = conditions.get("weather", rk.STATES["weather"][ctx.weather])
        r = conditions.get("rush_hour", rk.STATES["rush_hour"][ctx.rush])
        ev, wk = set(ctx.event_zones), set(ctx.works_zones)
        zs = zones or list(range(risk_model().zones ** 2))
        if "public_event" in conditions:
            (ev.update if conditions["public_event"] == "event" else ev.difference_update)(zs)
        if "roadworks" in conditions:
            (wk.update if conditions["roadworks"] == "works" else wk.difference_update)(zs)
        ctx = rk.Context(int(w == "rain"), int(r == "rush"), frozenset(ev), frozenset(wk))
    return ctx


def tool_query_risk(location: str, conditions: Optional[dict] = None) -> dict:
    m = risk_model()
    zones = regions(m.zones)[location.strip().lower().replace(" corridor", "")]
    ctx = live_context(conditions, zones)
    p = {z: round(m.p_zone(ctx, z), 4) for z in range(m.zones ** 2)}
    return {"location": location, "mean_P_delay": round(float(np.mean([p[z] for z in zones])), 4),
            "zones": {z: p[z] for z in zones}, "cost_multiplier": round(1 + m.lam * float(np.mean([p[z] for z in zones])), 3),
            "context": {"weather": rk.STATES["weather"][ctx.weather], "rush_hour": rk.STATES["rush_hour"][ctx.rush],
                        "event_zones": sorted(ctx.event_zones), "roadworks_zones": sorted(ctx.works_zones)},
            "source": "pgmpy exact inference on the CPTs learned by counting"}


def tool_plan_route(start: list, goals: list, risk_aware: bool = False) -> dict:
    br, m = ob.get_bridge(), risk_model()
    ov = m.cost_override(live_context()) if risk_aware else None
    r = br.plan(tuple(start), [tuple(g) for g in goals], ov)
    return {"risk_aware": risk_aware, "cells": [list(c) for c in r.cells], "length": len(r.cells), "planner_cost": round(r.cost, 2),
            "plain_cost": round(r.base_cost, 2), "delivery_order": [list(c) for c in r.order], "nodes_expanded": r.nodes_expanded}


def tool_simulate(days: int, configuration: str = "C1") -> dict:
    br, m, agent = ob.get_bridge(), risk_model(), sim.load_agent()
    rows = [sim.run_day(configuration, d, br, m, agent) for d in range(days)]
    out = {"configuration": configuration, "days": days}
    for k in ("on_time_rate", "total_route_cost", "rival_interceptions"):
        mu, ci = sim.mean_ci([r[k] for r in rows]) if days > 1 else (rows[0][k], 0.0)
        out[k] = {"mean": round(mu, 3), "ci95": round(ci, 3)}
    return out


def tool_reschedule(disruption: dict, parcels: Optional[list] = None) -> dict:
    br = ob.get_bridge()
    H = int(br.ext["horizon_slots"])
    ps, _ = sim.make_day(0, br)
    slot = int(disruption["slot"])
    if parcels:
        ps = [p for p in ps if p.pid in {x for x in parcels if isinstance(x, int)}]
    vs = sim.make_vehicles(br)
    blocked: List[int] = []
    if disruption["type"] == "vehicle_breakdown":
        vs[disruption["target"] % len(vs)].unavailable_slots |= set(range(slot, H))
    elif disruption["type"] == "depot_outage":
        blocked = list(range(slot, slot + disruption["target"]))
    pend = [p for p in ps if p.tw_end >= slot]
    s = csp_schedule(pend, vs, {**disruption, "blocked_slots": blocked})
    return {"solver": s.solver, "pending_parcels": len(pend), "assigned": len(s.assignment), "unassigned": len(s.unassigned),
            "trips": {f"vehicle {v} @ slot {t}": len(p) for (v, t), p in sorted(s.trips().items())}}


def live_tools() -> Dict[str, callable]:
    return {"plan_route": tool_plan_route, "simulate": tool_simulate, "reschedule": tool_reschedule, "query_risk": tool_query_risk}


# ============================================================================ 3. dashboard snapshots
def make_context(slot: int = 3, weather: Optional[str] = None, rush_hour: Optional[str] = None,
                 event_zones: Optional[List[int]] = None, roadworks_zones: Optional[List[int]] = None) -> rk.Context:
    """Simulator day-0 context at `slot`, with any explicit overrides applied (None = keep the simulated value)."""
    base = sim.make_day(0, ob.get_bridge())[1].ctx(int(slot))
    return rk.Context(base.weather if weather is None else int(weather == "rain"),
                      base.rush if rush_hour is None else int(rush_hour == "rush"),
                      base.event_zones if event_zones is None else frozenset(event_zones),
                      base.works_zones if roadworks_zones is None else frozenset(roadworks_zones))


def build_snapshots(ctx: Optional[rk.Context] = None, rival_depth: Optional[int] = None, slip: Optional[float] = None,
                    seed: int = 5, n_stops: Optional[int] = None) -> dict:
    """Compute the risk / route / rival snapshots in memory for any scenario (this is what the dashboard sliders drive)."""
    br, m = ob.get_bridge(), risk_model()
    ctx = ctx or live_context()
    depth = br.env.adversary_search_depth if rival_depth is None else int(rival_depth)
    slip = br.env.slip_probability if slip is None else float(slip)
    stops = br.stops if n_stops is None else br.stops[:max(1, int(n_stops))]
    nz = m.zones ** 2
    risk = {"stamp": ob.stamp(),
            "context": {"weather": rk.STATES["weather"][ctx.weather], "rush_hour": rk.STATES["rush_hour"][ctx.rush],
                        "event_zones": sorted(ctx.event_zones), "roadworks_zones": sorted(ctx.works_zones)},
            "lambda": m.lam, "zones": m.zones,
            "P_delay_by_zone": {z: round(m.p_zone(ctx, z), 4) for z in range(nz)},
            "cost_multiplier_by_zone": {z: round(1 + m.lam * m.p_zone(ctx, z), 3) for z in range(nz)}}
    plain, risky = br.plan(br.depot, stops), br.plan(br.depot, stops, m.cost_override(ctx))
    route = {"stamp": ob.stamp(), "depot": br.depot, "stops": stops,
             "plain": {"cells": plain.cells, "cost": round(plain.base_cost, 2), "order": plain.order},
             "risk_aware": {"cells": risky.cells, "cost_plain_units": round(risky.base_cost, 2),
                            "cost_risk_units": round(risky.cost, 2), "order": risky.order},
             "route_changed": plain.cells != risky.cells}
    sc = rv.make_scenarios(br, 1, seed=seed)[0]
    res = rv.play_game(sc, sim.load_agent(), depth, slip, np.random.default_rng(seed))
    o = sc.origin
    g = lambda c: [c[0] + o[0], c[1] + o[1]]
    rival = {"stamp": ob.stamp(), "rival_type": br.env.adversary, "rival_search_depth": depth, "slip_probability": slip,
             "window_origin": o, "window_size": 7, "vehicle_start": g(sc.vstart), "rival_start": g(sc.rstart),
             "local_goal": g(sc.goal), "vehicle_path": [g(c) for c in res.path], "outcome": res.outcome,
             "slips": res.slips, "replans": res.replans}
    return json.loads(json.dumps({"risk": risk, "route": route, "rival": rival}, default=ob._json_default))


def write_snapshots(out_dir: str = "outputs") -> None:
    os.makedirs(out_dir, exist_ok=True)
    snaps = build_snapshots()
    for name, key in (("risk_snapshot.json", "risk"), ("route_snapshot.json", "route"), ("rival_state.json", "rival")):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as fh:
            json.dump(snaps[key], fh, indent=2, default=ob._json_default)
    print(f"[saved] snapshots in {out_dir}/ (risk_snapshot, route_snapshot, rival_state)")
