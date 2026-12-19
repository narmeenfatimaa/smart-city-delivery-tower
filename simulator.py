"""simulator.py -- Task 4.1 (daily simulation loop) and 4.3 (C0 / C1 / C2 comparison).

Day model (horizon_slots = 12 slots, 41 parcels, 3 vehicles, depot with 2 charging bays)
  * every parcel has a destination (one of the 5 OEL stops), a time window of `time_window_width_slots`, and
    sometimes a special class (hazmat / fragile).  A delivery TRIP = (vehicle, slot): the vehicle leaves the depot
    with <= capacity parcels, visits the distinct stops with the OEL planner, and drives back to the depot.
  * trips are executed cell by cell: slips + the chaser rival (rival.py) are active while the rival is inside the
    7x7 window around the vehicle ("engaged"); when the vehicle leaves the route (dodge or slip) it REPLANS.
  * ground truth delay: the hidden simulator of risk.py decides whether a trip is delayed (probability = share of
    the route in each district x the district's true delay probability given its REAL conditions).
  * disruptions of our instance: slot 3 vehicle_breakdown(target vehicle 2, out for the rest of the day, as in scheduler.py), slot 4 depot_outage
    (2 slots, nobody can leave), slot 6 rival_swarm (3 extra rival moves at first contact).
Configurations
  C0  OEL planner only: no scheduler.  Parcels go to vehicle (pid mod fleet) the slot they are released (FIFO,
      capability-blind), only `charging_bays` vehicles can leave per slot; disruptions just make parcels wait.
  C1  C0 + scheduler (schedule_interface.generate_schedule -- mock now, Person 2's CSP later) which is re-run at
      every disruption event.
  C2  C1 + risk-aware costs: planner uses c*(1 + lambda*P(delay)) from the Bayesian network.
All three share the same parcels, weather, events and random numbers for each day (paired comparison).
On-time parcel = delivered inside its window by a vehicle that can carry its class.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import oel_bridge as ob
from config import N_ZONES
import rival as rv
import risk as rk
import schedule_interface as si

Cell = Tuple[int, int]
RUSH_SLOTS = {1, 2, 8, 9}
INTERCEPT_PENALTY = 10.0
RIVAL_PRESENCE = 0.30      # probability that a rival lurks near a given trip's route (viva-tunable)
BASE_SEED = 20260101


# ============================================================================ world for one day
@dataclass
class DayWorld:
    weather: int
    works_zones: frozenset
    event_windows: Dict[int, Tuple[int, int]]

    def ctx(self, slot: int) -> rk.Context:
        ev = frozenset(z for z, (a, b) in self.event_windows.items() if a <= slot <= b)
        return rk.Context(self.weather, int(slot in RUSH_SLOTS), ev, self.works_zones)


def make_day(day: int, br: ob.OELBridge) -> Tuple[List[si.Parcel], DayWorld]:
    ext = br.ext
    H, wdt = int(ext["horizon_slots"]), int(ext["time_window_width_slots"])
    rng = np.random.default_rng([BASE_SEED, day, 0])
    parcels = []
    for pid in range(int(ext["parcels_per_day"])):
        s = int(rng.integers(0, H - wdt + 1))
        special = str(rng.choice(ext["special_parcel_classes"])) if rng.random() < 0.2 else None
        parcels.append(si.Parcel(pid, br.stops[int(rng.integers(len(br.stops)))], s, s + wdt - 1, special))
    rw = np.random.default_rng([BASE_SEED, day, 3])
    works = frozenset(z for z in range(N_ZONES) if rw.random() < 0.2)
    events = {}
    for z in range(N_ZONES):
        if rw.random() < 0.3:
            a = int(rw.integers(0, H - 3))
            events[z] = (a, a + 3)
    return parcels, DayWorld(int(rw.random() < rk.TRUE_PRIOR["weather"]), works, events)


def make_vehicles(br: ob.OELBridge) -> List[si.Vehicle]:
    ext = br.ext
    return [si.Vehicle(i, int(ext["vehicle_capacity"]), list(ext["vehicle_capabilities"][i])) for i in range(int(ext["fleet_size"]))]


# ============================================================================ one trip, executed cell by cell
def _cheb(a: Cell, b: Cell) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


@dataclass
class TripResult:
    cost: float = 0.0
    interceptions: int = 0
    replans: int = 0
    slips: int = 0
    delay_slots: int = 0
    cells: int = 0
    engaged_ticks: int = 0
    p_delay: float = 0.0


def execute_trip(br: ob.OELBridge, model: rk.RiskModel, cfg: str, ctx: rk.Context, stops: List[Cell], seed_key: list,
                 agent: rv.VehicleAgent, swarm: int) -> TripResult:
    rng = np.random.default_rng(seed_key + [2])
    rw = np.random.default_rng(seed_key + [1])
    ov = model.cost_override(ctx) if cfg == "C2" else None
    depot, res = br.depot, TripResult()
    slip_p, rdepth = br.env.slip_probability, br.env.adversary_search_depth

    def route_from(pos: Cell, remaining: Set[Cell]) -> List[Cell]:
        if remaining:
            r1 = br.plan(pos, sorted(remaining), ov)
            r2 = br.plan(r1.cells[-1], [depot], ov)
            return r1.cells + r2.cells[1:]
        return br.plan(pos, [depot], ov).cells

    remaining: Set[Cell] = set(stops)
    cells = route_from(depot, remaining)
    pos, i, visited = cells[0], 0, [cells[0]]

    # a rival lurks near the middle of the planned route
    rival: Optional[Cell] = None
    if len(cells) >= 12 and rng.random() < RIVAL_PRESENCE:
        base = cells[int(rng.integers(len(cells) // 5, 4 * len(cells) // 5))]
        cands = [c for c in br.free_cells if abs(c[0] - base[0]) + abs(c[1] - base[1]) <= 4 and _cheb(c, depot) > 3 and c not in remaining]
        rival = cands[int(rng.integers(len(cands)))] if cands else None
    first_contact, guard = True, 0

    def intercepted() -> None:
        nonlocal rival
        res.interceptions += 1
        res.cost += INTERCEPT_PENALTY
        rival = None

    while i < len(cells) - 1 and guard < 4000:
        guard += 1
        nxt = cells[i + 1]
        adjacent = abs(pos[0] - nxt[0]) + abs(pos[1] - nxt[1]) == 1
        win_cost, origin = rv.cut_window(br, pos)
        engaged = (rival is not None and adjacent and _cheb(pos, rival) <= 3
                   and origin[0] <= rival[0] < origin[0] + 7 and origin[1] <= rival[1] < origin[1] + 7)
        if not engaged:
            res.cost += br.step_cost(pos, nxt, len(remaining))
            pos, i = nxt, i + 1
            remaining.discard(pos); visited.append(pos)
            continue

        res.engaged_ticks += 1
        wp = rv.waypoint_in_window(cells[i:], origin) or nxt
        loc = lambda c: (c[0] - origin[0], c[1] - origin[1])
        glob = lambda c: (c[0] + origin[0], c[1] + origin[1])
        game = rv.LocalGame(win_cost, loc(wp), fuel0=None, max_vmoves=10 ** 6)
        s = game.initial_state(loc(pos), loc(rival))
        if first_contact and swarm > 0:                       # rival_swarm: burst of extra rival moves
            first_contact = False
            s = s[:6] + (1, rv.ONGOING)
            for _ in range(swarm):
                s = game.result(s, rv.rival_move(game, s, rdepth))
                if s[7] == rv.V_LOSS:
                    break
                s = s[:6] + (1, rv.ONGOING)
            if s[7] == rv.V_LOSS:
                intercepted(); continue
            rival = glob((s[2], s[3]))
            s = s[:6] + (0, rv.ONGOING)
        first_contact = False
        ev = rv.VehicleEval(game, agent.weights, loc(pos))
        a = agent.choose(game, s, loc(pos), rv.Stats(), ev)
        slipped = False
        if rng.random() < slip_p:
            alts = [m for m in game.actions(s) if m != a]
            if alts:
                a, slipped = alts[int(rng.integers(len(alts)))], True
                res.slips += 1
        newpos = glob(a)
        if newpos == rival:
            res.cost += br.step_cost(pos, newpos, len(remaining))
            pos = newpos; visited.append(pos); intercepted(); continue
        res.cost += br.step_cost(pos, newpos, len(remaining))
        pos = newpos; visited.append(pos); remaining.discard(pos)
        if newpos == nxt and not slipped:
            i += 1
        else:                                                 # off the planned route -> replan from here
            cells, i = route_from(pos, remaining), 0
            res.replans += 1
        s2 = game.result(s, a)
        if s2[7] == rv.ONGOING:
            rival = glob(rv.rival_move(game, s2, rdepth))
            if rival == pos:
                intercepted()

    res.cells = len(visited)
    # ---- ground-truth delay (hidden simulator of risk.py), common random numbers across configs
    zm = model.zone_map
    share = np.bincount([int(zm[c]) for c in visited], minlength=model.zones ** 2) / len(visited)
    u_c = rw.random(model.zones ** 2); u_d = rw.random()
    p_trip = 0.0
    for z in range(model.zones ** 2):
        e, wk = int(z in ctx.event_zones), int(z in ctx.works_zones)
        cong = int(u_c[z] < rk.true_p_congestion(ctx.weather, ctx.rush, e, wk))
        p_trip += share[z] * rk.true_p_delay(cong, ctx.weather, wk)
    res.p_delay = float(p_trip)
    res.delay_slots = int(u_d < p_trip) + res.interceptions
    return res


# ============================================================================ one day
def run_day(cfg: str, day: int, br: ob.OELBridge, model: rk.RiskModel, agent: rv.VehicleAgent, verbose: bool = False) -> dict:
    ext = br.ext
    H, bays, fleet = int(ext["horizon_slots"]), int(ext["charging_bays"]), int(ext["fleet_size"])
    parcels, world = make_day(day, br)
    by_id = {p.pid: p for p in parcels}
    vehicles = make_vehicles(br)
    events = {e["slot"]: e for e in ext["disruptions"]}
    blocked: Set[int] = set()
    swarm_at: Dict[int, int] = {}
    delivered: Dict[int, Tuple[int, int]] = {}          # pid -> (delivery slot, vid)
    schedule = si.generate_schedule(parcels, vehicles, None) if cfg != "C0" else None
    tot = dict(p_delay=0.0, cost=0.0, interceptions=0, replans=0, slips=0, trips=0, reschedules=0)
    log = lambda m: print(f"    [day {day} {cfg}] {m}") if verbose else None

    for slot in range(H):
        ev = events.get(slot)
        if ev:
            t = ev["type"]
            if t == "vehicle_breakdown":
                vehicles[ev["target"]].unavailable_slots |= set(range(slot, H))
            elif t == "depot_outage":
                blocked |= set(range(slot, slot + ev["target"]))
            elif t == "rival_swarm":
                swarm_at[slot] = ev["target"]
            log(f"slot {slot}: DISRUPTION {t} target={ev['target']}")
            if cfg != "C0":
                pend = [p for p in parcels if p.pid not in delivered and (schedule.assignment.get(p.pid, (0, -1))[1] >= slot or p.pid in schedule.unassigned)]
                new = si.generate_schedule(pend, vehicles, {"type": t, "slot": slot, "target": ev["target"], "blocked_slots": sorted(blocked)})
                for p in pend:
                    schedule.assignment.pop(p.pid, None)
                schedule.assignment.update(new.assignment)
                schedule.unassigned = [u for u in schedule.unassigned if u not in {p.pid for p in pend}] + new.unassigned
                tot["reschedules"] += 1
                log(f"slot {slot}: rescheduled {len(pend)} pending parcels, {len(new.unassigned)} unassignable")

        # ---- which trips leave in this slot
        trips: Dict[int, List[int]] = {}
        if slot not in blocked:
            if cfg == "C0":
                cand = []
                for v in vehicles:
                    if slot in v.unavailable_slots:
                        continue
                    mine = sorted(p.pid for p in parcels if p.pid not in delivered and p.tw_start <= slot and p.pid % fleet == v.vid)
                    if mine:
                        cand.append((mine[0], v.vid, mine[:v.capacity]))
                for _, vid, load in sorted(cand)[:bays]:
                    trips[vid] = load
            else:
                for (vid, s), pids in schedule.trips().items():
                    if s == slot and slot not in vehicles[vid].unavailable_slots:
                        trips[vid] = [p for p in pids if p not in delivered]
        for vid, pids in sorted(trips.items()):
            if not pids:
                continue
            stops = sorted({by_id[p].stop for p in pids})
            r = execute_trip(br, model, cfg, world.ctx(slot), stops, [BASE_SEED, day, slot, vid], agent, swarm_at.get(slot, 0))
            for p in pids:
                delivered[p] = (slot + r.delay_slots, vid)
            tot["cost"] += r.cost; tot["interceptions"] += r.interceptions; tot["replans"] += r.replans
            tot["slips"] += r.slips; tot["trips"] += 1; tot["p_delay"] += r.p_delay
            log(f"slot {slot}: vehicle {vid} trip with {len(pids)} parcels, cost {r.cost:.1f}, delay {r.delay_slots}, "
                f"interceptions {r.interceptions}, replans {r.replans}")

    on_time = 0
    for pid, p in by_id.items():
        if pid in delivered:
            ds, vid = delivered[pid]
            capable = p.special is None or p.special in vehicles[vid].capabilities
            on_time += int(p.tw_start <= ds <= p.tw_end and capable)
    return {"config": cfg, "day": day, "on_time_rate": on_time / len(parcels), "total_route_cost": tot["cost"],
            "rival_interceptions": tot["interceptions"], "mean_trip_delay_prob": tot["p_delay"] / max(tot["trips"], 1), "trips": tot["trips"], "replans": tot["replans"],
            "slips": tot["slips"], "reschedules": tot["reschedules"], "undelivered": len(parcels) - len(delivered)}


# ============================================================================ experiment
def mean_ci(x) -> Tuple[float, float]:
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))


def load_agent() -> rv.VehicleAgent:
    import json, os
    path = os.path.join(ob.RESULTS_DIR, "task1_best_weights.json")
    w = None
    if os.path.exists(path):
        w = [json.load(open(path))["best_weights"][f] for f in rv.FEATURES]
    return rv.VehicleAgent("alphabeta", 3, w, "AB d=3")


def main(days: int = 12, verbose_day: int = 0) -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    br = ob.get_bridge()
    ob.banner(f"TASK 4 SIMULATION: {days} days x {{C0,C1,C2}}; disruptions {[(e['slot'], e['type'], e['target']) for e in br.ext['disruptions']]}")
    sample = rk.simulate_worlds(10000, np.random.default_rng(2024))
    cpts, _ = rk.learn_cpts(sample)
    model = rk.RiskModel(br, cpts)
    agent = load_agent()
    rows = []
    for day in range(days):
        for cfg in ("C0", "C1", "C2"):
            rows.append(run_day(cfg, day, br, model, agent, verbose=(day == verbose_day)))
        print(f"day {day} done: " + " | ".join(f"{r['config']} on-time {r['on_time_rate']:.2f} cost {r['total_route_cost']:.0f} int {r['rival_interceptions']}" for r in rows[-3:]))
    df = pd.DataFrame(rows)
    ob.save_table(df.round(3), "task4_daily_results", "Task 4: per-day results for C0 / C1 / C2")

    metrics = [("on_time_rate", "On-time delivery rate"), ("total_route_cost", "Total route cost / day"), ("rival_interceptions", "Rival interceptions / day"),
               ("mean_trip_delay_prob", "True P(delay) per trip (supplementary)")]
    summ = []
    for cfg in ("C0", "C1", "C2"):
        d = df[df.config == cfg]
        row = {"config": cfg, "days": len(d)}
        for m, _ in metrics:
            mu, ci = mean_ci(d[m])
            row[f"{m}_mean"], row[f"{m}_ci95"] = round(mu, 3), round(ci, 3)
        row["mean_replans_per_day"] = round(d.replans.mean(), 1)
        summ.append(row)
    ob.save_table(pd.DataFrame(summ), "task4_config_comparison", "Task 4: mean and 95% CI (t-distribution over days)")

    pd_rows = []
    for a, b in (("C1", "C0"), ("C2", "C1"), ("C2", "C0")):
        row = {"paired_difference": f"{a} - {b}"}
        for m, _ in metrics:
            dif = df[df.config == a].sort_values("day")[m].values - df[df.config == b].sort_values("day")[m].values
            mu, ci = mean_ci(dif)
            row[f"{m}_mean"], row[f"{m}_ci95"] = round(mu, 3), round(ci, 3)
        pd_rows.append(row)
    ob.save_table(pd.DataFrame(pd_rows), "task4_paired_differences", "Task 4: paired differences between configurations (same days, same randomness)")

    fig, axs = plt.subplots(1, 4, figsize=(14, 3.9))
    for ax, (m, lab) in zip(axs, metrics):
        s = pd.DataFrame(summ)
        ax.bar(s.config, s[f"{m}_mean"], yerr=s[f"{m}_ci95"], capsize=5, color=["#999", "#48a", "#3a8"])
        ax.set_title(lab, fontsize=10); ax.grid(alpha=.3, axis="y")
    fig.suptitle(f"C0 / C1 / C2 over {days} simulated days (mean, 95% CI)")
    ob.save_figure(fig, "task4_config_comparison.png")
    return df


if __name__ == "__main__":
    import sys
    main(days=4 if "--quick" in sys.argv else 12, verbose_day=0)
