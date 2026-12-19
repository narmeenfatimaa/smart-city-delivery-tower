"""Person 2 — Fleet Scheduling CSP for Smart City Delivery Control Tower.

Core solvers (written here, not delegated to a CSP package):
  * Backtracking + MRV + forward checking for the daily instance.
  * Min-conflicts local search for the stress-test instance.

A parcel assignment is a (vehicle, time_slot) pair.  The default model treats
vehicle capacity as the maximum parcel load assigned to a vehicle in a slot;
travel feasibility is checked between successive deliveries assigned to the
same vehicle.  Travel costs are converted to slot durations by
cost_units_per_slot (default 25, configurable for the viva).
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from config import CMS_IDS, MEMBERS, get_stamp
from environment import create_environment_from_cms

Position = Tuple[int, int]
CostFunction = Callable[[Position, Position], float]

@dataclass(frozen=True)
class Parcel:
    id: str
    destination: Position
    weight: int = 1
    parcel_class: str = "standard"
    window_start: int = 0
    window_end: int = 11
    priority: int = 1

@dataclass(frozen=True)
class Vehicle:
    id: int
    capacity: int = 7
    capabilities: Tuple[str, ...] = ("standard",)

@dataclass
class ScheduleResult:
    method: str
    success: bool
    assignments: Dict[str, Tuple[int, int]]
    assignments_tried: int
    runtime_s: float
    conflicts: int = 0
    message: str = ""

    def serializable(self):
        return {"method": self.method, "success": self.success,
                "assignments": {k: list(v) for k, v in self.assignments.items()},
                "assignments_tried": self.assignments_tried,
                "runtime_s": self.runtime_s, "conflicts": self.conflicts,
                "message": self.message}

class FleetScheduler:
    def __init__(self, vehicles: Sequence[Vehicle], *, horizon_slots: int = 12,
                 charging_bays: int = 2, cost_fn: Optional[CostFunction] = None,
                 cost_units_per_slot: float = 100.0, teleport_pairs=(),
                 toll_budget: Optional[int] = None, toll_cost_fn=None,
                 disruption: Optional[dict] = None):
        self.vehicles = list(vehicles)
        self.horizon = int(horizon_slots)
        self.charging_bays = int(charging_bays)
        self.cost_fn = cost_fn or (lambda a, b: float(abs(a[0]-b[0]) + abs(a[1]-b[1])))
        self.units_per_slot = float(cost_units_per_slot)
        self.teleport_pairs = list(teleport_pairs)
        self.toll_budget = toll_budget
        self.toll_cost_fn = toll_cost_fn
        self.disruption = disruption or {}
        self.tried = 0
        self._travel_cache = {}
        self._pair_lookup = {}
        for a, b in self.teleport_pairs:
            self._pair_lookup[a] = b
            self._pair_lookup[b] = a

    def travel_slots(self, a: Position, b: Position) -> int:
        key = (tuple(a), tuple(b))
        if key not in self._travel_cache:
            c = float(self.cost_fn(a, b))
            self._travel_cache[key] = (self.horizon + 1 if not math.isfinite(c)
                                       else int(math.ceil(max(0.0, c) / self.units_per_slot)))
        return self._travel_cache[key]

    def domains(self, parcels: Sequence[Parcel]):
        domains = {}
        for p in parcels:
            values = []
            for v in self.vehicles:
                if p.parcel_class not in v.capabilities:
                    continue
                lo, hi = max(0, p.window_start), min(self.horizon-1, p.window_end)
                for slot in range(lo, hi+1):
                    if self._vehicle_available(v.id, slot):
                        values.append((v.id, slot))
            domains[p.id] = values
        return domains

    def _vehicle_available(self, vehicle_id, slot):
        d = self.disruption
        if d.get("type") == "vehicle_breakdown" and int(d.get("target", -1)) == vehicle_id and slot >= int(d.get("slot", 0)):
            return False
        if d.get("type") == "depot_outage":
            start=int(d.get("slot",0)); duration=max(1,int(d.get("target",1)))
            if start <= slot < start + duration:
                return False
        return True

    def _same_slot_load_ok(self, parcel, value, assignments, by_id):
        vid, slot = value
        vehicle = next(v for v in self.vehicles if v.id == vid)
        load = parcel.weight + sum(by_id[pid].weight for pid, (v, s) in assignments.items() if v == vid and s == slot)
        return load <= vehicle.capacity

    def _bay_ok(self, value, assignments):
        vid, slot = value
        users = {v for v, s in assignments.values() if s == slot}
        users.add(vid)
        # Depot outage target is the duration (in slots), as defined by
        # make_project_extension; _vehicle_available removes all vehicles in
        # the affected interval. This check remains as a defensive bay limit.
        return len(users) <= self.charging_bays

    def _travel_ok(self, parcel, value, assignments, by_id):
        vid, slot = value
        for pid, (other_vid, other_slot) in assignments.items():
            if other_vid != vid:
                continue
            other = by_id[pid]
            if other_slot == slot:
                # A slot represents one normalized travel-time budget. Multiple
                # stops may share it only when their connecting leg fits inside
                # that slot's budget.
                if other.destination != parcel.destination and float(self.cost_fn(other.destination, parcel.destination)) > self.units_per_slot:
                    return False
                continue
            if other_slot < slot:
                required = self.travel_slots(other.destination, parcel.destination)
                if slot - other_slot < required:
                    return False
            else:
                required = self.travel_slots(parcel.destination, other.destination)
                if other_slot - slot < required:
                    return False
        return True

    def _twist_ok(self, parcel, value, assignments, by_id):
        # Twist-specific hard rule: toll_gates_budget. If a caller supplies a
        # per-parcel toll estimator, total toll spend cannot exceed the budget.
        if self.toll_budget is None or self.toll_cost_fn is None:
            # teleport_tunnels: a paired tunnel can reduce the travel-slot
            # estimate; the pair-aware route cost callback can implement it.
            return True
        spend = int(self.toll_cost_fn(parcel.destination))
        spend += sum(int(self.toll_cost_fn(by_id[pid].destination)) for pid in assignments)
        return spend <= self.toll_budget

    def consistent(self, pid, value, assignments, by_id):
        p = by_id[pid]
        return (self._same_slot_load_ok(p, value, assignments, by_id)
                and self._bay_ok(value, assignments)
                and self._travel_ok(p, value, assignments, by_id)
                and self._twist_ok(p, value, assignments, by_id))

    def backtracking_mrv(self, parcels: Sequence[Parcel], *, timeout_s=20.0) -> ScheduleResult:
        t0 = time.perf_counter(); self.tried = 0
        by_id = {p.id: p for p in parcels}
        domains = self.domains(parcels)
        if any(not d for d in domains.values()):
            return ScheduleResult("Backtracking-MRV-FC", False, {}, 0, time.perf_counter()-t0,
                                  message="At least one parcel has an empty initial domain.")
        assignment: Dict[str, Tuple[int, int]] = {}
        deadline = t0 + timeout_s

        def recurse(current_domains):
            if len(assignment) == len(parcels):
                return True
            if time.perf_counter() > deadline:
                return False
            # MRV: choose the unassigned variable with the fewest currently legal values.
            candidates = []
            for pid in by_id:
                if pid in assignment: continue
                legal = [val for val in current_domains[pid]
                         if self.consistent(pid, val, assignment, by_id)]
                candidates.append((len(legal), pid, legal))
            _, pid, legal_values = min(candidates, key=lambda x: (x[0], x[1]))
            if not legal_values: return False
            # Least-constraining tie-break: prefer the least-loaded vehicle/slot.
            loads = defaultdict(int)
            for v, s in assignment.values(): loads[(v, s)] += 1
            legal_values.sort(key=lambda x: (loads[x], x[1], x[0]))
            for value in legal_values:
                self.tried += 1
                assignment[pid] = value
                # Forward checking: remove values inconsistent with this assignment.
                next_domains = {k: list(v) for k, v in current_domains.items() if k != pid}
                failed = False
                for other in next_domains:
                    filtered = [val for val in next_domains[other]
                                if self.consistent(other, val, assignment, by_id)]
                    if not filtered:
                        failed = True; break
                    next_domains[other] = filtered
                if not failed and recurse(next_domains): return True
                del assignment[pid]
            return False

        success = recurse(domains)
        elapsed = time.perf_counter()-t0
        return ScheduleResult("Backtracking-MRV-FC", success, dict(assignment), self.tried, elapsed,
                              message="Solved." if success else "No solution found before timeout or domain exhaustion.")

    def min_conflicts(self, parcels: Sequence[Parcel], *, max_steps=30000, seed=370) -> ScheduleResult:
        t0 = time.perf_counter(); self.tried = 0
        rng = random.Random(seed); by_id = {p.id: p for p in parcels}; domains = self.domains(parcels)
        if any(not d for d in domains.values()):
            return ScheduleResult("Min-Conflicts", False, {}, 0, time.perf_counter()-t0,
                                  message="At least one parcel has an empty initial domain.")
        # Random complete initial assignment, as in the classical min-conflicts
        # procedure. Every variable starts with a value from its legal unary
        # domain; the local search repairs capacity, depot and travel conflicts.
        assignment = {pid: rng.choice(vals) for pid, vals in domains.items()}
        self.tried = len(assignment)  # initial complete assignment values
        def violation_count(pid, val):
            trial = dict(assignment); trial[pid] = val
            # Evaluate all pairwise/global constraints for the tentative assignment.
            violations = 0
            if not self._same_slot_load_ok(by_id[pid], val, {k:v for k,v in trial.items() if k != pid}, by_id): violations += 1
            if not self._bay_ok(val, {k:v for k,v in trial.items() if k != pid}): violations += 1
            if not self._travel_ok(by_id[pid], val, {k:v for k,v in trial.items() if k != pid}, by_id): violations += 1
            if not self._twist_ok(by_id[pid], val, {k:v for k,v in trial.items() if k != pid}, by_id): violations += 1
            return violations
        def find_conflicted():
            bad = set()
            # Capacity conflicts, grouped in one pass.
            loads = defaultdict(int); groups = defaultdict(list); slot_vehicles = defaultdict(set); slot_parcels = defaultdict(list)
            for pid, (vid, slot) in assignment.items():
                loads[(vid, slot)] += by_id[pid].weight
                groups[(vid, slot)].append(pid)
                slot_vehicles[slot].add(vid); slot_parcels[slot].append(pid)
            caps = {v.id:v.capacity for v in self.vehicles}
            for key, members in groups.items():
                if loads[key] > caps[key[0]]: bad.update(members)
                dests = list({by_id[x].destination for x in members})
                if any(float(self.cost_fn(dests[i], dests[j])) > self.units_per_slot
                       for i in range(len(dests)) for j in range(i+1,len(dests))):
                    bad.update(members)
            for slot, users in slot_vehicles.items():
                d=self.disruption
                if d.get('type')=='depot_outage':
                    start=int(d.get('slot',0)); duration=max(1,int(d.get('target',1)))
                    if start <= slot < start+duration: bad.update(slot_parcels[slot])
                if len(users) > self.charging_bays: bad.update(slot_parcels[slot])
            # Consecutive-stop travel conflicts per vehicle.
            by_vehicle=defaultdict(list)
            for pid,(vid,slot) in assignment.items(): by_vehicle[vid].append((slot,pid))
            for vid, items in by_vehicle.items():
                items.sort()
                for (s1,p1),(s2,p2) in zip(items,items[1:]):
                    if s1==s2: continue
                    if by_id[p1].destination != by_id[p2].destination and s2-s1 < self.travel_slots(by_id[p1].destination,by_id[p2].destination):
                        bad.add(p1); bad.add(p2)
            return list(bad)

        best_conflicts = 10**9; best = dict(assignment)
        for step in range(max_steps):
            conflicted = find_conflicted()
            if not conflicted:
                return ScheduleResult("Min-Conflicts", True, dict(assignment), self.tried,
                                      time.perf_counter()-t0, 0, f"Solved in {step+1} steps.")
            total = len(conflicted)
            if total < best_conflicts: best_conflicts, best = total, dict(assignment)
            pid = rng.choice(conflicted)
            scores = [(violation_count(pid, val), rng.random(), val) for val in domains[pid]]
            self.tried += len(scores)  # count every candidate value evaluated
            min_score = min(x[0] for x in scores)
            assignment[pid] = rng.choice([val for score, _, val in scores if score == min_score])
        final_conflicts = sum(violation_count(pid, val) for pid, val in best.items())
        return ScheduleResult("Min-Conflicts", False, best, self.tried, time.perf_counter()-t0,
                              final_conflicts, f"Step limit reached; best assignment retained with {final_conflicts} local violations.")

# ---- Official instance and public integration API ---------------------------------
DEFAULT_PROJECT = {
    "fleet_size": 3, "vehicle_capacity": 7,
    "vehicle_capabilities": [["standard", "hazmat", "fragile"], ["standard"], ["standard", "hazmat", "fragile"]],
    "special_parcel_classes": ["hazmat", "fragile"], "parcels_per_day": 41,
    "stress_test_parcels": 127, "horizon_slots": 12,
    "time_window_width_slots": 4, "charging_bays": 2,
    "risk_lambda": 1.15,
    "disruptions": [{"slot":3,"type":"vehicle_breakdown","target":2},
                    {"slot":4,"type":"depot_outage","target":2},
                    {"slot":6,"type":"rival_swarm","target":3}]
}

def build_official_context():
    env = create_environment_from_cms(CMS_IDS)
    # The provided CMS tuple deterministically reproduces instance 8d0f4635.
    project = dict(DEFAULT_PROJECT)
    try:                                   # keep every constant in sync with the generator (viva-safe)
        from oel_instance import make_project_extension
        project.update(make_project_extension(CMS_IDS))
    except Exception:
        pass
    return env, project

def make_vehicles(project=None):
    p = project or DEFAULT_PROJECT
    return [Vehicle(i, int(p["vehicle_capacity"]), tuple(caps))
            for i, caps in enumerate(p["vehicle_capabilities"])]

def make_parcels(count, env, project=None, *, seed=370):
    p = project or DEFAULT_PROJECT; rng = random.Random(seed)
    stops = list(env.delivery_stops)
    classes = ["standard"] * count
    for i in range(count):
        if i % 9 == 0: classes[i] = "hazmat"
        elif i % 7 == 0: classes[i] = "fragile"
    width = int(p["time_window_width_slots"]); horizon = int(p["horizon_slots"])
    parcels=[]
    for i in range(count):
        start = rng.randint(0, max(0, horizon-width))
        end = min(horizon-1, start+width-1)
        parcels.append(Parcel(f"P{i+1:03d}", stops[i % len(stops)], 1,
                              classes[i], start, end, rng.randint(1,3)))
    return parcels

def _oel_cost_factory(env):
    """OEL cost(a,b): Person 1's oel_bridge.cost when available (same instance), else a standalone Dijkstra."""
    try:
        import oel_bridge
        br = oel_bridge.get_bridge()
        if br.env.instance_id == env.instance_id:
            return br.cost
    except ImportError:
        pass
    grid, costs = env.grid, env.cost_map
    portals = dict(env.portal_lookup)
    cache = {}
    def cost(a, b):
        key=(tuple(a),tuple(b))
        if key in cache: return cache[key]
        if a == b: return 0.0
        n, start = grid.shape[0], tuple(a); goal=tuple(b)
        pq=[(0.0,start)]; best={start:0.0}
        while pq:
            g,pos=heapq.heappop(pq)
            if pos==goal:
                cache[key]=g; return g
            if g != best.get(pos): continue
            r,c=pos
            nxt=[]
            for dr,dc in ((-1,0),(1,0),(0,-1),(0,1)):
                nr,nc=r+dr,c+dc
                if 0<=nr<n and 0<=nc<n and grid[nr,nc]>=0:
                    nxt.append(((nr,nc),float(costs[nr,nc])))
            if pos in portals: nxt.append((portals[pos],float(env.teleport_cost)))
            for q,w in nxt:
                ng=g+w
                if ng<best.get(q,float('inf')):
                    best[q]=ng; heapq.heappush(pq,(ng,q))
        cache[key]=float('inf'); return cache[key]
    return cost

_INJECTED_COST_FN = None

def set_cost_function(cost_fn: Optional[CostFunction]):
    """Inject Person 1's oel_bridge.cost(a,b); pass None to restore standalone fallback."""
    global _INJECTED_COST_FN
    _INJECTED_COST_FN = cost_fn

def generate_schedule(parcels, vehicles, disruption=None):
    """Required simulator contract. Returns a dictionary-friendly schedule result.

    `parcels` may be Parcel objects or dictionaries; `vehicles` may be Vehicle
    objects or dictionaries. A disruption dictionary can disable a vehicle or
    close the depot for the specified number of slots. Backtracking is the
    default daily solver.
    """
    env, project = build_official_context()
    norm_parcels = [p if isinstance(p, Parcel) else Parcel(
        str(p.get('id', f"P{i+1:03d}")), tuple(p['destination']), int(p.get('weight',1)),
        str(p.get('parcel_class','standard')), int(p.get('window_start',0)),
        int(p.get('window_end',project['horizon_slots']-1)), int(p.get('priority',1)))
        for i,p in enumerate(parcels)]
    norm_vehicles = [v if isinstance(v, Vehicle) else Vehicle(
        int(v.get('id',i)), int(v.get('capacity',project['vehicle_capacity'])),
        tuple(v.get('capabilities',['standard']))) for i,v in enumerate(vehicles)]
    scheduler = FleetScheduler(norm_vehicles, horizon_slots=project['horizon_slots'],
        charging_bays=project['charging_bays'], cost_fn=_INJECTED_COST_FN or _oel_cost_factory(env),
        teleport_pairs=env.teleport_pairs, disruption=disruption)
    result = scheduler.backtracking_mrv(norm_parcels, timeout_s=15.0)
    out = result.serializable(); out['stamp'] = get_stamp(); out['assignments'] = out['assignments']
    return out

def run_benchmarks(output_dir="outputs/benchmarks", seed=370, *, daily_parcels=None, capacity=7):
    env, project = build_official_context(); project["vehicle_capacity"] = int(capacity)
    if daily_parcels is not None: project["parcels_per_day"] = int(daily_parcels)
    vehicles=make_vehicles(project); cost=_oel_cost_factory(env)
    outdir=Path(output_dir); outdir.mkdir(parents=True,exist_ok=True)
    rows=[]
    cases=((project['parcels_per_day'],'daily','backtracking'),
           (project['parcels_per_day'],'daily','min_conflicts'),
           (project['stress_test_parcels'],'stress-test','backtracking'),
           (project['stress_test_parcels'],'stress-test','min_conflicts'))
    for count,label,method in cases:
        parcels=make_parcels(count,env,project,seed=seed)
        solver=FleetScheduler(vehicles,horizon_slots=project['horizon_slots'],
            charging_bays=project['charging_bays'],cost_fn=cost,teleport_pairs=env.teleport_pairs)
        if method=='backtracking':
            result=solver.backtracking_mrv(parcels,timeout_s=5.0 if count>60 else 20.0)
        else:
            result=solver.min_conflicts(parcels,max_steps=12000,seed=seed)
        rows.append({"stamp":get_stamp(),"instance":label,"parcels":count,"method":result.method,
            "success":result.success,"assignments_tried":result.assignments_tried,
            "runtime_s":round(result.runtime_s,6),"conflicts":result.conflicts,"message":result.message})
        safe=f"{method}_{count}"
        result_payload=result.serializable(); result_payload['stamp']=get_stamp()
        (outdir/f"{safe}.json").write_text(json.dumps(result_payload,indent=2))
    report={"stamp":get_stamp(),"instance_id":env.instance_id,"grid_size":env.grid_size,
            "capacity":capacity,"results":rows}
    (outdir/'scheduler_benchmark.json').write_text(json.dumps(report,indent=2))
    try:
        import pandas as pd
        pd.DataFrame(rows).to_csv(outdir/'scheduler_benchmark.csv',index=False)
    except ImportError: pass
    try:
        import matplotlib.pyplot as plt
        labels=[f"{r['instance']}\n{r['method'].replace('Backtracking-MRV-FC','Backtracking').replace('Min-Conflicts','Min-Conflicts')}" for r in rows]
        for metric,filename,ylabel in (("runtime_s","scheduler_runtime.png","Runtime (seconds)"),
                                       ("assignments_tried","scheduler_assignments.png","Assignments tried")):
            fig,ax=plt.subplots(figsize=(9,4.8))
            ax.bar(range(len(rows)),[r[metric] for r in rows])
            ax.set_xticks(range(len(rows)),labels,rotation=12,ha='right')
            ax.set_ylabel(ylabel); ax.set_title(f"Fleet Scheduling Benchmark\n{get_stamp()}",fontsize=9)
            ax.grid(axis='y',alpha=0.25); fig.tight_layout()
            fig.savefig(outdir/filename,dpi=160); plt.close(fig)
    except ImportError: pass
    print(get_stamp()); print("Scheduler benchmark — both algorithms on both instances")
    for r in rows: print(f"{r['instance']:12} | {r['method']:20} | success={r['success']} | tried={r['assignments_tried']} | {r['runtime_s']:.4f}s")
    return report

if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--parcels',type=int,default=41)
    parser.add_argument('--capacity',type=int,default=7); parser.add_argument('--seed',type=int,default=370)
    args=parser.parse_args(); env,project=build_official_context(); project['vehicle_capacity']=args.capacity
    vs=make_vehicles(project); ps=make_parcels(args.parcels,env,project,seed=args.seed)
    solver=FleetScheduler(vs,horizon_slots=project['horizon_slots'],charging_bays=project['charging_bays'],cost_fn=_oel_cost_factory(env),teleport_pairs=env.teleport_pairs)
    res=solver.backtracking_mrv(ps) if args.parcels<=60 else solver.min_conflicts(ps,seed=args.seed)
    print(get_stamp()); print(json.dumps(res.serializable(),indent=2))
