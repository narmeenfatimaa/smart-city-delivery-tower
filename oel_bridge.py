"""oel_bridge.py -- the single entry point through which every project task calls the OEL code.

Exposes (as required by the project brief):
    plan(start, goals, cost_override=None) -> Route   # A* (our own search_algorithms.astar) + TTLW-MST heuristic
    cost(a, b, cost_override=None)         -> float   # cheapest travel cost between two cells
    stamp()                                -> str     # "Name (CMS) | Name (CMS) | Name (CMS)"

Design notes
------------
* plan() reuses CityEnvironment / HeuristicSuite / astar unchanged.  The planner visits ALL goals
  (the OEL state includes the delivered-mask), honours toll budget, teleport tunnels and cargo drag.
* cost_override is an (N x N) array of *absolute per-cell entry costs* (np.inf = blocked).  It is how the
  risk model (risk.py) injects c * (1 + lambda * P(delay)).  A fresh HeuristicSuite is built on the
  overridden cost map, so the heuristic stays admissible and consistent (it is computed from the very
  same costs that A* uses).  Suites are cached, so repeated calls are cheap.
* cost(a, b) reuses the OEL backward Dijkstra (heuristics._backward_dijkstra_unconstrained), i.e. the
  empty-load travel cost with teleports and without toll limits.  This is the quantity the CSP needs
  for its "enough driving time between parcels" constraint (Task 2d).
* Output helpers (banner / save_table / save_figure) guarantee that EVERY console line block, CSV, JSON and
  PNG produced by Person 1's modules carries the group stamp.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from config import CMS_IDS, MEMBERS, get_stamp
from environment import CityEnvironment, _min_tolls_to_deliver_all, create_environment_from_cms
from heuristics import HeuristicSuite, _backward_dijkstra_unconstrained
from oel_instance import make_project_extension
from search_algorithms import astar

Cell = Tuple[int, int]
RESULTS_DIR = os.environ.get("P1_RESULTS_DIR", os.path.join("outputs", "person1"))


# ----------------------------------------------------------------------------- stamping / output helpers
def stamp() -> str:
    """Full name + CMS ID of every member (mandatory on every output)."""
    return get_stamp()


def banner(title: str) -> None:
    """Print a titled, stamped block to the console."""
    line = "=" * max(len(stamp()), len(title))
    print(f"\n{line}\n{stamp()}\n{title}\n{line}")


def stamp_figure(fig) -> None:
    fig.text(0.5, 0.004, stamp(), ha="center", va="bottom", fontsize=6.8, color="#222222")


def _ensure_dir() -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return RESULTS_DIR


def save_figure(fig, name: str) -> str:
    """Stamp + save a matplotlib figure into RESULTS_DIR."""
    import matplotlib.pyplot as plt

    fig.tight_layout(rect=(0, 0.03, 1, 1))
    stamp_figure(fig)
    path = os.path.join(_ensure_dir(), name)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[saved] {path}")
    return path


def save_table(df, name: str, title: str = "") -> Tuple[str, str]:
    """Save a DataFrame as <name>.csv (stamp on the first line) and <name>.json (stamp key); echo to console."""
    d = _ensure_dir()
    csv_path = os.path.join(d, f"{name}.csv")
    json_path = os.path.join(d, f"{name}.json")
    with open(csv_path, "w", encoding="utf-8") as fh:
        fh.write(f"# {stamp()}\n")
        df.to_csv(fh, index=False)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump({"stamp": stamp(), "title": title or name, "rows": json.loads(df.to_json(orient="records"))},
                  fh, indent=2)
    banner(title or name)
    print(df.to_string(index=False))
    print(f"[saved] {csv_path}  {json_path}")
    return csv_path, json_path


def save_json(obj: dict, name: str) -> str:
    path = os.path.join(_ensure_dir(), f"{name}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"stamp": stamp(), **obj}, fh, indent=2, default=_json_default)
    print(f"[saved] {path}")
    return path


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    return str(o)


# ----------------------------------------------------------------------------- Route container
@dataclass
class Route:
    cells: List[Cell]                 # every cell visited, in order (a teleport shows up as a non-adjacent hop)
    cost: float                       # objective A* minimised (risk-aware if cost_override was given)
    base_cost: float                  # same route re-priced with the plain OEL terrain costs (+cargo drag)
    order: List[Cell]                 # delivery stops in the order they are served
    actions: List[str] = field(default_factory=list)
    nodes_expanded: int = 0
    solved: bool = True
    tolls_used: int = 0
    teleports_used: int = 0

    def __len__(self) -> int:
        return len(self.cells)


def _key(arr: Optional[np.ndarray]) -> str:
    if arr is None:
        return "base"
    return hashlib.md5(np.round(np.where(np.isfinite(arr), arr, -1.0), 6).tobytes()).hexdigest()


# ----------------------------------------------------------------------------- the bridge
class OELBridge:
    """Holds the one CityEnvironment of our CMS group and all caches."""

    def __init__(self, cms_ids: Optional[Sequence[str]] = None, **env_kwargs) -> None:
        self.cms_ids = list(cms_ids or CMS_IDS)
        self.env: CityEnvironment = create_environment_from_cms(self.cms_ids, **env_kwargs)
        self.ext: dict = make_project_extension(self.cms_ids)       # fleet, disruptions, lambda ...
        self.n = self.env.grid_size
        self.depot: Cell = tuple(self.env.start)
        self.stops: List[Cell] = [tuple(s) for s in self.env.delivery_stops]
        self.base_cost_map: np.ndarray = self.env.cost_map.copy()
        self._suites: Dict[tuple, HeuristicSuite] = {}
        self._dist_cache: Dict[tuple, np.ndarray] = {}
        self.free_cells: List[Cell] = [(int(r), int(c)) for r, c in np.argwhere(self.env.grid >= 0)]
        self.plan_calls = 0

    # ---- helpers
    def _override_map(self, cost_override: Optional[np.ndarray]) -> np.ndarray:
        if cost_override is None:
            return self.base_cost_map
        ov = np.asarray(cost_override, dtype=np.float64)
        return np.where(self.env.grid >= 0, ov, np.inf)

    def _make_env(self, start: Cell, goals: List[Cell], cost_override, budget: int) -> CityEnvironment:
        e = replace(self.env, start=tuple(start), delivery_stops=list(goals),
                    initial_budget=int(budget), instance_id=f"{self.env.instance_id}_plan")
        if cost_override is not None:
            e.cost_map = self._override_map(cost_override)
            finite = e.cost_map[np.isfinite(e.cost_map)]
            e.min_terrain_cost = float(finite.min())
        return e

    def _suite(self, env: CityEnvironment, goals: List[Cell], cost_override, budget: int) -> HeuristicSuite:
        k = (tuple(goals), _key(cost_override), int(budget))
        if k not in self._suites:
            self._suites[k] = HeuristicSuite(env)
        return self._suites[k]

    # ---- cost model used by the CSP and the evaluator
    def step_cost(self, prev: Cell, nxt: Cell, undelivered: int, cost_map: Optional[np.ndarray] = None) -> float:
        """Cost of ONE action with the cargo-drag twist: base * (1 + alpha * u).  Non-adjacent hop = teleport."""
        cm = self.base_cost_map if cost_map is None else cost_map
        mult = 1.0 + self.env.drag_alpha * undelivered
        if abs(prev[0] - nxt[0]) + abs(prev[1] - nxt[1]) == 1:
            return float(cm[nxt]) * mult
        return float(self.env.teleport_cost) * mult

    def evaluate_route(self, cells: Sequence[Cell], goals: Iterable[Cell], cost_map: Optional[np.ndarray] = None) -> float:
        """Price an arbitrary cell sequence under OEL costs (drag + teleports); used to compare C0/C1/C2 fairly."""
        goals = set(goals)
        remaining = {g for g in goals if g != tuple(cells[0])}
        total = 0.0
        for a, b in zip(cells[:-1], cells[1:]):
            total += self.step_cost(a, b, len(remaining), cost_map)
            remaining.discard(tuple(b))
        return total

    # ---- required API: plan
    def plan(self, start: Cell, goals: Sequence[Cell], cost_override: Optional[np.ndarray] = None,
             budget: Optional[int] = None) -> Route:
        start = tuple(start)
        goals = [tuple(g) for g in dict.fromkeys(tuple(g) for g in goals) if tuple(g) != start]
        if not goals:
            return Route([start], 0.0, 0.0, [])
        b = int(self.env.initial_budget if budget is None else budget)
        self.plan_calls += 1
        for attempt in range(2):
            env = self._make_env(start, goals, cost_override, b)
            suite = self._suite(env, goals, cost_override, b)
            res = astar(env, suite.h_custom, name="A*(TTLW-MST)")
            if res.solved:
                break
            need = _min_tolls_to_deliver_all(env.grid, start, goals, env.toll_map, env.portal_lookup)
            if need >= 10 ** 9 or attempt == 1:
                raise RuntimeError(f"plan(): goals {goals} unreachable from {start}")
            b = max(b, need)                 # viva-safe: a start far from the depot may need more tolls
        cells = [(s[0], s[1]) for s in res.path]
        order, seen = [], set()
        for c in cells:
            if c in goals and c not in seen:
                seen.add(c)
                order.append(c)
        base_cost = self.evaluate_route(cells, goals) if cost_override is not None else res.path_cost
        return Route(cells, res.path_cost, base_cost, order, list(res.actions), res.nodes_expanded, True,
                     res.tolls_used, res.teleports_used)

    # ---- required API: cost
    def cost(self, a: Cell, b: Cell, cost_override: Optional[np.ndarray] = None) -> float:
        a, b = tuple(a), tuple(b)
        if a == b:
            return 0.0
        k = (_key(cost_override), b)
        if k not in self._dist_cache:
            e = self._make_env(self.depot, [b], cost_override, 0)
            self._dist_cache[k] = _backward_dijkstra_unconstrained(e, b)
        return float(self._dist_cache[k][a])

    # ---- convenience
    def random_free_cell(self, rng: np.random.Generator) -> Cell:
        return self.free_cells[int(rng.integers(len(self.free_cells)))]


_BRIDGE: Optional[OELBridge] = None


def get_bridge() -> OELBridge:
    global _BRIDGE
    if _BRIDGE is None:
        _BRIDGE = OELBridge()
    return _BRIDGE


def plan(start: Cell, goals: Sequence[Cell], cost_override: Optional[np.ndarray] = None) -> Route:
    """plan(start, goals) required by the project brief."""
    return get_bridge().plan(start, goals, cost_override)


def cost(a: Cell, b: Cell, cost_override: Optional[np.ndarray] = None) -> float:
    """cost(a, b) required by the project brief."""
    return get_bridge().cost(a, b, cost_override)


if __name__ == "__main__":
    banner("oel_bridge self-test")
    br = get_bridge()
    print("instance:", br.env.instance_id, "grid", br.n, "depot", br.depot, "stops", br.stops)
    r = plan(br.depot, br.stops)
    print("full tour cost", round(r.cost, 2), "order", r.order, "nodes", r.nodes_expanded, "len", len(r))
    print("cost(depot, stop0) =", round(cost(br.depot, br.stops[0]), 2))
