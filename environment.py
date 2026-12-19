"""Part A: Grid city modelling, vectorized cost map, twist rules, and search problem formulation.

Integrates:
  - Assigned Twist 1: teleport_tunnels (bidirectional non-local portal jumps)
  - Assigned Twist 2: toll_gates_budget (tolled road/grass cells + hard remaining budget in state)
  - Proposed Twist 3: cargo_weight_energy_drag (load-dependent traversal cost multiplier 1 + alpha * u)

Also retains semester-project metadata (adversary, slip_probability, adversary_search_depth).
"""

from __future__ import annotations

import hashlib
import heapq
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy import stats

from config import (
    DEFAULT_DRAG_ALPHA,
    DEFAULT_NUM_TELEPORTS,
    DEFAULT_TELEPORT_COST,
    DEFAULT_TOLL_BUDGET,
    DEFAULT_TOLL_DENSITY,
    PROPOSED_TWIST_NAME,
    get_stamp,
)
from oel_instance import TERRAINS, make_instance, reachable

# State tuple: (row, col, delivered_mask, remaining_budget)
State = Tuple[int, int, int, int]

CARDINAL_ACTIONS: Tuple[Tuple[str, int, int], ...] = (
    ("N", -1, 0),
    ("S", 1, 0),
    ("W", 0, -1),
    ("E", 0, 1),
)


def build_cost_map_vectorized(grid: np.ndarray, terrain_cost: Dict[str, int]) -> np.ndarray:
    """Build 2D base terrain cost map using purely vectorized NumPy operations."""
    lut = np.array([terrain_cost[t] for t in TERRAINS], dtype=np.float64)
    safe_idx = np.where(grid >= 0, grid, 0)
    return np.where(grid >= 0, lut[safe_idx], np.inf)


def build_cost_map_python_loop(grid: np.ndarray, terrain_cost: Dict[str, int]) -> np.ndarray:
    """Build 2D base terrain cost map using a plain nested Python loop (baseline for Part A.1)."""
    n_rows, n_cols = grid.shape
    lut = [float(terrain_cost[t]) for t in TERRAINS]
    grid_list = grid.tolist()
    cost_map = np.empty((n_rows, n_cols), dtype=np.float64)
    for r in range(n_rows):
        row = grid_list[r]
        for c in range(n_cols):
            val = row[c]
            cost_map[r, c] = lut[val] if val >= 0 else np.inf
    return cost_map


def benchmark_cost_map(
    grid: np.ndarray, terrain_cost: Dict[str, int], repeats: int = 400
) -> Dict[str, float]:
    """Benchmark vectorized NumPy vs plain Python loop cost-map construction."""
    vec_map = build_cost_map_vectorized(grid, terrain_cost)
    loop_map = build_cost_map_python_loop(grid, terrain_cost)
    assert np.array_equal(vec_map, loop_map), "Vectorized and Python loop cost maps differ!"

    # Warm-up
    for _ in range(5):
        build_cost_map_vectorized(grid, terrain_cost)
        build_cost_map_python_loop(grid, terrain_cost)

    vec_times = np.empty(repeats, dtype=np.float64)
    loop_times = np.empty(repeats, dtype=np.float64)
    for i in range(repeats):
        t0 = time.perf_counter()
        build_cost_map_vectorized(grid, terrain_cost)
        vec_times[i] = (time.perf_counter() - t0) * 1e3  # ms

        t0 = time.perf_counter()
        build_cost_map_python_loop(grid, terrain_cost)
        loop_times[i] = (time.perf_counter() - t0) * 1e3  # ms

    t_crit = float(stats.t.ppf(0.975, df=repeats - 1))
    vec_mean = float(vec_times.mean())
    loop_mean = float(loop_times.mean())
    vec_ci = t_crit * float(vec_times.std(ddof=1)) / np.sqrt(repeats)
    loop_ci = t_crit * float(loop_times.std(ddof=1)) / np.sqrt(repeats)
    return {
        "repeats": repeats,
        "grid_size": int(grid.shape[0]),
        "vectorized_mean_ms": vec_mean,
        "vectorized_ci95_ms": vec_ci,
        "python_loop_mean_ms": loop_mean,
        "python_loop_ci95_ms": loop_ci,
        "speedup": loop_mean / vec_mean if vec_mean > 0 else float("inf"),
        "exact_match": True,
    }


def _min_tolls_to_deliver_all(
    grid: np.ndarray,
    start: Tuple[int, int],
    stops: List[Tuple[int, int]],
    toll_map: np.ndarray,
    portal_lookup: Dict[Tuple[int, int], Tuple[int, int]],
) -> int:
    """Compute the minimum total toll budget needed to visit all stops from start (from-scratch UCS)."""
    n = grid.shape[0]
    stop_idx = {pos: i for i, pos in enumerate(stops)}
    goal_mask = (1 << len(stops)) - 1
    init_mask = 0
    if start in stop_idx:
        init_mask |= 1 << stop_idx[start]

    pq: List[Tuple[int, int, int, int]] = [(0, start[0], start[1], init_mask)]
    best: Dict[Tuple[int, int, int], int] = {(start[0], start[1], init_mask): 0}

    while pq:
        tolls, r, c, mask = heapq.heappop(pq)
        if mask == goal_mask:
            return tolls
        if tolls > best.get((r, c, mask), 10**9):
            continue
        # Cardinal neighbors
        for _, dr, dc in CARDINAL_ACTIONS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and grid[nr, nc] >= 0:
                nmask = mask
                idx = stop_idx.get((nr, nc))
                if idx is not None:
                    nmask |= 1 << idx
                ntolls = tolls + int(toll_map[nr, nc])
                key = (nr, nc, nmask)
                if ntolls < best.get(key, 10**9):
                    best[key] = ntolls
                    heapq.heappush(pq, (ntolls, nr, nc, nmask))
        # Teleport neighbor
        dst = portal_lookup.get((r, c))
        if dst is not None:
            nr, nc = dst
            nmask = mask
            idx = stop_idx.get((nr, nc))
            if idx is not None:
                nmask |= 1 << idx
            key = (nr, nc, nmask)
            if tolls < best.get(key, 10**9):
                best[key] = tolls
                heapq.heappush(pq, (tolls, nr, nc, nmask))

    return 10**9


@dataclass
class CityEnvironment:
    """Complete search problem formulation for the Autonomous Delivery Agent."""

    instance_id: str
    grid: np.ndarray
    terrain_cost: Dict[str, int]
    obstacle_density: float
    start: Tuple[int, int]
    delivery_stops: List[Tuple[int, int]]
    twists: List[str]
    # Semester project fields preserved for reuse
    adversary: str
    slip_probability: float
    adversary_search_depth: int
    # Twist configurations
    teleport_pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]]
    teleport_cost: float
    toll_map: np.ndarray
    initial_budget: int
    drag_alpha: float
    # Derived structures
    cost_map: np.ndarray = field(init=False)
    portal_lookup: Dict[Tuple[int, int], Tuple[int, int]] = field(init=False)
    stop_to_idx: Dict[Tuple[int, int], int] = field(init=False)
    goal_mask: int = field(init=False)
    min_terrain_cost: float = field(init=False)

    def __post_init__(self) -> None:
        self.grid = np.asarray(self.grid, dtype=np.int64)
        self.cost_map = build_cost_map_vectorized(self.grid, self.terrain_cost)
        self.portal_lookup = {}
        for u, v in self.teleport_pairs:
            self.portal_lookup[u] = v
            self.portal_lookup[v] = u
        self.stop_to_idx = {pos: i for i, pos in enumerate(self.delivery_stops)}
        self.goal_mask = (1 << len(self.delivery_stops)) - 1
        self.min_terrain_cost = float(min(self.terrain_cost.values()))

    @property
    def grid_size(self) -> int:
        return int(self.grid.shape[0])

    @property
    def num_stops(self) -> int:
        return len(self.delivery_stops)

    @property
    def initial_state(self) -> State:
        mask = 0
        if self.start in self.stop_to_idx:
            mask |= 1 << self.stop_to_idx[self.start]
        return (self.start[0], self.start[1], mask, self.initial_budget)

    def is_goal(self, state: State) -> bool:
        return state[2] == self.goal_mask

    def undelivered_count(self, mask: int) -> int:
        return self.num_stops - mask.bit_count()

    def load_multiplier(self, mask: int) -> float:
        u = self.num_stops - mask.bit_count()
        return 1.0 + self.drag_alpha * u

    def get_successors(self, state: State) -> List[Tuple[str, State, float]]:
        """Return list of (action_name, next_state, step_cost) from state."""
        r, c, mask, budget = state
        n = self.grid_size
        mult = 1.0 + self.drag_alpha * (self.num_stops - mask.bit_count())
        grid = self.grid
        cost_map = self.cost_map
        toll_map = self.toll_map
        stop_to_idx = self.stop_to_idx

        successors: List[Tuple[str, State, float]] = []

        # Cardinal moves
        for action, dr, dc in CARDINAL_ACTIONS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and grid[nr, nc] >= 0:
                toll = int(toll_map[nr, nc])
                if toll <= budget:
                    nmask = mask
                    s_idx = stop_to_idx.get((nr, nc))
                    if s_idx is not None:
                        nmask |= 1 << s_idx
                    step_cost = float(cost_map[nr, nc]) * mult
                    successors.append((action, (nr, nc, nmask, budget - toll), step_cost))

        # Teleport tunnel action (Assigned Twist 1)
        dst = self.portal_lookup.get((r, c))
        if dst is not None:
            nr, nc = dst
            # Portals are placed on toll-free cells, check toll defensively anyway
            toll = int(toll_map[nr, nc])
            if toll <= budget:
                nmask = mask
                s_idx = stop_to_idx.get((nr, nc))
                if s_idx is not None:
                    nmask |= 1 << s_idx
                step_cost = self.teleport_cost * mult
                successors.append(("TELEPORT", (nr, nc, nmask, budget - toll), step_cost))

        return successors

    def clone_with_stops(
        self, stops: List[Tuple[int, int]], budget: Optional[int] = None
    ) -> "CityEnvironment":
        """Create a sub-problem on the exact same city with a subset of stops (e.g., for IDS/B.5)."""
        b = self.initial_budget if budget is None else budget
        return CityEnvironment(
            instance_id=f"{self.instance_id}_sub{len(stops)}",
            grid=self.grid.copy(),
            terrain_cost=dict(self.terrain_cost),
            obstacle_density=self.obstacle_density,
            start=self.start,
            delivery_stops=list(stops),
            twists=list(self.twists),
            adversary=self.adversary,
            slip_probability=self.slip_probability,
            adversary_search_depth=self.adversary_search_depth,
            teleport_pairs=list(self.teleport_pairs),
            teleport_cost=self.teleport_cost,
            toll_map=self.toll_map.copy(),
            initial_budget=b,
            drag_alpha=self.drag_alpha,
        )

    def summary_dict(self) -> Dict[str, object]:
        toll_cells = np.argwhere(self.toll_map > 0)
        return {
            "stamp": get_stamp(),
            "instance_id": self.instance_id,
            "grid_size": self.grid_size,
            "terrain_cost": self.terrain_cost,
            "obstacle_density": self.obstacle_density,
            "start": list(self.start),
            "delivery_stops": [list(s) for s in self.delivery_stops],
            "assigned_twists": self.twists[:2],
            "proposed_twist": PROPOSED_TWIST_NAME,
            "teleport_pairs": [[list(u), list(v)] for u, v in self.teleport_pairs],
            "teleport_base_cost": self.teleport_cost,
            "num_toll_gates": int(len(toll_cells)),
            "initial_budget": self.initial_budget,
            "drag_alpha": self.drag_alpha,
            "adversary": self.adversary,
            "slip_probability": self.slip_probability,
            "adversary_search_depth": self.adversary_search_depth,
        }


def _generate_twist_layers(
    instance_id: str,
    grid: np.ndarray,
    start: Tuple[int, int],
    stops: List[Tuple[int, int]],
    num_teleports: int = DEFAULT_NUM_TELEPORTS,
    toll_density: float = DEFAULT_TOLL_DENSITY,
    default_budget: int = DEFAULT_TOLL_BUDGET,
) -> Tuple[List[Tuple[Tuple[int, int], Tuple[int, int]]], np.ndarray, int]:
    """Deterministically generate teleport tunnels and toll gates from instance_id."""
    seed_int = int(hashlib.sha256(f"{instance_id}|twists_v1".encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(seed_int)
    n = grid.shape[0]
    reserved = {start, *stops}

    # Eligible passable cells not equal to start or stops
    free_cells = [
        (int(r), int(c))
        for r, c in np.argwhere(grid >= 0)
        if (int(r), int(c)) not in reserved
    ]

    # 1. Place bidirectional teleport tunnels spanning distant cells (>= 0.45 * n Manhattan apart)
    teleport_pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    used_portals = set()
    min_dist = max(8, int(0.45 * n))

    # Bias first portal endpoints near opposite quadrants so tunnels are strategically useful
    shuffled = list(free_cells)
    rng.shuffle(shuffled)
    for _ in range(num_teleports):
        placed = False
        for idx_a in range(len(shuffled)):
            u = shuffled[idx_a]
            if u in used_portals:
                continue
            for idx_b in range(idx_a + 1, len(shuffled)):
                v = shuffled[idx_b]
                if v in used_portals:
                    continue
                if abs(u[0] - v[0]) + abs(u[1] - v[1]) >= min_dist:
                    teleport_pairs.append((u, v))
                    used_portals.add(u)
                    used_portals.add(v)
                    placed = True
                    break
            if placed:
                break

    portal_lookup: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for u, v in teleport_pairs:
        portal_lookup[u] = v
        portal_lookup[v] = u

    # 2. Place toll gates preferentially on road (0) and grass (1) cells
    toll_map = np.zeros((n, n), dtype=np.int32)
    for r, c in free_cells:
        if (r, c) in used_portals:
            continue
        terrain = int(grid[r, c])
        if terrain == 0 and rng.random() < toll_density * 1.4:
            toll_map[r, c] = 2  # expressway road toll
        elif terrain == 1 and rng.random() < toll_density * 0.7:
            toll_map[r, c] = 1  # secondary toll

    # Guarantee solvability under initial_budget
    min_tolls = _min_tolls_to_deliver_all(grid, start, stops, toll_map, portal_lookup)
    budget = max(default_budget, min_tolls)
    return teleport_pairs, toll_map, budget


def create_environment_from_cms(
    cms_ids: List[str],
    *,
    num_teleports: int = DEFAULT_NUM_TELEPORTS,
    teleport_cost: float = DEFAULT_TELEPORT_COST,
    toll_density: float = DEFAULT_TOLL_DENSITY,
    budget_override: Optional[int] = None,
    drag_alpha: float = DEFAULT_DRAG_ALPHA,
    stop_move: Optional[Tuple[int, int, int]] = None,
    terrain_override: Optional[Dict[str, int]] = None,
) -> CityEnvironment:
    """Create the official OEL city environment with optional viva overrides."""
    inst, grid = make_instance(cms_ids)
    terrain_cost = dict(inst["terrain_cost"])
    if terrain_override:
        for k, v in terrain_override.items():
            if k not in terrain_cost:
                raise ValueError(f"Unknown terrain '{k}'. Must be one of {list(terrain_cost)}.")
            if v <= 0:
                raise ValueError("Terrain cost must be strictly positive.")
            terrain_cost[k] = int(v)

    start = tuple(inst["start"])
    stops = [tuple(s) for s in inst["delivery_stops"]]

    if stop_move is not None:
        idx, nr, nc = stop_move
        n = grid.shape[0]
        if not (0 <= idx < len(stops)):
            raise ValueError(f"Stop index {idx} out of range 0..{len(stops)-1}.")
        if not (0 <= nr < n and 0 <= nc < n):
            raise ValueError(f"New stop coordinates ({nr}, {nc}) out of bounds for {n}x{n} grid.")
        if grid[nr, nc] < 0:
            # Clear obstacle if viva instructor places stop on a previously blocked cell
            grid[nr, nc] = 0
        stops[idx] = (nr, nc)
        if not reachable(grid.tolist(), start, stops):
            raise ValueError(f"Moving stop {idx} to {(nr, nc)} made the city unreachable.")

    teleport_pairs, toll_map, default_budget = _generate_twist_layers(
        inst["instance_id"],
        grid,
        start,
        stops,
        num_teleports=num_teleports,
        toll_density=toll_density,
        default_budget=DEFAULT_TOLL_BUDGET,
    )
    budget = default_budget if budget_override is None else int(budget_override)
    # If user overrides budget below solvability floor, warn or clamp? Keep exact override so viva can test infeasibility too!

    twists = list(inst["twists"])
    if PROPOSED_TWIST_NAME not in twists:
        twists.append(PROPOSED_TWIST_NAME)

    return CityEnvironment(
        instance_id=inst["instance_id"],
        grid=grid,
        terrain_cost=terrain_cost,
        obstacle_density=float(inst["obstacle_density"]),
        start=start,
        delivery_stops=stops,
        twists=twists,
        adversary=str(inst["adversary"]),
        slip_probability=float(inst["slip_probability"]),
        adversary_search_depth=int(inst["adversary_search_depth"]),
        teleport_pairs=teleport_pairs,
        teleport_cost=float(teleport_cost),
        toll_map=toll_map,
        initial_budget=budget,
        drag_alpha=float(drag_alpha),
    )


def generate_random_scenarios(
    cms_ids: List[str], count: int = 20
) -> List[CityEnvironment]:
    """Generate `count` deterministic solvable random city scenarios seeded from CMS IDs."""
    base_key = "|".join(sorted(r.strip().upper() for r in cms_ids))
    scenarios: List[CityEnvironment] = []
    for k in range(1, count + 1):
        # Derive deterministic synthetic IDs from the group's CMS IDs
        scen_ids = [f"{base_key}_SCEN_{k:02d}_A", f"S{k:02d}_B", f"S{k:02d}_C"]
        env = create_environment_from_cms(scen_ids)
        scenarios.append(env)
    return scenarios


def simulate_simple_reflex_agent(
    env: CityEnvironment, max_steps: int = 40
) -> Dict[str, object]:
    """Demonstrate why a Simple Reflex Agent fails on our city (Part A.4).

    Rule (memoryless): Using only current cell coordinates and local passable neighbors
    (no delivered-stop memory, no visited-cell memory, no lookahead), always pick the
    passable neighbor that minimizes Manhattan distance to the fixed nearest stop coordinate
    (breaking ties by lowest terrain cost).
    """
    r, c = env.start
    budget = env.initial_budget
    delivered = set()
    trace: List[Tuple[int, int]] = [(r, c)]
    actions: List[str] = []
    failure_reason = "step_limit_reached"

    # A pure simple reflex agent has NO internal memory of which stops are already delivered,
    # so its condition-action rule can only react to its current (r, c) percept.
    # Rule: move toward the closest stop in Manhattan distance among ALL stops (fixed reflex table).
    for step in range(max_steps):
        if (r, c) in env.stop_to_idx:
            delivered.add(env.stop_to_idx[(r, c)])
            if len(delivered) == env.num_stops:
                failure_reason = "solved"
                break

        # Choose target stop purely by Manhattan distance from current percept (memoryless)
        target = min(
            env.delivery_stops,
            key=lambda s: (abs(s[0] - r) + abs(s[1] - c), s),
        )

        candidates = []
        for act, dr, dc in CARDINAL_ACTIONS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < env.grid_size and 0 <= nc < env.grid_size and env.grid[nr, nc] >= 0:
                toll = int(env.toll_map[nr, nc])
                if toll <= budget:
                    dist = abs(target[0] - nr) + abs(target[1] - nc)
                    candidates.append((dist, float(env.cost_map[nr, nc]), act, nr, nc, toll))

        if not candidates:
            failure_reason = "stranded_no_legal_moves"
            break

        candidates.sort()
        _, _, act, nr, nc, toll = candidates[0]
        r, c = nr, nc
        budget -= toll
        trace.append((r, c))
        actions.append(act)

        # Detect 2-cycle oscillation or repeated revisit of a stop
        if len(trace) >= 4 and trace[-1] == trace[-3] and trace[-2] == trace[-4]:
            if (r, c) in env.stop_to_idx or trace[-2] in env.stop_to_idx:
                failure_reason = f"oscillation_at_delivered_stop_{trace[-2]}_and_{trace[-1]}"
            else:
                failure_reason = f"oscillation_at_obstacle_pocket_{trace[-2]}_and_{trace[-1]}"
            break

    return {
        "stamp": get_stamp(),
        "failure_reason": failure_reason,
        "steps_taken": len(actions),
        "stops_delivered": len(delivered),
        "total_stops": env.num_stops,
        "trace": trace,
        "actions": actions,
        "final_budget": budget,
    }
