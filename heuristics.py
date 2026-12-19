"""Part B.3, B.4, and C.4: Custom admissible/consistent heuristic (TTLW-MST), baselines, ablations, and inadmissible heuristic.

All distance precomputations and MST computations are implemented from scratch.
"""

from __future__ import annotations

import heapq
import time
from typing import Dict, List, Tuple

import numpy as np

from environment import CARDINAL_ACTIONS, CityEnvironment, State


def _prim_mst_sorted_edges(nodes: List[int], weight_matrix: np.ndarray) -> Tuple[float, ...]:
    """Compute sorted (ascending) MST edge weights on `nodes` from scratch using Prim's algorithm."""
    k = len(nodes)
    if k <= 1:
        return ()
    in_tree = [False] * k
    min_edge = [float("inf")] * k
    in_tree[0] = True
    n0 = nodes[0]
    for j in range(1, k):
        min_edge[j] = float(weight_matrix[n0, nodes[j]])

    edges: List[float] = []
    for _ in range(k - 1):
        best_j = -1
        best_w = float("inf")
        for j in range(k):
            if not in_tree[j] and min_edge[j] < best_w:
                best_w = min_edge[j]
                best_j = j
        if best_j == -1:
            edges.append(float("inf"))
            break
        in_tree[best_j] = True
        edges.append(best_w)
        nb = nodes[best_j]
        for j in range(k):
            if not in_tree[j]:
                w = float(weight_matrix[nb, nodes[j]])
                if w < min_edge[j]:
                    min_edge[j] = w

    edges.sort()
    return tuple(edges)


def _backward_dijkstra_budget(
    env: CityEnvironment, target: Tuple[int, int], max_budget: int
) -> np.ndarray:
    """From-scratch backward Dijkstra computing D_rel(cell -> target; b) for all b in 0..max_budget.

    Returns array of shape (max_budget + 1, N, N) where entry [b, r, c] is the exact minimum
    base traversal cost (terrain + teleports, ignoring cargo drag) to move from (r, c) to `target`
    while spending at most `b` toll credits.
    """
    n = env.grid_size
    grid = env.grid
    cost_map = env.cost_map
    toll_map = env.toll_map
    portal_lookup = env.portal_lookup
    tp_cost = env.teleport_cost

    # dist[t, r, c] = min base cost from (r, c) to target using EXACTLY (or <=) t tolls
    dist = np.full((max_budget + 1, n, n), np.inf, dtype=np.float64)
    tr, tc = target
    dist[0, tr, tc] = 0.0
    pq: List[Tuple[float, int, int, int]] = [(0.0, 0, tr, tc)]

    while pq:
        d, used_t, vr, vc = heapq.heappop(pq)
        if d > dist[used_t, vr, vc] + 1e-12:
            continue

        # Forward move into (vr, vc) pays cost_map[vr, vc] and toll_map[vr, vc]
        cell_cost = float(cost_map[vr, vc])
        cell_toll = int(toll_map[vr, vc])
        nt = used_t + cell_toll
        if nt <= max_budget:
            nd = d + cell_cost
            for _, dr, dc in CARDINAL_ACTIONS:
                # Predecessor ur, uc such that (ur, uc) -> (vr, vc)
                ur, uc = vr - dr, vc - dc
                if 0 <= ur < n and 0 <= uc < n and grid[ur, uc] >= 0:
                    if nd + 1e-12 < dist[nt, ur, uc]:
                        dist[nt, ur, uc] = nd
                        heapq.heappush(pq, (nd, nt, ur, uc))

        # Backward teleport: if (vr, vc) is a portal endpoint, predecessor is its paired portal (ur, uc)
        pred_portal = portal_lookup.get((vr, vc))
        if pred_portal is not None:
            ur, uc = pred_portal
            tp_nt = used_t + cell_toll
            if tp_nt <= max_budget:
                tp_nd = d + tp_cost
                if tp_nd + 1e-12 < dist[tp_nt, ur, uc]:
                    dist[tp_nt, ur, uc] = tp_nd
                    heapq.heappush(pq, (tp_nd, tp_nt, ur, uc))

    # Convert to cumulative minimum over budget b (spending AT MOST b tolls)
    for b in range(1, max_budget + 1):
        np.minimum(dist[b], dist[b - 1], out=dist[b])
    return dist


def _backward_dijkstra_unconstrained(
    env: CityEnvironment, target: Tuple[int, int]
) -> np.ndarray:
    """From-scratch backward 2D Dijkstra ignoring toll budget limits (for No-Budget ablation)."""
    n = env.grid_size
    grid = env.grid
    cost_map = env.cost_map
    portal_lookup = env.portal_lookup
    tp_cost = env.teleport_cost

    dist = np.full((n, n), np.inf, dtype=np.float64)
    tr, tc = target
    dist[tr, tc] = 0.0
    pq: List[Tuple[float, int, int]] = [(0.0, tr, tc)]

    while pq:
        d, vr, vc = heapq.heappop(pq)
        if d > dist[vr, vc] + 1e-12:
            continue

        nd = d + float(cost_map[vr, vc])
        for _, dr, dc in CARDINAL_ACTIONS:
            ur, uc = vr - dr, vc - dc
            if 0 <= ur < n and 0 <= uc < n and grid[ur, uc] >= 0:
                if nd + 1e-12 < dist[ur, uc]:
                    dist[ur, uc] = nd
                    heapq.heappush(pq, (nd, ur, uc))

        pred_portal = portal_lookup.get((vr, vc))
        if pred_portal is not None:
            ur, uc = pred_portal
            tp_nd = d + tp_cost
            if tp_nd + 1e-12 < dist[ur, uc]:
                dist[ur, uc] = tp_nd
                heapq.heappush(pq, (tp_nd, ur, uc))

    return dist


def _manhattan_teleport_apsp(env: CityEnvironment) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """Build exact all-pairs shortest path over portal endpoints using c_min * Manhattan + c_tp.

    This enables O(T^2) exact teleport-aware admissible Manhattan distance between any two grid cells.
    """
    portals: List[Tuple[int, int]] = []
    for u, v in env.teleport_pairs:
        portals.append(u)
        portals.append(v)
    m = len(portals)
    c_min = env.min_terrain_cost
    dist = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(m):
            if i != j:
                dist[i, j] = c_min * (
                    abs(portals[i][0] - portals[j][0]) + abs(portals[i][1] - portals[j][1])
                )
    for pair_idx in range(len(env.teleport_pairs)):
        a, b = 2 * pair_idx, 2 * pair_idx + 1
        dist[a, b] = min(dist[a, b], env.teleport_cost)
        dist[b, a] = min(dist[b, a], env.teleport_cost)
    # Floyd-Warshall on tiny 2T x 2T portal graph (2T = 6)
    for k in range(m):
        for i in range(m):
            for j in range(m):
                cand = dist[i, k] + dist[k, j]
                if cand < dist[i, j]:
                    dist[i, j] = cand
    return portals, dist


class HeuristicSuite:
    """Precomputed oracle providing our custom TTLW-MST heuristic, baselines, ablations, and inadmissible variant."""

    def __init__(self, env: CityEnvironment) -> None:
        t0 = time.perf_counter()
        self.env = env
        self.k = env.num_stops
        self.max_b = env.initial_budget
        self.alpha = env.drag_alpha
        self.c_min = env.min_terrain_cost

        # 1. Precompute teleport-aware admissible Manhattan tables for every (stop, cell)
        self.portals, self.portal_apsp = _manhattan_teleport_apsp(env)
        self.man_tp_to_stop = self._precompute_manhattan_tp_tables()
        self.man_tp_stop_mat = np.zeros((self.k, self.k), dtype=np.float64)
        for i, si in enumerate(env.delivery_stops):
            for j, sj in enumerate(env.delivery_stops):
                self.man_tp_stop_mat[i, j] = self.man_tp_to_stop[j, si[0], si[1]]

        # 2. Precompute budget-aware terrain+teleport relaxed distances D_rel(cell -> stop; b)
        self.dist_budget = np.empty(
            (self.k, self.max_b + 1, env.grid_size, env.grid_size), dtype=np.float64
        )
        self.dist_unconstrained = np.empty(
            (self.k, env.grid_size, env.grid_size), dtype=np.float64
        )
        for s_idx, stop in enumerate(env.delivery_stops):
            self.dist_budget[s_idx] = _backward_dijkstra_budget(env, stop, self.max_b)
            self.dist_unconstrained[s_idx] = _backward_dijkstra_unconstrained(env, stop)

        # 3. Symmetrized stop-to-stop lower-bound matrices for every budget b (and unconstrained)
        self.sym_stop_budget = np.zeros((self.max_b + 1, self.k, self.k), dtype=np.float64)
        for b in range(self.max_b + 1):
            for i, si in enumerate(env.delivery_stops):
                for j, sj in enumerate(env.delivery_stops):
                    d_ij = self.dist_budget[j, b, si[0], si[1]]
                    d_ji = self.dist_budget[i, b, sj[0], sj[1]]
                    self.sym_stop_budget[b, i, j] = min(d_ij, d_ji)

        self.sym_stop_unconstrained = np.zeros((self.k, self.k), dtype=np.float64)
        for i, si in enumerate(env.delivery_stops):
            for j, sj in enumerate(env.delivery_stops):
                d_ij = self.dist_unconstrained[j, si[0], si[1]]
                d_ji = self.dist_unconstrained[i, sj[0], sj[1]]
                self.sym_stop_unconstrained[i, j] = min(d_ij, d_ji)

        # 4. Precompute sorted MST edge tuples and load-weighted MST sums for every (mask, budget)
        num_masks = 1 << self.k
        self.undelivered_lists: List[Tuple[int, ...]] = []
        for mask in range(num_masks):
            self.undelivered_lists.append(
                tuple(i for i in range(self.k) if not (mask & (1 << i)))
            )

        self.lw_mst_budget = np.zeros((num_masks, self.max_b + 1), dtype=np.float64)
        self.plain_mst_budget = np.zeros((num_masks, self.max_b + 1), dtype=np.float64)
        self.lw_mst_unconstrained = np.zeros(num_masks, dtype=np.float64)
        self.lw_mst_man_tp = np.zeros(num_masks, dtype=np.float64)

        for mask in range(num_masks):
            rem = list(self.undelivered_lists[mask])
            u = len(rem)
            if u <= 1:
                continue
            # Load multipliers for legs 2..u sorted descending: 1+alpha*(u-1), ..., 1+alpha*1
            for b in range(self.max_b + 1):
                edges = _prim_mst_sorted_edges(rem, self.sym_stop_budget[b])
                self.plain_mst_budget[mask, b] = sum(edges)
                self.lw_mst_budget[mask, b] = sum(
                    (1.0 + self.alpha * (u - 1 - idx)) * e for idx, e in enumerate(edges)
                )

            edges_unc = _prim_mst_sorted_edges(rem, self.sym_stop_unconstrained)
            self.lw_mst_unconstrained[mask] = sum(
                (1.0 + self.alpha * (u - 1 - idx)) * e for idx, e in enumerate(edges_unc)
            )

            edges_man = _prim_mst_sorted_edges(rem, self.man_tp_stop_mat)
            self.lw_mst_man_tp[mask] = sum(
                (1.0 + self.alpha * (u - 1 - idx)) * e for idx, e in enumerate(edges_man)
            )

        self.precompute_time_s = time.perf_counter() - t0

    def _precompute_manhattan_tp_tables(self) -> np.ndarray:
        """Vectorized precomputation of teleport-aware admissible scaled Manhattan to every stop."""
        n = self.env.grid_size
        rows = np.arange(n)[:, None]
        cols = np.arange(n)[None, :]
        c_min = self.c_min
        m = len(self.portals)

        # Distance from every cell to every portal endpoint
        if m > 0:
            cell_to_portal = np.empty((m, n, n), dtype=np.float64)
            for p_idx, (pr, pc) in enumerate(self.portals):
                cell_to_portal[p_idx] = c_min * (np.abs(rows - pr) + np.abs(cols - pc))

        out = np.empty((self.k, n, n), dtype=np.float64)
        for s_idx, (sr, sc) in enumerate(self.env.delivery_stops):
            direct = c_min * (np.abs(rows - sr) + np.abs(cols - sc))
            if m > 0:
                portal_to_stop = np.array(
                    [c_min * (abs(pr - sr) + abs(pc - sc)) for pr, pc in self.portals],
                    dtype=np.float64,
                )
                # Best cost from portal i to stop via 0 or more teleports: min_j (apsp[i,j] + p2s[j])
                best_from_portal = np.min(self.portal_apsp + portal_to_stop[None, :], axis=1)
                via_portal = np.min(cell_to_portal + best_from_portal[:, None, None], axis=0)
                out[s_idx] = np.minimum(direct, via_portal)
            else:
                out[s_idx] = direct
        return out

    # -------------------- Baselines (Part B.3) --------------------

    def h_baseline_nearest(self, state: State) -> float:
        """Baseline 1: Teleport-aware admissible scaled Manhattan distance to nearest undelivered stop."""
        r, c, mask, _ = state
        rem = self.undelivered_lists[mask]
        if not rem:
            return 0.0
        table = self.man_tp_to_stop
        best = float("inf")
        for s_idx in rem:
            d = float(table[s_idx, r, c])
            if d < best:
                best = d
        return best

    def h_baseline_farthest(self, state: State) -> float:
        """Baseline 2: Teleport-aware admissible scaled Manhattan distance to farthest undelivered stop."""
        r, c, mask, _ = state
        rem = self.undelivered_lists[mask]
        if not rem:
            return 0.0
        table = self.man_tp_to_stop
        worst = 0.0
        for s_idx in rem:
            d = float(table[s_idx, r, c])
            if d > worst:
                worst = d
        return worst

    # -------------------- Custom Heuristic (Part B.3) --------------------

    def h_custom(self, state: State) -> float:
        """TTLW-MST: Teleport- & Terrain-Relaxed Budget-Aware Load-Weighted MST Heuristic.

        Provably admissible and consistent across all three twists.
        """
        r, c, mask, budget = state
        rem = self.undelivered_lists[mask]
        u = len(rem)
        if u == 0:
            return 0.0
        b = budget if budget <= self.max_b else self.max_b
        table = self.dist_budget
        d_conn = float("inf")
        for s_idx in rem:
            d = float(table[s_idx, b, r, c])
            if d < d_conn:
                d_conn = d
        return (1.0 + self.alpha * u) * d_conn + float(self.lw_mst_budget[mask, b])

    # -------------------- Ablation Variants (Part C.4) --------------------

    def h_ablation_no_load(self, state: State) -> float:
        """Ablation: Remove Cargo-Weight load scaling (alpha=0 in heuristic)."""
        r, c, mask, budget = state
        rem = self.undelivered_lists[mask]
        if not rem:
            return 0.0
        b = budget if budget <= self.max_b else self.max_b
        table = self.dist_budget
        d_conn = min(float(table[s_idx, b, r, c]) for s_idx in rem)
        return d_conn + float(self.plain_mst_budget[mask, b])

    def h_ablation_no_budget(self, state: State) -> float:
        """Ablation: Ignore toll budget in relaxed distances (use unconstrained D_rel)."""
        r, c, mask, _ = state
        rem = self.undelivered_lists[mask]
        u = len(rem)
        if u == 0:
            return 0.0
        table = self.dist_unconstrained
        d_conn = min(float(table[s_idx, r, c]) for s_idx in rem)
        return (1.0 + self.alpha * u) * d_conn + float(self.lw_mst_unconstrained[mask])

    def h_ablation_no_mst(self, state: State) -> float:
        """Ablation: Remove MST component (keep only load-weighted connector)."""
        r, c, mask, budget = state
        rem = self.undelivered_lists[mask]
        u = len(rem)
        if u == 0:
            return 0.0
        b = budget if budget <= self.max_b else self.max_b
        table = self.dist_budget
        d_conn = min(float(table[s_idx, b, r, c]) for s_idx in rem)
        return (1.0 + self.alpha * u) * d_conn

    def h_ablation_no_terrain(self, state: State) -> float:
        """Ablation: Replace terrain-relaxed distances with teleport-aware Manhattan."""
        r, c, mask, _ = state
        rem = self.undelivered_lists[mask]
        u = len(rem)
        if u == 0:
            return 0.0
        table = self.man_tp_to_stop
        d_conn = min(float(table[s_idx, r, c]) for s_idx in rem)
        return (1.0 + self.alpha * u) * d_conn + float(self.lw_mst_man_tp[mask])

    # -------------------- Inadmissible Heuristic (Part B.4) --------------------

    def make_inadmissible_weighted(self, weight: float = 2.0):
        """Return weighted inadmissible heuristic w * h_custom(s) (w > 1)."""
        def _h(state: State) -> float:
            return weight * self.h_custom(state)
        return _h

    def h_inadmissible_sum_distances(self, state: State) -> float:
        """Inadmissible heuristic: sum of load-scaled relaxed distances to all remaining stops."""
        r, c, mask, budget = state
        rem = self.undelivered_lists[mask]
        u = len(rem)
        if u == 0:
            return 0.0
        b = budget if budget <= self.max_b else self.max_b
        table = self.dist_budget
        return (1.0 + self.alpha * u) * sum(float(table[s_idx, b, r, c]) for s_idx in rem)
