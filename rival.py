"""rival.py -- Task 1: Rival Agent (adversarial search), written from scratch.

Game
----
A 7x7 window of our city is cut around the vehicle.  Vehicle (MAX) and rival (the 'chaser' of our instance,
lookahead depth 3) alternate turns.  Moves: N/S/E/W onto a passable window cell (stay only if boxed in).
  * vehicle wins  : reaches the local goal (= the farthest cell of the OEL-planned route that lies in the window,
                    i.e. the stop itself when the stop is inside the window)
  * vehicle loses : rival moves onto the vehicle, or vehicle moves onto the rival (interception)
  * draw          : move limit or fuel exhausted
Search: Minimax and Alpha-Beta (both ours, generic over any Game).  Nodes = every state visited (root+leaves).

Evaluation (vehicle's view, six hand-designed features, weights tuned by experiment)
  f1 progress      = -cost_to_goal / initial_cost_to_goal      (distance to next stop, terrain weighted)
  f2 rival_dist    = min(path_steps(vehicle, rival), 6) / 6    (distance to rival)
  f3 fuel          = fuel_left / fuel_start                    (remaining fuel)
  f4 danger        = 1 if rival within 1 step else 0           (negative weight: imminent interception)
  f5 mobility      = free_neighbours / 4                       (avoid dead ends / corners)
  f6 imminent      = 1 if goal within 1 step                   (delivery about to happen)
'Parcels delivered' is realised by the terminal win value (+WIN) because the local game has one goal.

Slip: with p = instance slip_probability the executed move is replaced by a random other legal move; the vehicle
then REPLANS (route to the goal recomputed from the new cell, fresh search).  Counted as a replan.
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import oel_bridge as ob

Cell = Tuple[int, int]
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))
WIN = 1000.0
ONGOING, V_WIN, V_LOSS, DRAW = 0, 1, 2, 3
INF = float("inf")
FEATURES = ["progress", "rival_dist", "fuel", "danger", "mobility", "imminent"]
DEFAULT_WEIGHTS = np.array([10.0, 3.0, 2.0, -8.0, 1.0, 4.0])
# state tuple: (vr, vc, rr, rc, fuel, vmoves, mover, status)   mover: 0 vehicle, 1 rival


# ============================================================================ the local game
class LocalGame:
    def __init__(self, cost: np.ndarray, goal: Cell, fuel0: Optional[float] = None, max_vmoves: int = 18):
        self.cost = cost
        self.size = cost.shape[0]
        self.goal = goal
        self.max_vmoves = max_vmoves
        self.fuel0 = fuel0 if fuel0 is not None else 1e9
        self.has_fuel = fuel0 is not None
        s = self.size
        self.passable = np.isfinite(cost)
        self.nbrs: Dict[Cell, List[Cell]] = {}
        for r in range(s):
            for c in range(s):
                if self.passable[r, c]:
                    self.nbrs[(r, c)] = [(r + dr, c + dc) for dr, dc in MOVES
                                         if 0 <= r + dr < s and 0 <= c + dc < s and self.passable[r + dr, c + dc]]
        self.steps = self._all_pairs_bfs()
        self.replan()

    def _all_pairs_bfs(self) -> np.ndarray:
        s = self.size
        d = np.full((s, s, s, s), 99, dtype=np.int16)
        for src in self.nbrs:
            d[src][src] = 0
            q = deque([src])
            while q:
                u = q.popleft()
                for v in self.nbrs[u]:
                    if d[src][v] == 99:
                        d[src][v] = d[src][u] + 1
                        q.append(v)
        return d

    def replan(self) -> None:
        """(Re)build the cost-to-goal table by backward Dijkstra (this is the vehicle's local route plan)."""
        s = self.size
        dist = np.full((s, s), INF)
        dist[self.goal] = 0.0
        pq = [(0.0, self.goal)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v in self.nbrs[u]:           # moving v -> u pays cost[u]
                nd = d + float(self.cost[u])
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        self.dist_goal = dist

    def path_from(self, pos: Cell) -> List[Cell]:
        """Greedy descent of the cost-to-goal table = shortest local route (used by the greedy baseline)."""
        path = [pos]
        while path[-1] != self.goal and len(path) < 60:
            u = path[-1]
            nxt = min(self.nbrs[u], key=lambda v: (self.dist_goal[v] + 0.0, v), default=u)
            if self.dist_goal[nxt] >= self.dist_goal[u]:
                break
            path.append(nxt)
        return path

    # ---- game interface used by the generic search
    def initial_state(self, vpos: Cell, rpos: Cell) -> tuple:
        return (vpos[0], vpos[1], rpos[0], rpos[1], self.fuel0, 0, 0, ONGOING)

    def terminal(self, s: tuple) -> bool:
        return s[7] != ONGOING

    def mover(self, s: tuple) -> int:
        return s[6]

    def actions(self, s: tuple) -> List[Cell]:
        pos = (s[0], s[1]) if s[6] == 0 else (s[2], s[3])
        n = self.nbrs[pos]
        return n if n else [pos]

    def result(self, s: tuple, a: Cell) -> tuple:
        vr, vc, rr, rc, fuel, vm, mv, _ = s
        if mv == 0:
            fuel2 = fuel - float(self.cost[a]) if a != (vr, vc) else fuel
            vm2 = vm + 1
            if a == (rr, rc):
                st = V_LOSS
            elif a == self.goal:
                st = V_WIN
            elif self.has_fuel and fuel2 <= 0:
                st = DRAW
            elif vm2 >= self.max_vmoves:
                st = DRAW
            else:
                st = ONGOING
            return (a[0], a[1], rr, rc, fuel2, vm2, 1, st)
        st = V_LOSS if a == (vr, vc) else ONGOING
        return (vr, vc, a[0], a[1], fuel, vm, 0, st)

    def terminal_value(self, s: tuple, d: int) -> float:
        st = s[7]
        if st == V_WIN:
            return WIN + d
        if st == V_LOSS:
            return -WIN - d
        return 0.0


# ============================================================================ evaluation functions
class VehicleEval:
    """Vehicle-perspective evaluation: weighted sum of 6 features (see module docstring)."""

    def __init__(self, game: LocalGame, weights: Sequence[float], start: Cell):
        self.g = game
        self.w = np.asarray(weights, dtype=float)
        self.d0 = max(float(game.dist_goal[start]), 1e-9)

    def features(self, s: tuple) -> np.ndarray:
        g = self.g
        v, r = (s[0], s[1]), (s[2], s[3])
        dgoal = g.dist_goal[v]
        dr = int(g.steps[v][r])
        f_prog = -min(dgoal, 3 * self.d0) / self.d0
        f_riv = min(dr, 6) / 6.0
        f_fuel = max(s[4], 0.0) / g.fuel0 if g.has_fuel else 1.0
        f_dang = 1.0 if dr <= 1 else 0.0
        f_mob = len(g.nbrs[v]) / 4.0
        f_imm = 1.0 if int(g.steps[v][g.goal]) <= 1 else 0.0
        return np.array([f_prog, f_riv, f_fuel, f_dang, f_mob, f_imm])

    def __call__(self, s: tuple, d: int) -> float:
        if s[7] != ONGOING:
            return self.g.terminal_value(s, d)
        return float(self.w @ self.features(s))


class ChaserEval:
    """The rival's own evaluation (rival perspective): get as close to the vehicle as possible; catch = +WIN."""

    def __init__(self, game: LocalGame):
        self.g = game

    def __call__(self, s: tuple, d: int) -> float:
        if s[7] == V_LOSS:
            return WIN + d
        return -float(self.g.steps[(s[0], s[1])][(s[2], s[3])])


# ============================================================================ Minimax and Alpha-Beta (from scratch)
@dataclass
class Stats:
    nodes: int = 0


def _minimax(game, s, d, ev, root, st: Stats) -> float:
    st.nodes += 1
    if game.terminal(s) or d == 0:
        return ev(s, d)
    if game.mover(s) == root:
        best = -INF
        for a in game.actions(s):
            best = max(best, _minimax(game, game.result(s, a), d - 1, ev, root, st))
        return best
    best = INF
    for a in game.actions(s):
        best = min(best, _minimax(game, game.result(s, a), d - 1, ev, root, st))
    return best


def minimax_decision(game, s, depth: int, ev, st: Optional[Stats] = None) -> Tuple[float, Cell]:
    st = st or Stats()
    st.nodes += 1
    root = game.mover(s)
    best_v, best_a = -INF, None
    for a in game.actions(s):
        v = _minimax(game, game.result(s, a), depth - 1, ev, root, st)
        if v > best_v:
            best_v, best_a = v, a
    return best_v, best_a


def _alphabeta(game, s, d, alpha, beta, ev, root, st: Stats) -> float:
    st.nodes += 1
    if game.terminal(s) or d == 0:
        return ev(s, d)
    if game.mover(s) == root:
        v = -INF
        for a in game.actions(s):
            v = max(v, _alphabeta(game, game.result(s, a), d - 1, alpha, beta, ev, root, st))
            alpha = max(alpha, v)
            if alpha >= beta:
                break                       # beta cut-off
        return v
    v = INF
    for a in game.actions(s):
        v = min(v, _alphabeta(game, game.result(s, a), d - 1, alpha, beta, ev, root, st))
        beta = min(beta, v)
        if alpha >= beta:
            break                           # alpha cut-off
    return v


def alphabeta_decision(game, s, depth: int, ev, st: Optional[Stats] = None) -> Tuple[float, Cell]:
    st = st or Stats()
    st.nodes += 1
    root = game.mover(s)
    best_v, best_a, alpha = -INF, None, -INF
    for a in game.actions(s):
        v = _alphabeta(game, game.result(s, a), depth - 1, alpha, INF, ev, root, st)
        if v > best_v:
            best_v, best_a = v, a
        alpha = max(alpha, best_v)
    return best_v, best_a


# ============================================================================ agents
class VehicleAgent:
    def __init__(self, algo: str = "alphabeta", depth: int = 3, weights: Optional[Sequence[float]] = None, name: str = ""):
        self.algo, self.depth = algo, depth
        self.weights = np.asarray(DEFAULT_WEIGHTS if weights is None else weights, dtype=float)
        self.name = name or f"{algo}(d={depth})"

    def choose(self, game: LocalGame, s: tuple, start: Cell, st: Stats, ev: Optional[VehicleEval] = None) -> Cell:
        pos = (s[0], s[1])
        if self.algo == "greedy":                          # baseline: follow the local shortest route, ignore rival
            p = game.path_from(pos)
            return p[1] if len(p) > 1 else pos
        ev = ev or VehicleEval(game, self.weights, start)
        fn = minimax_decision if self.algo == "minimax" else alphabeta_decision
        return fn(game, s, self.depth, ev, st)[1]


def rival_move(game: LocalGame, s: tuple, depth: int = 3, st: Optional[Stats] = None) -> Cell:
    """Chaser: alpha-beta of its own depth against the vehicle assumed to flee."""
    return alphabeta_decision(game, s, depth, ChaserEval(game), st)[1]


# ============================================================================ scenarios and one game
@dataclass
class Scenario:
    cost: np.ndarray
    origin: Cell
    vstart: Cell
    rstart: Cell
    goal: Cell
    fuel0: float
    stop: Cell


def cut_window(bridge: ob.OELBridge, center: Cell, size: int = 7, cost_map: Optional[np.ndarray] = None):
    n = bridge.n
    r0 = int(min(max(center[0] - size // 2, 0), n - size))
    c0 = int(min(max(center[1] - size // 2, 0), n - size))
    cm = bridge.base_cost_map if cost_map is None else cost_map
    return cm[r0:r0 + size, c0:c0 + size].copy(), (r0, c0)


def waypoint_in_window(route_cells: Sequence[Cell], origin: Cell, size: int = 7) -> Optional[Cell]:
    """Farthest cell of the planned route that is reached through consecutive in-window steps (global coords)."""
    r0, c0 = origin
    last = None
    prev = route_cells[0]
    for c in route_cells[1:]:
        if not (r0 <= c[0] < r0 + size and c[1] <= c0 + size - 1 and c[1] >= c0):
            break
        if abs(c[0] - prev[0]) + abs(c[1] - prev[1]) != 1:   # teleport hop: stop
            break
        last, prev = c, c
    return last


def make_scenarios(bridge: ob.OELBridge, n: int, seed: int, size: int = 7) -> List[Scenario]:
    rng = np.random.default_rng(seed)
    out: List[Scenario] = []
    while len(out) < n:
        start = bridge.random_free_cell(rng)
        stop = bridge.stops[int(rng.integers(len(bridge.stops)))]
        if abs(start[0] - stop[0]) + abs(start[1] - stop[1]) < 5:
            continue
        route = bridge.plan(start, [stop])
        cost, origin = cut_window(bridge, start, size)
        wp = waypoint_in_window(route.cells, origin, size)
        if wp is None:
            continue
        vloc = (start[0] - origin[0], start[1] - origin[1])
        gloc = (wp[0] - origin[0], wp[1] - origin[1])
        if abs(vloc[0] - gloc[0]) + abs(vloc[1] - gloc[1]) < 3:
            continue
        g = LocalGame(cost, gloc)
        if not np.isfinite(g.dist_goal[vloc]):
            continue
        # rival spawns 4..7 path-steps from the vehicle (uniformly random, never on the goal)
        cands = sorted(c for c in g.nbrs if 4 <= g.steps[vloc][c] <= 7 and c != gloc)
        if not cands:
            continue
        rloc = cands[int(rng.integers(len(cands)))]
        out.append(Scenario(cost, origin, vloc, rloc, gloc, 1.8 * float(g.dist_goal[vloc]) + 4.0, stop))
    return out


@dataclass
class GameResult:
    outcome: str
    vmoves: int
    slips: int
    replans: int
    v_nodes: int
    r_nodes: int
    path: List[Cell] = field(default_factory=list)


def play_game(sc: Scenario, agent: VehicleAgent, rival_depth: int, slip_p: float, rng: np.random.Generator) -> GameResult:
    game = LocalGame(sc.cost, sc.goal, fuel0=sc.fuel0)
    s = game.initial_state(sc.vstart, sc.rstart)
    ev = VehicleEval(game, agent.weights, sc.vstart)
    vst, rst = Stats(), Stats()
    slips = replans = 0
    path = [sc.vstart]
    while not game.terminal(s):
        a = agent.choose(game, s, sc.vstart, vst, ev)
        if rng.random() < slip_p:                         # SLIP: executed move differs from the intended one
            alts = [m for m in game.actions(s) if m != a]
            if alts:
                a = alts[int(rng.integers(len(alts)))]
                slips += 1
        s = game.result(s, a)
        path.append((s[0], s[1]))
        if slips > replans:                               # replan from the new cell
            game.replan()
            replans += 1
        if game.terminal(s):
            break
        s = game.result(s, rival_move(game, s, rival_depth, rst))
    outcome = {V_WIN: "win", V_LOSS: "loss", DRAW: "draw"}[s[7]]
    return GameResult(outcome, s[5], slips, replans, vst.nodes, rst.nodes, path)


# ============================================================================ experiments
def wilson(k: int, n: int) -> Tuple[float, float]:
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    return float(ci.low), float(ci.high)


def t_ci(x: Sequence[float]) -> Tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()), 0.0
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))


def exp_node_counts(bridge, scenarios, depths=range(1, 7)) -> pd.DataFrame:
    rows = []
    for d in depths:
        mm, ab = [], []
        for sc in scenarios:
            g = LocalGame(sc.cost, sc.goal, fuel0=sc.fuel0)
            ev = VehicleEval(g, DEFAULT_WEIGHTS, sc.vstart)
            s0 = g.initial_state(sc.vstart, sc.rstart)
            a, b = Stats(), Stats()
            v1, a1 = minimax_decision(g, s0, d, ev, a)
            v2, a2 = alphabeta_decision(g, s0, d, ev, b)
            assert abs(v1 - v2) < 1e-9 and a1 == a2, "alpha-beta must agree with minimax"
            mm.append(a.nodes)
            ab.append(b.nodes)
        m1, c1 = t_ci(mm)
        m2, c2 = t_ci(ab)
        rows.append({"depth": d, "minimax_nodes_mean": round(m1, 1), "minimax_ci95": round(c1, 1),
                     "alphabeta_nodes_mean": round(m2, 1), "alphabeta_ci95": round(c2, 1),
                     "reduction_pct": round(100 * (1 - m2 / m1), 1), "positions": len(scenarios), "same_decision": True})
    return pd.DataFrame(rows)


def run_batch(scenarios, agent, rival_depth, slip_p, seed) -> List[GameResult]:
    return [play_game(sc, agent, rival_depth, slip_p, np.random.default_rng([seed, i])) for i, sc in enumerate(scenarios)]


def exp_tune_weights(scenarios, rival_depth, slip_p, n_candidates=12, seed=7) -> Tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    cands = [DEFAULT_WEIGHTS.copy()]
    for _ in range(n_candidates - 1):
        cands.append(DEFAULT_WEIGHTS * np.exp(rng.normal(0, 0.8, size=len(DEFAULT_WEIGHTS))))
    rows = []
    for i, w in enumerate(cands):
        res = run_batch(scenarios, VehicleAgent("alphabeta", 3, w), rival_depth, slip_p, seed=999)
        wins = sum(r.outcome == "win" for r in res)
        losses = sum(r.outcome == "loss" for r in res)
        rows.append({"candidate": i, **{f"w_{f}": round(float(x), 2) for f, x in zip(FEATURES, w)},
                     "wins": wins, "losses": losses, "score": wins - 2 * losses,
                     "mean_moves": round(float(np.mean([r.vmoves for r in res])), 2)})
    df = pd.DataFrame(rows)
    best = df.sort_values(["score", "mean_moves"], ascending=[False, True]).iloc[0]
    return df, cands[int(best["candidate"])]


def summarize(name: str, res: List[GameResult]) -> dict:
    n = len(res)
    w, d, l = (sum(r.outcome == k for r in res) for k in ("win", "draw", "loss"))
    moves = sum(r.vmoves for r in res)
    row = {"agent": name, "games": n, "wins": w, "draws": d, "losses": l}
    for k, v in (("win", w), ("draw", d), ("loss", l)):
        lo, hi = wilson(v, n)
        row.update({f"{k}_rate": round(v / n, 3), f"{k}_ci95_lo": round(lo, 3), f"{k}_ci95_hi": round(hi, 3)})
    sl = [r.slips for r in res]
    m, c = t_ci(sl)
    row.update({"mean_vehicle_moves": round(moves / n, 2), "mean_slips_per_game": round(m, 2), "slips_ci95": round(c, 2),
                "games_needing_replan_pct": round(100 * np.mean([r.replans > 0 for r in res]), 1),
                "replans_per_100_moves": round(100 * sum(r.replans for r in res) / max(moves, 1), 1),
                "mean_vehicle_nodes_per_game": round(float(np.mean([r.v_nodes for r in res])), 1)})
    return row


def main(n_games: int = 60, n_tune: int = 40, n_positions: int = 60) -> Dict[str, object]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    br = ob.get_bridge()
    rival_depth, slip_p = br.env.adversary_search_depth, br.env.slip_probability
    ob.banner(f"TASK 1 RIVAL: adversary={br.env.adversary} depth={rival_depth} slip={slip_p} window=7x7")

    # 1) node counts
    pos = make_scenarios(br, n_positions, seed=11)
    df_nodes = exp_node_counts(br, pos)
    ob.save_table(df_nodes, "task1_nodes_minimax_vs_alphabeta", "Task 1: nodes searched per depth")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.errorbar(df_nodes.depth, df_nodes.minimax_nodes_mean, yerr=df_nodes.minimax_ci95, marker="o", label="Minimax", capsize=3)
    ax.errorbar(df_nodes.depth, df_nodes.alphabeta_nodes_mean, yerr=df_nodes.alphabeta_ci95, marker="s", label="Alpha-Beta", capsize=3)
    ax.set_yscale("log"); ax.set_xlabel("search depth (plies)"); ax.set_ylabel("nodes searched (mean, 95% CI)")
    ax.set_title(f"Minimax vs Alpha-Beta nodes ({n_positions} positions)"); ax.legend(); ax.grid(alpha=.3)
    ob.save_figure(fig, "task1_nodes_vs_depth.png")

    # 2) weight tuning (separate scenario seed from evaluation)
    tune_sc = make_scenarios(br, n_tune, seed=21)
    df_tune, best_w = exp_tune_weights(tune_sc, rival_depth, slip_p)
    ob.save_table(df_tune, "task1_weight_tuning", "Task 1: evaluation-weight tuning (candidate 0 = hand-set default)")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(df_tune.candidate, df_tune.score, color=["#c44" if c == 0 else "#48a" for c in df_tune.candidate])
    ax.set_xlabel("weight candidate (red = default)"); ax.set_ylabel("score = wins - 2*losses")
    ax.set_title(f"Weight tuning on {n_tune} games"); ax.grid(alpha=.3, axis="y")
    ob.save_figure(fig, "task1_weight_tuning.png")
    ob.save_json({"best_weights": dict(zip(FEATURES, map(float, best_w)))}, "task1_best_weights")

    # 3) evaluation games (fresh scenarios, shared slip seeds)
    sc = make_scenarios(br, n_games, seed=33)
    agents = [VehicleAgent("greedy", 0, name="Greedy route-follower (no lookahead)"),
              VehicleAgent("minimax", 3, DEFAULT_WEIGHTS, "Minimax d=3 (default w)"),
              VehicleAgent("alphabeta", 3, DEFAULT_WEIGHTS, "Alpha-Beta d=3 (default w)"),
              VehicleAgent("alphabeta", 3, best_w, "Alpha-Beta d=3 (tuned w)")]
    rows, results = [], {}
    for ag in agents:
        res = run_batch(sc, ag, rival_depth, slip_p, seed=555)
        results[ag.name] = res
        rows.append(summarize(ag.name, res))
    df_games = pd.DataFrame(rows)
    ob.save_table(df_games, "task1_game_results", f"Task 1: {n_games} games per agent, W/D/L with 95% Wilson CI + replanning")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(df_games)); wd = 0.26
    for j, (k, col) in enumerate((("win", "#3a8"), ("draw", "#999"), ("loss", "#c44"))):
        y = df_games[f"{k}_rate"].values
        err = np.vstack([y - df_games[f"{k}_ci95_lo"].values, df_games[f"{k}_ci95_hi"].values - y])
        ax.bar(x + (j - 1) * wd, y, wd, yerr=err, capsize=3, label=k, color=col)
    ax.set_xticks(x); ax.set_xticklabels([a.replace(" (", "\n(") for a in df_games.agent], fontsize=6.5)
    ax.set_ylabel("rate (95% Wilson CI)"); ax.set_title(f"Task 1 results, {n_games} games, slip={slip_p}")
    ax.legend(); ax.grid(alpha=.3, axis="y")
    ob.save_figure(fig, "task1_game_results.png")
    return {"best_weights": best_w, "games": df_games, "nodes": df_nodes}


if __name__ == "__main__":
    import sys
    quick = "--quick" in sys.argv
    main(*(((20, 15, 20)) if quick else ()))
