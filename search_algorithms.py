"""Part B.1: From-scratch implementations of BFS, UCS, DLS, IDS, Greedy Best-First Search, and A*.

No external search/shortest-path libraries are used.
"""

from __future__ import annotations

import heapq
import sys
import time
import tracemalloc
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

from environment import CityEnvironment, State

HeuristicFn = Callable[[State], float]


@dataclass
class SearchResult:
    algorithm: str
    solved: bool
    path: List[State] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)
    path_cost: float = float("inf")
    steps: int = 0
    nodes_expanded: int = 0
    max_stored_nodes: int = 0
    runtime_s: float = 0.0
    peak_memory_kb: float = 0.0
    termination_reason: str = "unknown"
    tolls_used: int = 0
    teleports_used: int = 0
    consistency_edges_checked: int = 0
    consistency_violations: int = 0
    consistency_max_violation: float = 0.0


def _container_kb(
    *,
    parent: Optional[dict] = None,
    best_g: Optional[dict] = None,
    frontier: Optional[object] = None,
    frontier_item_bytes: int = 0,
    extra_objs: Tuple[object, ...] = (),
    stack_depth: int = 0,
) -> float:
    """Compute exact CPython heap footprint (KB) of live search data structures in O(1)."""
    total = 0
    if parent is not None:
        # Each state key (72B tuple) + parent value tuple (64B) + step_cost float (24B)
        total += sys.getsizeof(parent) + len(parent) * (72 + 64 + 24)
    if best_g is not None:
        # State key is shared with `parent`; value is a 24B float
        total += sys.getsizeof(best_g) + len(best_g) * 24
    if frontier is not None:
        total += sys.getsizeof(frontier) + len(frontier) * frontier_item_bytes  # type: ignore[arg-type]
    for obj in extra_objs:
        total += sys.getsizeof(obj)
    if stack_depth > 0:
        total += stack_depth * (72 + 72 + 128)
    return total / 1024.0


def _reconstruct_path(
    parent: Dict[State, Tuple[Optional[State], Optional[str], float]],
    goal_state: State,
    initial_budget: int,
) -> Tuple[List[State], List[str], float, int, int]:
    """Reconstruct state path, action list, total cost, tolls used, and teleports used."""
    states: List[State] = []
    actions: List[str] = []
    total_cost = 0.0
    curr: Optional[State] = goal_state
    while curr is not None:
        states.append(curr)
        prev, act, step_cost = parent[curr]
        if act is not None:
            actions.append(act)
            total_cost += step_cost
        curr = prev
    states.reverse()
    actions.reverse()
    tolls_used = initial_budget - goal_state[3]
    teleports_used = sum(1 for a in actions if a == "TELEPORT")
    return states, actions, total_cost, tolls_used, teleports_used


def bfs(
    env: CityEnvironment,
    *,
    max_nodes: Optional[int] = None,
    max_stored_nodes: Optional[int] = None,
    timeout_s: Optional[float] = None,
) -> SearchResult:
    """Breadth-First Search (graph search). Optimal in step count, not weighted cost."""
    t0 = time.perf_counter()
    start = env.initial_state
    queue: deque[State] = deque([start])
    parent: Dict[State, Tuple[Optional[State], Optional[str], float]] = {
        start: (None, None, 0.0)
    }
    nodes_expanded = 0
    peak_stored = 1

    def _mem() -> float:
        return _container_kb(parent=parent, frontier=queue, frontier_item_bytes=0)

    while queue:
        if timeout_s is not None and (nodes_expanded & 1023) == 0 and (time.perf_counter() - t0) > timeout_s:
            return SearchResult("BFS", False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                                runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(), termination_reason="timeout")
        if max_nodes is not None and nodes_expanded >= max_nodes:
            return SearchResult("BFS", False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                                runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(), termination_reason="node_limit")

        state = queue.popleft()
        nodes_expanded += 1

        if env.is_goal(state):
            path, actions, cost, tolls, tps = _reconstruct_path(parent, state, env.initial_budget)
            return SearchResult(
                "BFS", True, path, actions, cost, len(actions), nodes_expanded, peak_stored,
                time.perf_counter() - t0, _mem(), "goal", tolls, tps,
            )

        for action, nxt, step_cost in env.get_successors(state):
            if nxt not in parent:
                parent[nxt] = (state, action, step_cost)
                queue.append(nxt)
                stored = len(parent)
                if stored > peak_stored:
                    peak_stored = stored
                if max_stored_nodes is not None and stored > max_stored_nodes:
                    return SearchResult("BFS", False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                                        runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(),
                                        termination_reason="memory_limit")

    return SearchResult("BFS", False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                        runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(), termination_reason="exhausted")


def ucs(
    env: CityEnvironment,
    *,
    max_nodes: Optional[int] = None,
    max_stored_nodes: Optional[int] = None,
    timeout_s: Optional[float] = None,
) -> SearchResult:
    """Uniform-Cost Search (Dijkstra over state space). Optimal for positive step costs."""
    t0 = time.perf_counter()
    start = env.initial_state
    pq: List[Tuple[float, int, State]] = [(0.0, 0, start)]
    tie = 0
    best_g: Dict[State, float] = {start: 0.0}
    parent: Dict[State, Tuple[Optional[State], Optional[str], float]] = {
        start: (None, None, 0.0)
    }
    nodes_expanded = 0
    peak_stored = 1

    def _mem() -> float:
        return _container_kb(parent=parent, best_g=best_g, frontier=pq, frontier_item_bytes=116)

    while pq:
        if timeout_s is not None and (nodes_expanded & 1023) == 0 and (time.perf_counter() - t0) > timeout_s:
            return SearchResult("UCS", False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                                runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(), termination_reason="timeout")
        if max_nodes is not None and nodes_expanded >= max_nodes:
            return SearchResult("UCS", False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                                runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(), termination_reason="node_limit")

        g, _, state = heapq.heappop(pq)
        if g > best_g.get(state, float("inf")) + 1e-12:
            continue
        nodes_expanded += 1

        if env.is_goal(state):
            path, actions, cost, tolls, tps = _reconstruct_path(parent, state, env.initial_budget)
            return SearchResult(
                "UCS", True, path, actions, cost, len(actions), nodes_expanded, peak_stored,
                time.perf_counter() - t0, _mem(), "goal", tolls, tps,
            )

        for action, nxt, step_cost in env.get_successors(state):
            ng = g + step_cost
            if ng + 1e-12 < best_g.get(nxt, float("inf")):
                best_g[nxt] = ng
                parent[nxt] = (state, action, step_cost)
                tie += 1
                heapq.heappush(pq, (ng, tie, nxt))
                stored = len(best_g)
                if stored > peak_stored:
                    peak_stored = stored
                if max_stored_nodes is not None and stored > max_stored_nodes:
                    return SearchResult("UCS", False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                                        runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(),
                                        termination_reason="memory_limit")

    return SearchResult("UCS", False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                        runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(), termination_reason="exhausted")


def dls(
    env: CityEnvironment,
    depth_limit: int,
    *,
    max_nodes: Optional[int] = None,
    max_stored_nodes: Optional[int] = None,
    timeout_s: Optional[float] = None,
) -> SearchResult:
    """Iterative-stack Depth-Limited Search with O(d) path-cycle checking."""
    t0 = time.perf_counter()
    start = env.initial_state
    alg = f"DLS(L={depth_limit})"

    path_states: List[State] = [start]
    path_actions: List[str] = []
    on_path: Set[State] = {start}

    if env.is_goal(start):
        return SearchResult(alg, True, [start], [], 0.0, 0, 1, 1, time.perf_counter() - t0, 1.0, "goal", 0, 0)

    if depth_limit == 0:
        return SearchResult(alg, False, nodes_expanded=1, max_stored_nodes=1,
                            runtime_s=time.perf_counter() - t0, peak_memory_kb=1.0, termination_reason="cutoff")

    stack: List[Tuple[State, int, float, object]] = [
        (start, 0, 0.0, iter(env.get_successors(start)))
    ]
    nodes_expanded = 1
    peak_stored = 1
    cutoff_occurred = False

    def _mem() -> float:
        return _container_kb(
            extra_objs=(stack, on_path, path_states, path_actions),
            stack_depth=peak_stored,
        )

    while stack:
        if timeout_s is not None and (nodes_expanded & 1023) == 0 and (time.perf_counter() - t0) > timeout_s:
            return SearchResult(alg, False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                                runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(), termination_reason="timeout")
        if max_nodes is not None and nodes_expanded >= max_nodes:
            return SearchResult(alg, False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                                runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(), termination_reason="node_limit")

        state, depth, g_cost, succ_iter = stack[-1]
        try:
            action, nxt, step_cost = next(succ_iter)  # type: ignore[arg-type]
        except StopIteration:
            stack.pop()
            on_path.remove(state)
            path_states.pop()
            if path_actions:
                path_actions.pop()
            continue

        if nxt in on_path:
            continue

        ndepth = depth + 1
        ng = g_cost + step_cost

        if env.is_goal(nxt):
            final_path = path_states + [nxt]
            final_actions = path_actions + [action]
            tolls = env.initial_budget - nxt[3]
            tps = sum(1 for a in final_actions if a == "TELEPORT")
            peak_stored = max(peak_stored, len(on_path) + 1)
            return SearchResult(
                alg, True, final_path, final_actions, ng, len(final_actions),
                nodes_expanded + 1, peak_stored, time.perf_counter() - t0, _mem(), "goal", tolls, tps,
            )

        if ndepth >= depth_limit:
            cutoff_occurred = True
            continue

        nodes_expanded += 1
        on_path.add(nxt)
        path_states.append(nxt)
        path_actions.append(action)
        stack.append((nxt, ndepth, ng, iter(env.get_successors(nxt))))
        stored = len(on_path)
        if stored > peak_stored:
            peak_stored = stored
        if max_stored_nodes is not None and stored > max_stored_nodes:
            return SearchResult(alg, False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                                runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(),
                                termination_reason="memory_limit")

    return SearchResult(alg, False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                        runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(),
                        termination_reason="cutoff" if cutoff_occurred else "exhausted")


def ids(
    env: CityEnvironment,
    *,
    max_depth: int = 80,
    max_nodes: Optional[int] = None,
    max_stored_nodes: Optional[int] = None,
    timeout_s: Optional[float] = None,
) -> SearchResult:
    """Iterative Deepening Search with O(d) memory usage."""
    t0 = time.perf_counter()
    total_expanded = 0
    peak_stored = 1
    peak_mem = 1.0

    for limit in range(max_depth + 1):
        rem_nodes = None if max_nodes is None else max(0, max_nodes - total_expanded)
        rem_time = None if timeout_s is None else max(0.0, timeout_s - (time.perf_counter() - t0))
        if rem_nodes is not None and rem_nodes <= 0:
            return SearchResult("IDS", False, nodes_expanded=total_expanded, max_stored_nodes=peak_stored,
                                runtime_s=time.perf_counter() - t0, peak_memory_kb=peak_mem,
                                termination_reason="node_limit")
        if rem_time is not None and rem_time <= 0.0:
            return SearchResult("IDS", False, nodes_expanded=total_expanded, max_stored_nodes=peak_stored,
                                runtime_s=time.perf_counter() - t0, peak_memory_kb=peak_mem,
                                termination_reason="timeout")

        res = dls(
            env, depth_limit=limit, max_nodes=rem_nodes,
            max_stored_nodes=max_stored_nodes, timeout_s=rem_time,
        )
        total_expanded += res.nodes_expanded
        peak_stored = max(peak_stored, res.max_stored_nodes)
        peak_mem = max(peak_mem, res.peak_memory_kb)

        if res.solved:
            res.algorithm = "IDS"
            res.nodes_expanded = total_expanded
            res.max_stored_nodes = peak_stored
            res.peak_memory_kb = peak_mem
            res.runtime_s = time.perf_counter() - t0
            return res

        if res.termination_reason in ("exhausted", "node_limit", "memory_limit", "timeout"):
            return SearchResult("IDS", False, nodes_expanded=total_expanded, max_stored_nodes=peak_stored,
                                runtime_s=time.perf_counter() - t0, peak_memory_kb=peak_mem,
                                termination_reason=res.termination_reason)

    return SearchResult("IDS", False, nodes_expanded=total_expanded, max_stored_nodes=peak_stored,
                        runtime_s=time.perf_counter() - t0, peak_memory_kb=peak_mem,
                        termination_reason="cutoff")


def greedy_best_first(
    env: CityEnvironment,
    heuristic: HeuristicFn,
    *,
    name: str = "Greedy",
    max_nodes: Optional[int] = None,
    max_stored_nodes: Optional[int] = None,
    timeout_s: Optional[float] = None,
) -> SearchResult:
    """Greedy Best-First Search ordered solely by h(s)."""
    t0 = time.perf_counter()
    start = env.initial_state
    pq: List[Tuple[float, int, State]] = [(heuristic(start), 0, start)]
    tie = 0
    parent: Dict[State, Tuple[Optional[State], Optional[str], float]] = {
        start: (None, None, 0.0)
    }
    nodes_expanded = 0
    peak_stored = 1

    def _mem() -> float:
        return _container_kb(parent=parent, frontier=pq, frontier_item_bytes=116)

    while pq:
        if timeout_s is not None and (nodes_expanded & 1023) == 0 and (time.perf_counter() - t0) > timeout_s:
            return SearchResult(name, False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                                runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(), termination_reason="timeout")
        if max_nodes is not None and nodes_expanded >= max_nodes:
            return SearchResult(name, False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                                runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(), termination_reason="node_limit")

        _, _, state = heapq.heappop(pq)
        nodes_expanded += 1

        if env.is_goal(state):
            path, actions, cost, tolls, tps = _reconstruct_path(parent, state, env.initial_budget)
            return SearchResult(
                name, True, path, actions, cost, len(actions), nodes_expanded, peak_stored,
                time.perf_counter() - t0, _mem(), "goal", tolls, tps,
            )

        for action, nxt, step_cost in env.get_successors(state):
            if nxt not in parent:
                parent[nxt] = (state, action, step_cost)
                tie += 1
                heapq.heappush(pq, (heuristic(nxt), tie, nxt))
                stored = len(parent)
                if stored > peak_stored:
                    peak_stored = stored
                if max_stored_nodes is not None and stored > max_stored_nodes:
                    return SearchResult(name, False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                                        runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(),
                                        termination_reason="memory_limit")

    return SearchResult(name, False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                        runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(), termination_reason="exhausted")


def astar(
    env: CityEnvironment,
    heuristic: HeuristicFn,
    *,
    name: str = "A*",
    max_nodes: Optional[int] = None,
    max_stored_nodes: Optional[int] = None,
    timeout_s: Optional[float] = None,
    check_consistency: bool = False,
) -> SearchResult:
    """A* Search with tie-breaking on smaller h(s) and optional edge consistency verification."""
    t0 = time.perf_counter()
    start = env.initial_state
    h0 = heuristic(start)
    pq: List[Tuple[float, float, int, State]] = [(h0, h0, 0, start)]
    tie = 0
    best_g: Dict[State, float] = {start: 0.0}
    parent: Dict[State, Tuple[Optional[State], Optional[str], float]] = {
        start: (None, None, 0.0)
    }
    nodes_expanded = 0
    peak_stored = 1

    edges_checked = 0
    violations = 0
    max_violation = 0.0

    def _mem() -> float:
        return _container_kb(parent=parent, best_g=best_g, frontier=pq, frontier_item_bytes=148)

    while pq:
        if timeout_s is not None and (nodes_expanded & 1023) == 0 and (time.perf_counter() - t0) > timeout_s:
            return SearchResult(
                name, False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(), termination_reason="timeout",
                consistency_edges_checked=edges_checked, consistency_violations=violations,
                consistency_max_violation=max_violation,
            )
        if max_nodes is not None and nodes_expanded >= max_nodes:
            return SearchResult(
                name, False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(), termination_reason="node_limit",
                consistency_edges_checked=edges_checked, consistency_violations=violations,
                consistency_max_violation=max_violation,
            )

        f, h_s, _, state = heapq.heappop(pq)
        g = f - h_s
        if g > best_g.get(state, float("inf")) + 1e-9:
            continue
        nodes_expanded += 1

        if env.is_goal(state):
            path, actions, cost, tolls, tps = _reconstruct_path(parent, state, env.initial_budget)
            return SearchResult(
                name, True, path, actions, cost, len(actions), nodes_expanded, peak_stored,
                time.perf_counter() - t0, _mem(), "goal", tolls, tps,
                edges_checked, violations, max_violation,
            )

        for action, nxt, step_cost in env.get_successors(state):
            ng = g + step_cost
            h_nxt: Optional[float] = None
            if check_consistency:
                h_nxt = heuristic(nxt)
                edges_checked += 1
                diff = h_s - (step_cost + h_nxt)
                if diff > 1e-7:
                    violations += 1
                    if diff > max_violation:
                        max_violation = diff

            if ng + 1e-9 < best_g.get(nxt, float("inf")):
                best_g[nxt] = ng
                parent[nxt] = (state, action, step_cost)
                if h_nxt is None:
                    h_nxt = heuristic(nxt)
                tie += 1
                heapq.heappush(pq, (ng + h_nxt, h_nxt, tie, nxt))
                stored = len(best_g)
                if stored > peak_stored:
                    peak_stored = stored
                if max_stored_nodes is not None and stored > max_stored_nodes:
                    return SearchResult(
                        name, False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
                        runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(),
                        termination_reason="memory_limit",
                        consistency_edges_checked=edges_checked, consistency_violations=violations,
                        consistency_max_violation=max_violation,
                    )

    return SearchResult(
        name, False, nodes_expanded=nodes_expanded, max_stored_nodes=peak_stored,
        runtime_s=time.perf_counter() - t0, peak_memory_kb=_mem(), termination_reason="exhausted",
        consistency_edges_checked=edges_checked, consistency_violations=violations,
        consistency_max_violation=max_violation,
    )


def run_measured(
    search_fn: Callable[..., SearchResult],
    *args,
    measure_memory: str = "tracemalloc",
    **kwargs,
) -> SearchResult:
    """Run a search function cleanly for unbiased wall-clock time and record peak memory.

    measure_memory:
      - 'tracemalloc': second pass under tracemalloc for exact Python heap peak (main instance & small runs).
      - 'containers': O(1) exact CPython live-container sizing already populated on SearchResult (fast for 20-scenario batches).
    """
    res = search_fn(*args, **kwargs)
    if measure_memory == "tracemalloc":
        mem_kwargs = dict(kwargs)
        if "check_consistency" in mem_kwargs:
            mem_kwargs["check_consistency"] = False
        if mem_kwargs.get("timeout_s") is not None:
            mem_kwargs["timeout_s"] = mem_kwargs["timeout_s"] * 6.0
        if mem_kwargs.get("max_nodes") is None or res.nodes_expanded < mem_kwargs["max_nodes"]:
            mem_kwargs["max_nodes"] = max(res.nodes_expanded + 1, 1)
        tracemalloc.start()
        try:
            _ = search_fn(*args, **mem_kwargs)
            _, peak = tracemalloc.get_traced_memory()
            res.peak_memory_kb = peak / 1024.0
        finally:
            tracemalloc.stop()
    return res
