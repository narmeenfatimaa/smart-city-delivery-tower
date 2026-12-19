"""risk.py -- Task 3: Delivery Risk (Bayesian network).

Network (6 nodes, binary):  weather, rush_hour, public_event, roadworks  ->  congestion  ->  delay
                            weather and roadworks also -> delay directly.
  public_event and roadworks are the two extra causes of OUR instance (bn_extra_causes), lambda = risk_lambda.

Own modelling (justify in report):
  * congestion is driven by all four causes (additive log-odds: rain slows traffic, rush hour is the strongest
    cause, events and roadworks each remove capacity);
  * delay depends on congestion (strongest), plus rain (wet roads) and roadworks (detours) directly.
  The generating process below is the hidden 'real world' simulator.  The CPTs used by the system are NOT these
  numbers: they are re-estimated by COUNTING over >= 2,000 simulated worlds (Laplace pseudo-count 1 so that rare
  parent combinations never give a zero probability).
Inference: pgmpy VariableElimination (exact).  Rejection sampling: implemented here from scratch (numpy only).
Risk-aware planning: city split into 3x3 districts; each district has its own (event, roadworks) evidence, weather
and rush hour are city-wide; cost c -> c * (1 + lambda * P(delay | evidence)) through oel_bridge.plan(cost_override).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import oel_bridge as ob
from config import N_ZONES, ZONES_PER_SIDE

try:                                            # pgmpy >= 1.0 / older
    from pgmpy.models import DiscreteBayesianNetwork as _BN
except ImportError:                             # pragma: no cover
    from pgmpy.models import BayesianNetwork as _BN
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

ORDER = ["weather", "rush_hour", "public_event", "roadworks", "congestion", "delay"]
PARENTS: Dict[str, List[str]] = {
    "weather": [], "rush_hour": [], "public_event": [], "roadworks": [],
    "congestion": ["weather", "rush_hour", "public_event", "roadworks"],
    "delay": ["congestion", "weather", "roadworks"],
}
STATES = {"weather": ["clear", "rain"], "rush_hour": ["off_peak", "rush"], "public_event": ["none", "event"],
          "roadworks": ["none", "works"], "congestion": ["low", "high"], "delay": ["on_time", "delayed"]}
EDGES = [(p, c) for c, ps in PARENTS.items() for p in ps]


# ============================================================================ hidden real-world simulator
TRUE_PRIOR = {"weather": 0.30, "rush_hour": 0.35, "public_event": 0.15, "roadworks": 0.25}


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def true_p_congestion(w, r, e, rw):
    return _sig(-2.4 + 0.9 * w + 1.7 * r + 1.3 * e + 1.0 * rw)


def true_p_delay(c, w, rw):
    return _sig(-2.3 + 2.2 * c + 0.7 * w + 0.8 * rw)


def simulate_worlds(n: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    s = {k: (rng.random(n) < p).astype(np.int8) for k, p in TRUE_PRIOR.items()}
    s["congestion"] = (rng.random(n) < true_p_congestion(s["weather"], s["rush_hour"], s["public_event"], s["roadworks"])).astype(np.int8)
    s["delay"] = (rng.random(n) < true_p_delay(s["congestion"], s["weather"], s["roadworks"])).astype(np.int8)
    return s


# ============================================================================ CPTs by counting
def _col(sample: Dict[str, np.ndarray], parents: Sequence[str]) -> np.ndarray:
    """Column index into a CPT = parent states read as a binary number (first parent = most significant bit,
    the same convention as pgmpy's TabularCPD)."""
    idx = np.zeros(len(next(iter(sample.values()))), dtype=np.int64)
    for p in parents:
        idx = idx * 2 + sample[p]
    return idx


def learn_cpts(sample: Dict[str, np.ndarray], alpha: float = 1.0) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Return (cpts, counts). cpts[v] has shape (2, 2^k); counts[v] shape (2, 2^k) of raw co-occurrence counts."""
    cpts, counts = {}, {}
    for v in ORDER:
        k = len(PARENTS[v])
        col = _col(sample, PARENTS[v]) if k else np.zeros(len(sample[v]), dtype=np.int64)
        cnt = np.zeros((2, 2 ** k))
        np.add.at(cnt, (sample[v].astype(np.int64), col), 1)
        cpts[v] = (cnt + alpha) / (cnt.sum(axis=0, keepdims=True) + 2 * alpha)
        counts[v] = cnt
    return cpts, counts


def true_cpts() -> Dict[str, np.ndarray]:
    out = {}
    for v in ORDER:
        k = len(PARENTS[v])
        t = np.zeros((2, 2 ** k))
        for j in range(2 ** k):
            bits = [(j >> (k - 1 - i)) & 1 for i in range(k)]
            if v in TRUE_PRIOR:
                p1 = TRUE_PRIOR[v]
            elif v == "congestion":
                p1 = true_p_congestion(*bits)
            else:
                p1 = true_p_delay(*bits)
            t[:, j] = [1 - p1, p1]
        out[v] = t
    return out


def cpt_table_frame(cpts: Dict[str, np.ndarray], counts: Optional[Dict[str, np.ndarray]] = None,
                    truth: Optional[Dict[str, np.ndarray]] = None) -> pd.DataFrame:
    rows = []
    for v in ORDER:
        ps = PARENTS[v]
        for j in range(2 ** len(ps)):
            bits = [(j >> (len(ps) - 1 - i)) & 1 for i in range(len(ps))]
            row = {"node": v, "parents": ", ".join(f"{p}={STATES[p][b]}" for p, b in zip(ps, bits)) or "(none)",
                   "state_modelled": f"{v}={STATES[v][1]}", "P_learned": round(float(cpts[v][1, j]), 4)}
            if counts is not None:
                row["n_rows"] = int(counts[v][:, j].sum())
            if truth is not None:
                row["P_true_hidden"] = round(float(truth[v][1, j]), 4)
            rows.append(row)
    return pd.DataFrame(rows)


# ============================================================================ pgmpy exact inference
def build_pgmpy(cpts: Dict[str, np.ndarray]):
    model = _BN(EDGES)
    cpds = []
    for v in ORDER:
        ps = PARENTS[v]
        cpds.append(TabularCPD(v, 2, cpts[v], evidence=ps or None, evidence_card=[2] * len(ps) or None,
                               state_names={x: STATES[x] for x in [v] + ps}))
    model.add_cpds(*cpds)
    model.check_model()
    return model


class ExactEngine:
    def __init__(self, cpts):
        self.model = build_pgmpy(cpts)
        self.ve = VariableElimination(self.model)

    def query(self, var: str, state: str, evidence: Dict[str, str]) -> float:
        q = self.ve.query([var], evidence=evidence or None, show_progress=False)
        return float(q.values[q.state_names[var].index(state)])


# ============================================================================ rejection sampling (from scratch)
def forward_sample(cpts: Dict[str, np.ndarray], n: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """Ancestral sampling in topological order, vectorised."""
    s: Dict[str, np.ndarray] = {}
    for v in ORDER:
        p1 = cpts[v][1, _col(s, PARENTS[v])] if PARENTS[v] else np.full(n, cpts[v][1, 0])
        s[v] = (rng.random(n) < p1).astype(np.int8)
    return s


def rejection_sampling(cpts, var: str, state: str, evidence: Dict[str, str], n: int,
                       rng: np.random.Generator) -> Tuple[float, int]:
    """P(var=state | evidence) by drawing n joint samples and keeping only those consistent with the evidence."""
    s = forward_sample(cpts, n, rng)
    keep = np.ones(n, dtype=bool)
    for e, st in evidence.items():
        keep &= s[e] == STATES[e].index(st)
    acc = int(keep.sum())
    if acc == 0:
        return float("nan"), 0
    return float((s[var][keep] == STATES[var].index(state)).mean()), acc


QUERIES: List[Tuple[str, str, str, Dict[str, str]]] = [
    ("Q1", "delay", "delayed", {"weather": "rain", "rush_hour": "rush"}),
    ("Q2", "delay", "delayed", {"weather": "clear", "rush_hour": "off_peak"}),
    ("Q3a (explaining away, before)", "rush_hour", "rush", {"congestion": "high"}),
    ("Q3b (explaining away, + event known)", "rush_hour", "rush", {"congestion": "high", "public_event": "event"}),
    ("Q4", "delay", "delayed", {"roadworks": "works", "public_event": "event"}),
    ("Q5 (diagnostic)", "weather", "rain", {"delay": "delayed"}),
    ("Q6 (rare evidence)", "delay", "delayed", {"weather": "rain", "rush_hour": "rush", "public_event": "event", "roadworks": "works"}),
]


# ============================================================================ risk-aware cost maps
@dataclass(frozen=True)
class Context:
    weather: int                       # 0 clear / 1 rain (city-wide)
    rush: int                          # 0 / 1 (city-wide)
    event_zones: FrozenSet[int] = frozenset()
    works_zones: FrozenSet[int] = frozenset()


class RiskModel:
    def __init__(self, bridge: ob.OELBridge, cpts: Dict[str, np.ndarray], lam: Optional[float] = None, zones: int = ZONES_PER_SIDE):
        self.br = bridge
        self.lam = float(bridge.ext["risk_lambda"] if lam is None else lam)
        self.zones = zones
        n = bridge.n
        rr = (np.arange(n) * zones // n)[:, None]
        cc = (np.arange(n) * zones // n)[None, :]
        self.zone_map = (rr * zones + cc).astype(int)
        self.engine = ExactEngine(cpts)
        self.p_table: Dict[Tuple[int, int, int, int], float] = {}
        for w, r, e, rw in itertools.product((0, 1), repeat=4):       # all 16 evidence sets via exact inference
            self.p_table[(w, r, e, rw)] = self.engine.query(
                "delay", "delayed", {"weather": STATES["weather"][w], "rush_hour": STATES["rush_hour"][r],
                                     "public_event": STATES["public_event"][e], "roadworks": STATES["roadworks"][rw]})
        self._cache: Dict[Context, np.ndarray] = {}

    def zone_of(self, cell) -> int:
        return int(self.zone_map[cell])

    def p_zone(self, ctx: Context, z: int) -> float:
        return self.p_table[(ctx.weather, ctx.rush, int(z in ctx.event_zones), int(z in ctx.works_zones))]

    def multiplier_map(self, ctx: Context) -> np.ndarray:
        m = np.empty(self.zone_map.shape)
        for z in range(self.zones ** 2):
            m[self.zone_map == z] = 1.0 + self.lam * self.p_zone(ctx, z)
        return m

    def cost_override(self, ctx: Context) -> np.ndarray:
        """c * (1 + lambda * P(delay)) for every passable cell (np.inf stays blocked)."""
        if ctx not in self._cache:
            self._cache[ctx] = self.br.base_cost_map * self.multiplier_map(ctx)
        return self._cache[ctx]


# ============================================================================ route-change example
def find_route_change_example(br: ob.OELBridge, model: RiskModel) -> Optional[dict]:
    pairs = [(br.depot, [s]) for s in br.stops] + [(a, [b]) for a in br.stops for b in br.stops if a != b]
    best = None
    for start, goals in pairs:
        base = br.plan(start, goals)
        zc = np.bincount([model.zone_of(c) for c in base.cells], minlength=model.zones ** 2)
        for z in np.argsort(-zc):
            if zc[z] < 6 or model.zone_of(start) == z or model.zone_of(goals[0]) == z:
                continue
            ctx = Context(1, 1, frozenset({int(z)}), frozenset({int(z)}))
            ov = model.cost_override(ctx)
            risk = br.plan(start, goals, ov)
            if risk.cells != base.cells:
                price = lambda cells: br.evaluate_route(cells, goals, ov)
                cand = {"start": start, "goal": goals[0], "risky_zone": int(z), "context": "rain + rush hour + event + roadworks in zone %d" % z,
                        "base_route_cells": base.cells, "risk_route_cells": risk.cells,
                        "base_route_plain_cost": round(base.base_cost, 2), "risk_route_plain_cost": round(risk.base_cost, 2),
                        "base_route_risk_cost": round(price(base.cells), 2), "risk_route_risk_cost": round(price(risk.cells), 2),
                        "base_cells_in_risky_zone": int(zc[z]),
                        "risk_cells_in_risky_zone": int(sum(model.zone_of(c) == z for c in risk.cells)),
                        "P_delay_risky_zone": round(model.p_zone(ctx, int(z)), 3),
                        "P_delay_calm_zone": round(model.p_zone(ctx, (int(z) + 1) % model.zones ** 2 if (int(z) + 1) % model.zones ** 2 != z else 0), 3)}
                if best is None or cand["base_cells_in_risky_zone"] - cand["risk_cells_in_risky_zone"] > \
                        best["base_cells_in_risky_zone"] - best["risk_cells_in_risky_zone"]:
                    best = cand
    return best


# ============================================================================ plots
def draw_bn(path_name: str = "task3_bn_graph.png") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    pos = {"weather": (0.1, 0.85), "rush_hour": (0.37, 0.85), "public_event": (0.63, 0.85), "roadworks": (0.9, 0.85),
           "congestion": (0.5, 0.5), "delay": (0.5, 0.15)}
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(0, 1); ax.axis("off")
    for p, c in EDGES:
        rad = 0.0
        if c == "delay" and p in ("weather", "roadworks"):
            rad = 0.25 if p == "weather" else -0.25
        ax.annotate("", xy=pos[c], xytext=pos[p], arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#444",
                    shrinkA=24, shrinkB=24, connectionstyle=f"arc3,rad={rad}"))
    for v, (x, y) in pos.items():
        col = "#f4d58d" if v in ("public_event", "roadworks") else ("#9dc3e6" if v != "delay" else "#e89a9a")
        ax.add_patch(Ellipse((x, y), 0.22, 0.12, fc=col, ec="#333"))
        ax.text(x, y, v, ha="center", va="center", fontsize=10)
    ax.set_title("Delivery-risk Bayesian network (yellow = the two extra causes of our instance)")
    ob.save_figure(fig, path_name)


def draw_route_example(br: ob.OELBridge, model: RiskModel, ex: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 7))
    g = np.where(br.env.grid >= 0, br.env.grid, np.nan)
    ax.imshow(g, cmap="Greens_r", alpha=.45)
    z = ex["risky_zone"]
    rows, cols = np.where(model.zone_map == z)
    ax.add_patch(plt.Rectangle((cols.min() - .5, rows.min() - .5), np.ptp(cols) + 1, np.ptp(rows) + 1, fc="red", alpha=.18, ec="red"))
    for key, col, lab in (("base_route_cells", "#1f4fd8", "plain OEL route"), ("risk_route_cells", "#e08000", "risk-aware route")):
        cells = ex[key]
        ax.plot([c[1] for c in cells], [c[0] for c in cells], "-", color=col, lw=2.2, label=lab)
    ax.plot(*ex["start"][::-1], "ks", ms=9, label="start"); ax.plot(*ex["goal"][::-1], "k*", ms=13, label="stop")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"Route changes under risk (red zone {z}: rain+rush+event+roadworks)\nP(delay) there = {ex['P_delay_risky_zone']}")
    ob.save_figure(fig, "task3_route_change_example.png")


# ============================================================================ main
def main(n_sim: int = 10000, repeats: int = 30) -> Dict[str, object]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    br = ob.get_bridge()
    ob.banner(f"TASK 3 RISK: extra causes={br.ext['bn_extra_causes']} lambda={br.ext['risk_lambda']}")
    draw_bn()

    rng = np.random.default_rng(2024)
    sample = simulate_worlds(n_sim, rng)
    cpts, counts = learn_cpts(sample)
    truth = true_cpts()
    ob.save_table(cpt_table_frame(cpts, counts, truth), "task3_cpts_learned_by_counting",
                  f"Task 3: CPTs estimated by counting over {n_sim} simulated worlds (Laplace +1)")
    err_rows = []
    for n in (2000, 10000, 50000):
        c2, _ = learn_cpts(simulate_worlds(n, np.random.default_rng(n)))
        err_rows.append({"simulations": n, "max_abs_CPT_error_vs_true": round(max(float(np.abs(c2[v] - truth[v]).max()) for v in ORDER), 4),
                         "mean_abs_CPT_error_vs_true": round(float(np.mean(np.concatenate([np.abs(c2[v] - truth[v]).ravel() for v in ORDER]))), 4)})
    ob.save_table(pd.DataFrame(err_rows), "task3_cpt_error_vs_simulations", "Task 3: CPT estimation error vs number of simulated runs")

    eng = ExactEngine(cpts)
    exact = {q[0]: eng.query(q[1], q[2], q[3]) for q in QUERIES}
    ea_pre, ea_post = exact["Q3a (explaining away, before)"], exact["Q3b (explaining away, + event known)"]
    prior_ev = float(cpts["rush_hour"][1, 0])
    rows = []
    for name, var, st, ev in QUERIES:
        row = {"query": name, "P": f"P({var}={st} | {', '.join(f'{k}={v}' for k, v in ev.items())})", "exact_pgmpy": round(exact[name], 4)}
        for N in (1000, 100000):
            single, acc = rejection_sampling(cpts, var, st, ev, N, np.random.default_rng(N + 1))
            reps = [rejection_sampling(cpts, var, st, ev, N, np.random.default_rng([N, r]))[0] for r in range(repeats)]
            reps = np.array(reps, dtype=float)
            row[f"RS_{N}_single_run"] = round(single, 4) if not math.isnan(single) else "no accepted sample"
            row[f"RS_{N}_accepted"] = acc
            row[f"RS_{N}_mean_abs_err_{repeats}runs"] = round(float(np.nanmean(np.abs(reps - exact[name]))), 4)
            row[f"RS_{N}_runs_without_sample"] = int(np.isnan(reps).sum())
        rows.append(row)
    df_q = pd.DataFrame(rows)
    ob.save_table(df_q, "task3_inference_exact_vs_rejection", "Task 3: exact inference (pgmpy) vs rejection sampling")
    ob.save_json({"explaining_away": {"prior_P(rush)": prior_ev, "P(rush|congestion=high)": ea_pre,
                                      "P(rush|congestion=high, public_event=event)": ea_post,
                                      "explained_away": ea_post < ea_pre}}, "task3_explaining_away")
    print(f"Explaining away: P(rush)={prior_ev:.3f} -> P(rush|high congestion)={ea_pre:.3f} -> "
          f"P(rush|high congestion, event)={ea_post:.3f}  (drops because the event already explains the congestion)")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(df_q)); ax.bar(x - .27, df_q.exact_pgmpy, .27, label="exact (pgmpy)")
    for j, N in enumerate((1000, 100000)):
        ax.bar(x + j * .27, [float(v) if not isinstance(v, str) else 0 for v in df_q[f"RS_{N}_single_run"]], .27, label=f"rejection, N={N}")
    ax.set_xticks(x); ax.set_xticklabels([q.split(" ")[0] for q in df_q["query"]]); ax.set_ylabel("probability"); ax.legend(fontsize=8)
    ax.set_title("Exact inference vs rejection sampling")
    ob.save_figure(fig, "task3_exact_vs_sampling.png")

    # risk-aware planning
    model = RiskModel(br, cpts)
    ex = find_route_change_example(br, model)
    if ex:
        ob.save_json(ex, "task3_route_change_example")
        draw_route_example(br, model, ex)
        print(f"Route changed: {ex['start']} -> {ex['goal']}; cells in risky zone {ex['base_cells_in_risky_zone']} -> "
              f"{ex['risk_cells_in_risky_zone']}; plain cost {ex['base_route_plain_cost']} -> {ex['risk_route_plain_cost']}; "
              f"risk-priced cost of old route {ex['base_route_risk_cost']} vs new {ex['risk_route_risk_cost']}")
    ob.save_table(pd.DataFrame([{"weather": STATES["weather"][k[0]], "rush_hour": STATES["rush_hour"][k[1]],
                                 "event_in_zone": k[2], "roadworks_in_zone": k[3], "P(delay)": round(v, 4),
                                 "cost_multiplier": round(1 + model.lam * v, 3)} for k, v in model.p_table.items()]),
                  "task3_risk_multipliers", f"Task 3: P(delay) and cost multiplier 1+{model.lam}*P for all 16 evidence sets")
    return {"cpts": cpts, "model": model, "example": ex}


if __name__ == "__main__":
    main()
