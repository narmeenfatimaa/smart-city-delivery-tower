"""One-command reproducibility for the WHOLE project (Person 1 + Person 2).

    python run_all.py                 # everything, ~1-2 minutes
    python run_all.py --quick         # smoke test, ~30 s
    python run_all.py --capacity 6 --parcels 45 --slip 0.2 --rival-depth 4 --stop-move 2 10 10 --terrain mud=8

All flags are viva overrides: the instructor may change one parameter of the instance and you rerun.
Every produced table, plot, JSON and console block carries the group stamp.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import oel_bridge as ob
from config import get_stamp


def main() -> None:
    ap = argparse.ArgumentParser(description="Smart City Delivery Control Tower: run every experiment")
    ap.add_argument("--quick", action="store_true", help="small sample sizes (smoke test)")
    ap.add_argument("--days", type=int, default=None, help="simulated days for C0/C1/C2 (default 12, min 10 required by brief)")
    ap.add_argument("--capacity", type=int, default=None, help="vehicle capacity override")
    ap.add_argument("--parcels", type=int, default=None, help="daily parcel count override")
    ap.add_argument("--slip", type=float, default=None, help="slip probability override")
    ap.add_argument("--rival-depth", type=int, default=None, help="rival search depth override")
    ap.add_argument("--lam", type=float, default=None, help="risk lambda override")
    ap.add_argument("--stop-move", type=int, nargs=3, metavar=("IDX", "ROW", "COL"), help="move delivery stop IDX to (ROW, COL)")
    ap.add_argument("--terrain", nargs="*", default=[], metavar="NAME=COST", help="terrain cost override, e.g. mud=8")
    ap.add_argument("--seed", type=int, default=370, help="seed of the scheduler benchmark parcels")
    ap.add_argument("--skip-dispatcher-tests", action="store_true")
    ap.add_argument("--output", default="outputs")
    a = ap.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)

    # ---- viva overrides are applied to the single shared bridge before anything runs
    kw = {}
    if a.stop_move:
        kw["stop_move"] = tuple(a.stop_move)
    if a.terrain:
        kw["terrain_override"] = {k: int(v) for k, v in (t.split("=") for t in a.terrain)}
    if kw:
        ob._BRIDGE = ob.OELBridge(**kw)
    br = ob.get_bridge()
    if a.capacity is not None: br.ext["vehicle_capacity"] = a.capacity
    if a.parcels is not None: br.ext["parcels_per_day"] = a.parcels
    if a.lam is not None: br.ext["risk_lambda"] = a.lam
    if a.slip is not None: br.env.slip_probability = a.slip
    if a.rival_depth is not None: br.env.adversary_search_depth = a.rival_depth

    import integration as ig
    import rival, risk, scheduler, simulator
    from dispatcher import Dispatcher, run_dispatcher_tests

    ob.banner(f"SMART CITY DELIVERY CONTROL TOWER | instance {br.env.instance_id} | {br.n}x{br.n} | capacity {br.ext['vehicle_capacity']} "
              f"| parcels {br.ext['parcels_per_day']} | slip {br.env.slip_probability} | rival depth {br.env.adversary_search_depth}")

    # Task 2 (Person 2): CSP benchmarks (backtracking+MRV+FC vs min-conflicts, daily and stress instance)
    scheduler.set_cost_function(br.cost)
    bench = scheduler.run_benchmarks(out / "benchmarks", seed=a.seed, daily_parcels=br.ext["parcels_per_day"], capacity=br.ext["vehicle_capacity"])

    # Task 1, 3, 4.1, 4.3 (Person 1) -- the daily loop now uses the real CSP
    ig.use_csp()
    rival.main(*((20, 15, 20) if a.quick else ()))
    risk.main(n_sim=2000 if a.quick else 10000, repeats=10 if a.quick else 30)
    days = max(10, a.days or (10 if a.quick else 12))
    sim_df = simulator.main(days=days)

    # Task 4.2 (Person 2): dispatcher with LIVE tools (real planner, CSP, simulator, BN)
    tests = None
    if not a.skip_dispatcher_tests:
        d = Dispatcher(tools=ig.live_tools(), log_path=str(out / "dispatcher_logs" / "failures.jsonl"))
        tests = run_dispatcher_tests(d, output_path=out / "dispatcher_logs" / "test_results.json")

    ig.write_snapshots(str(out))
    summary = {"stamp": get_stamp(), "instance_id": br.env.instance_id,
               "overrides": {k: v for k, v in vars(a).items() if v not in (None, [], False)},
               "csp_in_simulator": ig.STATS, "scheduler_benchmark": bench, "dispatcher_tests": tests,
               "config_comparison_file": str(Path(ob.RESULTS_DIR) / "task4_config_comparison.csv")}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=ob._json_default), encoding="utf-8")
    ob.banner(f"DONE. Everything is under {out.resolve()}  (CSP used in simulator: {ig.STATS})")


if __name__ == "__main__":
    main()
