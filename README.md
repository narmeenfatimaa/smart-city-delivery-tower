# Smart City Delivery Control Tower (CS-370 AI Semester Project)

**Group:** Narmeen Fatima (504271) | Usaid Rauf (534737) | Faique Mustafa (534731)
**Instance:** `8d0f4635`, 33x33 grid, depot (32,19), 5 stops, twists *teleport tunnels* + *toll gates budget* (+ our proposed *cargo-weight energy drag*).
Rival: `chaser`, depth 3, slip 0.28. Fleet 3, capacity 7, 41 parcels/day, 12 slots, 2 charging bays, lambda 1.15,
extra BN causes `public_event`, `roadworks`, disruptions: slot 3 vehicle_breakdown(2), slot 4 depot_outage(2), slot 6 rival_swarm(3).

One system: the OEL planner is the core and every task calls it through `oel_bridge.py`.

```
 OEL core (A*, TTLW-MST heuristic)          Task 3 Bayesian network (CPTs by counting, pgmpy, rejection sampling)
        |  plan(start, goals, cost_override)         |  P(delay) per district  ->  c * (1 + lambda * P)
        v                                            v
   oel_bridge.py  <------------------------------ risk.py
        |  cost(a, b)                                |
        v                                            v
   scheduler.py (CSP: backtracking+MRV+FC, min-conflicts)      rival.py (7x7 game, Minimax, Alpha-Beta, slips)
        \_______________________  simulator.py  _______________________/   daily loop, 3 disruptions, C0/C1/C2
                                       |
                 dispatcher.py (4 tools, validated)  +  app.py (Streamlit dashboard)   glued by integration.py
```

## Files
| File | Content | Owner |
|---|---|---|
| `config.py` `environment.py` `heuristics.py` `search_algorithms.py` `oel_instance.py` | OEL code (unchanged) | all |
| `oel_bridge.py` | `plan(start, goals, cost_override=None)`, `cost(a, b)`, `stamp()`, stamped save helpers | P1 |
| `rival.py` | Task 1: Minimax + Alpha-Beta from scratch, 6-feature evaluation, weight tuning, 60 games, Wilson CIs, replanning | P1 |
| `risk.py` | Task 3: 6-node BN, CPTs by counting (10,000 runs), 7 exact pgmpy queries incl. explaining away, rejection sampling (1,000 / 100,000), risk-aware costs | P1 |
| `simulator.py` | Task 4.1 + 4.3: daily loop, disruptions, C0/C1/C2 with mean and 95% CI | P1 |
| `scheduler.py` | Task 2: CSP (backtracking + MRV + forward checking; min-conflicts), `generate_schedule(...)` | P2 |
| `dispatcher.py` | Task 4.2: 4-tool dispatcher, argument validation, 10 test prompts, failure log | P2 |
| `app.py` | Streamlit dashboard | P2 + P1 panels |
| `integration.py` | CSP adapter for the simulator, live dispatcher tools, dashboard snapshots | joint |
| `schedule_interface.py` | Scheduler plug-in contract + greedy fallback | P1 |
| `run_all.py` | one command that reproduces everything | joint |

## Setup
Python 3.10+ (tested 3.12).
```bash
python -m venv .venv
# Windows (CMD):      .venv\Scripts\activate
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python run_all.py            # everything (about 1-2 min). Results in ./outputs
python run_all.py --quick    # smoke test (about 30 s)
streamlit run app.py         # dashboard (run run_all.py once first for the experiment tables)
python dispatcher.py         # dispatcher tests alone (stub tools); run_all.py runs them with LIVE tools
```
Individual tasks: `python rival.py`, `python risk.py`, `python simulator.py` (the last uses the greedy fallback scheduler unless started through `run_all.py`/`integration.use_csp()`).

### Viva overrides (the instructor may change one parameter)
```bash
python run_all.py --capacity 6 --parcels 45          # fleet / load
python run_all.py --slip 0.2 --rival-depth 4         # rival
python run_all.py --lam 1.5                          # risk factor lambda
python run_all.py --stop-move 2 10 10                # move delivery stop 2 to (row 10, col 10)
python run_all.py --terrain mud=8                    # terrain cost
python run_all.py --days 20                          # more simulated days
```
Optional live LLM routing: `export OPENAI_API_KEY=...` (Windows CMD: `set OPENAI_API_KEY=...`) before `streamlit run app.py`; otherwise the deterministic offline router is used. Every LLM answer is validated before a tool runs and failures are logged to `outputs/dispatcher_logs/failures.jsonl`.

## Output map (`./outputs`, every file carries the stamp)
- `person1/task1_*` Minimax vs Alpha-Beta nodes per depth, weight tuning, 60-game W/D/L with 95% Wilson CIs, replanning rates
- `person1/task3_*` BN graph, learned CPTs, exact-vs-rejection table, explaining away, route-change example
- `person1/task4_*` per-day results, C0/C1/C2 mean +- 95% CI, paired differences
- `benchmarks/` CSP benchmark (assignments tried, runtime, both methods, both instances)
- `dispatcher_logs/` 10 test prompts and the failure log; `*_snapshot.json`, `rival_state.json` feed the dashboard

## Key results (default run)
- **Alpha-Beta == Minimax** (same move on every test position) with 30% fewer nodes at depth 3 and 71% fewer at depth 6.
- **Rival games (60 each):** greedy loses 58%, Alpha-Beta d=3 tuned loses 38% (wins 32%, draws 30%).
- **Explaining away:** P(rush | high congestion) = 0.593 falls to 0.514 once a public event is known.
- **C0 -> C1:** on-time rate +0.093 +- 0.072 (scheduler respects windows and capabilities, handles the disruptions).
  Route cost is about 1,600 per day *higher*: our CSP only finds a feasible schedule and does not minimise travel, so it uses more, smaller trips.
- **C1 -> C2:** no statistically visible gain (delay probability per trip -0.003 +- 0.004). Risk-aware costs change routes in specific contexts (see `task3_route_change_example.png`), but the effect averaged over days is small. Report this honestly.

## Modelling assumptions (state them in the report)
1. Local game goal = farthest route cell inside the 7x7 window; slips and the rival act only while the rival is inside that window; a rival lurks near ~30% of trips (`RIVAL_PRESENCE` in `simulator.py`).
2. Disruptions: a breakdown removes the vehicle for the rest of the day (matches `scheduler.py`); a depot outage blocks `target` slots; `rival_swarm` gives the rival `target` extra moves at first contact.
3. Rescheduling clamps windows to the current slot. If a disruption makes a hard window infeasible (e.g. hazmat parcel, only other capable vehicle broken) the CSP relaxes only those windows to "deliver late" and solves again (`integration.py`, counted in `run_summary.json`).
4. The risk model is spatial through 3x3 districts: weather and rush hour are city-wide, events and roadworks are per district.
5. Slot duration for the CSP travel rule is `cost_units_per_slot = 100` OEL cost units (see `scheduler.py`).

## Upload to GitHub
1. Create an **empty** repository on github.com (New repository, no README/.gitignore/license; set it Private if the course requires it).
2. In the project folder:
```bash
git init
git add .
git commit -m "CS-370 Smart City Delivery Control Tower: OEL core + rival, CSP, risk, simulator, dispatcher, dashboard"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```
3. If asked to log in, use your GitHub username and a **personal access token** (Settings > Developer settings > Tokens) as the password, or use GitHub Desktop / `gh auth login`.
4. Teammates: `git clone <url>`, then follow *Setup* and *Run*. Never commit your `OPENAI_API_KEY`.
5. Before the demo, `git pull` and run `python run_all.py --quick` once on the lab machine.
