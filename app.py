"""Streamlit Smart City Delivery Control Tower dashboard (Person 2 UI + Person 1 live panels).

    streamlit run app.py
Shows: map (routes, risk shading, rival), fleet, CSP schedule, risk values, rival state, C0/C1/C2 results, dispatcher chat.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import integration as ig
import oel_bridge as ob
from config import CMS_IDS, get_stamp
from dispatcher import Dispatcher, openai_json_router
from scheduler import DEFAULT_PROJECT, FleetScheduler, _oel_cost_factory, build_official_context, make_parcels, make_vehicles

OUT = Path("outputs")
st.set_page_config(page_title="Smart City Delivery Control Tower", layout="wide")
st.title("Smart City Delivery Control Tower")
st.caption(get_stamp())


@st.cache_resource
def _boot():
    br = ob.get_bridge()
    ig.use_csp()
    if not (OUT / "risk_snapshot.json").exists():
        ig.write_snapshots(str(OUT))
    return br


br = _boot()
env, project = build_official_context()


def load(name):
    p = OUT / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


if "dispatcher" not in st.session_state:
    st.session_state.dispatcher = Dispatcher(tools=ig.live_tools(), llm_client=openai_json_router if os.getenv("OPENAI_API_KEY") else None)
if "chat" not in st.session_state:
    st.session_state.chat = []

with st.sidebar:
    st.header("Viva controls")
    n_parcels = st.slider("Parcels", 10, 127, 41)
    capacity = st.slider("Vehicle capacity", 1, 12, 7)
    horizon = st.slider("Time horizon", 4, 12, 12)
    show_risk = st.checkbox("Shade districts by P(delay)", True)
    show_routes = st.checkbox("Show planned routes", True)
    show_rival = st.checkbox("Show rival episode", True)
    if st.button("Refresh risk / route / rival snapshots"):
        ig.write_snapshots(str(OUT)); st.rerun()
    st.caption(f"Instance {env.instance_id} · {env.grid_size}×{env.grid_size} · rival: {br.env.adversary} (depth {br.env.adversary_search_depth}, slip {br.env.slip_probability})")
    st.caption("Slider changes apply to this dashboard session. Use run_all.py flags for the full experiments.")

risk, route, rival = load("risk_snapshot.json"), load("route_snapshot.json"), load("rival_state.json")
left, right = st.columns([1.25, 1])
with left:
    st.subheader("City map")
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.imshow(np.where(env.grid < 0, np.nan, env.grid), origin="upper", cmap="terrain", alpha=.8)
    if risk and show_risk:
        zs = 3; n = env.grid_size; zmap = (np.arange(n) * zs // n)[:, None] * zs + (np.arange(n) * zs // n)[None, :]
        pm = np.vectorize(lambda z: risk["P_delay_by_zone"][str(z)])(zmap)
        im = ax.imshow(pm, origin="upper", cmap="Reds", alpha=.35, vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, fraction=.035, label="P(delay)")
    if route and show_routes:
        for key, col, lab in (("plain", "#1f4fd8", "plain OEL tour"), ("risk_aware", "#e08000", "risk-aware tour")):
            cells = route[key]["cells"]; ax.plot([c[1] for c in cells], [c[0] for c in cells], color=col, lw=1.8, label=lab)
    if rival and show_rival:
        vp = rival["vehicle_path"]; ax.plot([c[1] for c in vp], [c[0] for c in vp], "m-", lw=3, label=f"vehicle vs rival ({rival['outcome']})")
        ax.scatter([rival["rival_start"][1]], [rival["rival_start"][0]], c="k", marker="X", s=90, label="rival start")
    ax.scatter([env.start[1]], [env.start[0]], marker="*", s=200, c="gold", edgecolors="k", label="Depot")
    for i, (r, c) in enumerate(env.delivery_stops):
        ax.scatter([c], [r], s=60, edgecolors="k"); ax.text(c + .4, r, str(i + 1), fontsize=9, weight="bold")
    ax.set_xlim(-.5, env.grid_size - .5); ax.set_ylim(env.grid_size - .5, -.5); ax.legend(loc="upper left", fontsize=7, ncol=2)
    st.pyplot(fig); plt.close(fig)
with right:
    st.subheader("Fleet & instance")
    a, b = st.columns(2)
    a.metric("Fleet size", len(project["vehicle_capabilities"])); b.metric("Daily parcels", n_parcels)
    a.metric("Charging bays", project["charging_bays"]); b.metric("Risk multiplier λ", project["risk_lambda"])
    for i, caps in enumerate(project["vehicle_capabilities"]):
        st.write(f"Vehicle {i + 1}: {', '.join(caps)}")
    st.write("**Disruptions:** " + "; ".join(f"slot {d['slot']} {d['type']}({d['target']})" for d in project["disruptions"]))
    if route:
        st.write(f"**Tour cost** plain: {route['plain']['cost']} · risk-aware (in plain units): {route['risk_aware']['cost_plain_units']} · route changed by risk: **{route['route_changed']}**")

st.divider(); st.subheader("Daily parcel schedule (CSP)")
if st.button("Generate schedule", type="primary"):
    p = dict(project); p["vehicle_capacity"] = capacity; p["horizon_slots"] = horizon
    vehicles = make_vehicles(p); parcels = make_parcels(n_parcels, env, p)
    solver = FleetScheduler(vehicles, horizon_slots=horizon, charging_bays=p["charging_bays"], cost_fn=_oel_cost_factory(env), teleport_pairs=env.teleport_pairs)
    result = solver.backtracking_mrv(parcels, timeout_s=15) if n_parcels <= 60 else solver.min_conflicts(parcels, max_steps=12000)
    st.session_state.schedule = result.serializable()
if "schedule" in st.session_state:
    s = st.session_state.schedule
    st.write(f"**{s['method']}** · success: {s['success']} · assignments tried: {s['assignments_tried']} · runtime: {s['runtime_s']:.3f}s")
    if s["assignments"]:
        st.dataframe([{"Parcel": k, "Vehicle": v[0] + 1, "Time slot": v[1]} for k, v in s["assignments"].items()], width="stretch")
    else:
        st.warning(s["message"])
else:
    st.info("Generate a schedule to populate the daily assignment table.")

c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("Risk values"); st.json(risk) if risk else st.info("Run run_all.py or refresh snapshots.")
with c2:
    st.subheader("Rival episode"); st.json(rival) if rival else st.info("Run run_all.py or refresh snapshots.")
with c3:
    st.subheader("Planned routes"); st.json({k: (v if k in ("depot", "stops", "route_changed") else {kk: vv for kk, vv in v.items() if kk != "cells"}) for k, v in route.items() if k != "stamp"}) if route else st.info("Run run_all.py or refresh snapshots.")

st.divider(); st.subheader("Experiment results (C0 / C1 / C2 and Tasks 1-3)")
P1 = OUT / "person1"
if (P1 / "task4_config_comparison.csv").exists():
    st.dataframe(pd.read_csv(P1 / "task4_config_comparison.csv", comment="#"), width="stretch")
    cols = st.columns(2)
    for col, f in zip(cols, ("task4_config_comparison.png", "task1_game_results.png")):
        if (P1 / f).exists(): col.image(str(P1 / f))
    with st.expander("More figures (risk network, exact vs sampling, route change, Minimax vs Alpha-Beta)"):
        for f in ("task3_bn_graph.png", "task3_exact_vs_sampling.png", "task3_route_change_example.png", "task1_nodes_vs_depth.png"):
            if (P1 / f).exists(): st.image(str(P1 / f))
else:
    st.info("Run `python run_all.py` to generate the experiment tables.")

st.divider(); st.subheader("Dispatcher")
for who, msg in st.session_state.chat:
    with st.chat_message(who): st.write(msg)
request = st.chat_input("Ask the control tower: e.g. deliver stop 3 first / is the east corridor risky now?")
if request:
    st.session_state.chat.append(("user", request))
    ans = st.session_state.dispatcher.dispatch(request)
    st.session_state.chat.append(("assistant", json.dumps(ans, indent=2, default=ob._json_default)))
    st.rerun()
st.caption(get_stamp())
