"""Smart City Delivery Control Tower - redesigned Streamlit dashboard.

    streamlit run app.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

import integration as ig
import oel_bridge as ob
from config import get_stamp
from dispatcher import Dispatcher, openai_json_router
from scheduler import FleetScheduler, _oel_cost_factory, build_official_context, make_parcels, make_vehicles

OUT = Path("outputs")
st.set_page_config(page_title="Smart City Delivery Control Tower", page_icon="🛰️", layout="wide")

# ------------------------------------------------------------------ style
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #1b2250 0%, transparent 60%),
                     radial-gradient(900px 500px at 100% 0%, #2a1650 0%, transparent 55%), #0b1020; }
.block-container { padding-top: 1.4rem; padding-bottom: 6rem; max-width: 1400px; }
header[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"] { background: #0f1630; border-right: 1px solid #222c52; }
.hero { padding: 26px 30px; border-radius: 22px; margin-bottom: 18px;
        background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 45%, #db2777 100%);
        box-shadow: 0 18px 50px rgba(124,58,237,.35); }
.hero h1 { margin: 0; font-size: 2.1rem; font-weight: 800; color: #fff; letter-spacing: -.5px; }
.hero p { margin: 6px 0 0; color: #ffffffcc; font-size: .9rem; }
.kpi { background: linear-gradient(160deg,#161e3d,#111835); border: 1px solid #263059; border-radius: 18px;
       padding: 16px 18px; height: 100%; }
.kpi .l { font-size: .72rem; text-transform: uppercase; letter-spacing: .09em; color: #8d97c4; font-weight: 600; }
.kpi .v { font-size: 1.9rem; font-weight: 800; color: #fff; line-height: 1.2; }
.kpi .s { font-size: .75rem; color: #8d97c4; }
.card { background: #121a36; border: 1px solid #263059; border-radius: 18px; padding: 16px 18px; margin-bottom: 12px; }
.pill { display:inline-block; padding: 3px 11px; border-radius: 999px; font-size: .75rem; font-weight: 600; margin: 2px 4px 2px 0; }
.pill.ok { background:#12372c; color:#4ade80; } .pill.bad { background:#3d1a24; color:#fb7185; }
.pill.info { background:#1d2650; color:#a5b4fc; } .pill.warn { background:#40300f; color:#fbbf24; }
h2, h3 { color: #fff !important; letter-spacing: -.3px; }
button[data-baseweb="tab"] { font-weight: 600; }
div[data-testid="stChatInput"] { border-radius: 16px; }
.stButton > button { border-radius: 12px; font-weight: 600; border: 1px solid #3a4580; }
.stButton > button[kind="primary"] { background: linear-gradient(90deg,#7c3aed,#db2777); border: 0; }

:root { color-scheme: dark; }
/* text everywhere */
.stApp, [data-testid="stSidebar"] *, [data-testid="stWidgetLabel"] *, [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li, [data-testid="stRadio"] *, [data-testid="stCheckbox"] *,
[data-testid="stToggle"] *, [data-testid="stExpander"] summary *, label, .stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: #e8ecf8 !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: #8d97c4 !important; }
.card, .card b { color: #e8ecf8 !important; }
header[data-testid="stHeader"] *, [data-testid="stToolbar"] * { color: #cbd5ff !important; }
.stAppDeployButton { display: none !important; }
/* sliders */
[data-testid="stSliderThumbValue"], [data-testid="stTickBarMin"], [data-testid="stTickBarMax"] { color: #c4b5fd !important; }
/* inputs / selects */
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div, input, textarea
  { background: #1a2244 !important; color: #fff !important; border-color: #33407a !important; }
[data-baseweb="popover"] ul, [data-baseweb="menu"] { background: #1a2244 !important; }
[data-baseweb="popover"] li, [data-baseweb="popover"] li * { color: #e8ecf8 !important; }
/* tabs */
button[data-baseweb="tab"] { color: #aeb8e6 !important; }
button[data-baseweb="tab"][aria-selected="true"], button[data-baseweb="tab"][aria-selected="true"] * { color: #fff !important; }
/* chat */
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: transparent !important; }
[data-testid="stChatInput"], [data-testid="stChatInput"] > div { background: #1a2244 !important; border-color: #3a4580 !important; }
[data-testid="stChatInput"] textarea { color: #fff !important; }
[data-testid="stChatInput"] textarea::placeholder { color: #8d97c4 !important; }
[data-testid="stChatMessage"] { background: #121a36 !important; border: 1px solid #263059; border-radius: 16px; }
/* expander + alerts */
[data-testid="stExpander"] { background: #121a36; border: 1px solid #263059 !important; border-radius: 14px; }
[data-testid="stAlert"] { background: #172046 !important; border: 1px solid #2c3a74; border-radius: 14px; }
[data-testid="stAlert"] * { color: #dbe3ff !important; }
/* dark JSON / code panel */
pre.jbox { background: #0d1430; color: #d6defa; border: 1px solid #263059; border-radius: 14px; padding: 14px 16px;
           font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace; font-size: .8rem; line-height: 1.5;
           max-height: 420px; overflow: auto; white-space: pre-wrap; word-break: break-word; }
pre.jbox .k { color: #a78bfa; } pre.jbox .s { color: #fda4af; } pre.jbox .n { color: #7dd3fc; } pre.jbox .b { color: #fbbf24; }

/* code / json blocks */
[data-testid="stCode"], [data-testid="stCode"] pre, [data-testid="stCode"] code, [data-testid="stCode"] span
  { background: #0d1430 !important; color: #d6defa !important; }
[data-testid="stCode"] { border: 1px solid #263059; border-radius: 14px; }
[data-testid="stCode"] pre { white-space: pre-wrap !important; word-break: break-word !important; max-height: 420px; overflow: auto; }
[data-testid="stCode"] button { background: #1a2244 !important; color: #fff !important; }
/* number input +/- */
[data-testid="stNumberInputContainer"], [data-testid="stNumberInputContainer"] * { background-color: #1a2244 !important; color: #fff !important; }
[data-testid="stNumberInput"] [data-testid="stWidgetLabel"], [data-testid="stNumberInput"] [data-testid="stWidgetLabel"] * { background: transparent !important; }
[data-testid="stNumberInput"] button svg { fill: #fff !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: #aab4e0 !important; }
</style>
""", unsafe_allow_html=True)


import html as _html
import re as _re


def jsonbox(obj, collapse_lists: bool = True) -> None:
    """Dark, readable JSON panel (replaces the white st.json viewer)."""
    def short(o):
        if collapse_lists and isinstance(o, list) and len(o) > 6:
            return f"[{len(o)} items: " + ", ".join(json.dumps(x) for x in o[:3]) + ", …]"
        if isinstance(o, dict):
            return {k: short(v) for k, v in o.items()}
        return o
    txt = json.dumps(short(obj), indent=2, default=ob._json_default, ensure_ascii=False)
    try:
        st.code(txt, language="json", wrap_lines=True)
    except TypeError:                      # older Streamlit without wrap_lines
        st.code(txt, language="json")


def dark_bar(series: pd.Series, color: str = "#a78bfa", height: float = 2.6, ylabel: str = "") -> None:
    fig, ax = plt.subplots(figsize=(5, height), facecolor="none")
    ax.set_facecolor("none")
    ax.bar([str(i) for i in series.index], series.values, color=color, width=.65)
    ax.tick_params(colors="#aeb8e6", labelsize=8)
    ax.set_ylabel(ylabel, color="#aeb8e6", fontsize=8)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#33407a")
    ax.grid(axis="y", color="#263059", lw=.6); ax.set_axisbelow(True)
    fig.tight_layout()
    import io
    buf = io.BytesIO(); fig.savefig(buf, format="png", transparent=True, dpi=200, bbox_inches="tight")
    plt.close(fig); st.image(buf)


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>',
                 unsafe_allow_html=True)


def pill(text, kind="info"):
    return f'<span class="pill {kind}">{text}</span>'


# ------------------------------------------------------------------ boot
@st.cache_resource
def _boot():
    br = ob.get_bridge()
    ig.use_csp()
    if not (OUT / "risk_snapshot.json").exists():
        ig.write_snapshots(str(OUT))
    return br


@st.cache_resource
def _context():
    return build_official_context()  # was rebuilt on every rerun


br = _boot()
env, project = _context()

if "dispatcher" not in st.session_state:
    st.session_state.dispatcher = Dispatcher(
        tools=ig.live_tools(), llm_client=openai_json_router if os.getenv("OPENAI_API_KEY") else None)
st.session_state.setdefault("chat", [])

# ------------------------------------------------------------------ sidebar
import risk as rk

N_ZONES = ig.risk_model().zones ** 2


@st.cache_data(show_spinner=False)
def live_snaps(slot, weather, rush, events, works, depth, slip, seed, n_stops):
    """Risk / route / rival snapshots recomputed in memory for the chosen scenario (cached per parameter set)."""
    ctx = ig.make_context(slot, weather, rush, None if events is None else list(events),
                          None if works is None else list(works))
    return ig.build_snapshots(ctx, depth, slip, seed, n_stops)


with st.sidebar:
    st.markdown("### 🎛️ Scenario controls")
    st.caption("**Live** - these recompute the map, risk, routes and rival instantly.")
    horizon = st.slider("Time horizon (slots)", 4, 12, 12, help="Day length. Also the schedule horizon.")
    slot = st.slider("Current time slot", 0, horizon - 1, min(3, horizon - 1))
    manual = st.toggle("Override conditions", False, help="Off = use the simulated day's weather / events / roadworks.")
    base_ctx = ig.make_context(slot)
    weather = rush = events = works = None
    if manual:
        weather = st.radio("Weather", ["clear", "rain"], index=base_ctx.weather, horizontal=True)
        rush = st.radio("Traffic", ["off_peak", "rush"], index=base_ctx.rush, horizontal=True)
        events = tuple(st.multiselect("Event zones", range(N_ZONES), sorted(base_ctx.event_zones)))
        works = tuple(st.multiselect("Roadworks zones", range(N_ZONES), sorted(base_ctx.works_zones)))
    n_stops = st.slider("Delivery stops routed", 1, len(env.delivery_stops), len(env.delivery_stops))
    depth = st.slider("Rival search depth", 1, 5, int(br.env.adversary_search_depth))
    slip = st.slider("Rival slip probability", 0.0, 1.0, float(br.env.slip_probability), 0.01)
    seed = st.number_input("Rival scenario seed", 0, 9999, 5)

    st.markdown("### 📅 Schedule inputs")
    st.caption("Used by **Generate schedule** (CSP).")
    n_parcels = st.slider("Parcels", 10, 127, 41)
    capacity = st.slider("Vehicle capacity", 1, 12, 7)

    st.markdown("### 🗺️ Map layers")
    show_risk = st.toggle("Risk shading  P(delay)", True)
    show_routes = st.toggle("Planned routes", True)
    show_rival = st.toggle("Rival episode", True)
    st.divider()
    if st.button("🔄 Reset caches & rewrite snapshot files", width="stretch"):
        live_snaps.clear(); ig.write_snapshots(str(OUT)); st.rerun()
    st.caption(f"Instance `{env.instance_id}` · {env.grid_size}×{env.grid_size} grid · {int(N_ZONES ** .5)}×{int(N_ZONES ** .5)} zones")

snaps = live_snaps(slot, weather, rush, events, works, depth, float(slip), int(seed), n_stops)
risk, route, rival = snaps["risk"], snaps["route"], snaps["rival"]

# ------------------------------------------------------------------ hero + KPIs
st.markdown(f'<div class="hero"><h1>🛰️ Smart City Delivery Control Tower</h1><p>{get_stamp()}</p></div>',
            unsafe_allow_html=True)
k = st.columns(5)
kpi(k[0], "Fleet size", len(project["vehicle_capabilities"]), "vehicles")
kpi(k[1], "Charging bays", project["charging_bays"], "shared")
kpi(k[2], "Risk multiplier", project["risk_lambda"], "λ · cost scaling")
kpi(k[3], "Weather", (risk["context"]["weather"].title() if risk else "—"),
    (risk["context"]["rush_hour"].replace("_", " ") if risk else ""))
kpi(k[4], "Rival outcome", (rival["outcome"].upper() if rival else "—"),
    (f'{rival["slips"]} slips · {rival["replans"]} replans' if rival else ""))
st.write("")

tab_map, tab_data, tab_sched, tab_exp, tab_chat = st.tabs(
    ["🗺️ City map", "📊 Live panels", "📅 Schedule (CSP)", "🧪 Experiments", "💬 Dispatcher"])

# ------------------------------------------------------------------ map
with tab_map:
    left, right = st.columns([1.7, 1])
    with left:
        BG = "#0b1020"
        fig, ax = plt.subplots(figsize=(8, 7), facecolor=BG)
        ax.set_facecolor(BG)
        terrain = LinearSegmentedColormap.from_list("t", ["#1b2a4a", "#27407a", "#3b5fa8", "#5e86c9"])
        ax.imshow(np.where(env.grid < 0, np.nan, env.grid), origin="upper", cmap=terrain, alpha=.95)
        if risk and show_risk:
            n, k = env.grid_size, int(round(len(risk["P_delay_by_zone"]) ** .5))
            idx = np.arange(n) * k // n
            zmap = idx[:, None] * k + idx[None, :]          # same zone rule as RiskModel.zone_map, for any k x k
            pd_zone = risk["P_delay_by_zone"]
            pm = np.array([[pd_zone[str(z)] for z in row] for row in zmap])
            im = ax.imshow(pm, origin="upper", cmap="magma", alpha=.42, vmin=0, vmax=1)
            cb = fig.colorbar(im, ax=ax, fraction=.035, pad=.02)
            cb.set_label("P(delay)", color="#cbd5ff"); cb.ax.tick_params(colors="#cbd5ff")
            for z in range(k * k):
                rr, cc = np.where(zmap == z)
                ax.text(cc.mean(), rr.mean(), f"Z{z}\n{pd_zone[str(z)]:.2f}", color="#ffffffcc", fontsize=8,
                        ha="center", va="center", weight="bold", zorder=4)
        if route and show_routes:
            for key, col, lab in (("plain", "#38bdf8", "Plain tour"), ("risk_aware", "#fbbf24", "Risk-aware tour")):
                c = route[key]["cells"]
                ax.plot([p[1] for p in c], [p[0] for p in c], color=col, lw=2.4, label=lab,
                        ls="-" if key == "plain" else "--", alpha=.95)
        if rival and show_rival:
            vp = rival["vehicle_path"]
            ax.plot([p[1] for p in vp], [p[0] for p in vp], color="#f472b6", lw=3.2, label=f"Vehicle vs rival ({rival['outcome']})")
            ax.scatter(*rival["rival_start"][::-1], c="#ef4444", marker="X", s=130, edgecolors="w", zorder=5, label="Rival start")
        ax.scatter(*env.start[::-1], marker="*", s=380, c="#facc15", edgecolors="w", zorder=6, label="Depot")
        for i, (r, c) in enumerate(route["stops"]):
            ax.scatter([c], [r], s=170, c="#34d399", edgecolors="w", zorder=5)
            ax.text(c, r, str(i + 1), color="#04210f", fontsize=8, weight="bold", ha="center", va="center", zorder=6)
        ax.set_xlim(-.5, env.grid_size - .5); ax.set_ylim(env.grid_size - .5, -.5)
        ax.tick_params(colors="#7a86b8", labelsize=7)
        for s in ax.spines.values(): s.set_color("#263059")
        # legend below the map so it never hides the grid
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.05), ncol=3, fontsize=8, frameon=False, labelcolor="#cbd5ff")
        fig.tight_layout()
        st.pyplot(fig, width="stretch"); plt.close(fig)
    with right:
        st.markdown("#### Fleet")
        for i, caps in enumerate(project["vehicle_capabilities"]):
            st.markdown(f'<div class="card"><b>🚚 Vehicle {i + 1}</b><br>' + "".join(pill(c) for c in caps) + "</div>",
                        unsafe_allow_html=True)
        st.markdown("#### Disruptions")
        st.markdown('<div class="card">' + "".join(
            pill(f"slot {d['slot']} · {d['type']}({d['target']})", "warn") for d in project["disruptions"]) + "</div>",
            unsafe_allow_html=True)
        if route:
            st.markdown("#### Tour cost")
            a, b = st.columns(2)
            kpi(a, "Plain", route["plain"]["cost"])
            kpi(b, "Risk-aware", route["risk_aware"]["cost_plain_units"], "plain units")
            st.markdown(pill("Route changed by risk" if route["route_changed"] else "Route unchanged by risk",
                             "warn" if route["route_changed"] else "ok"), unsafe_allow_html=True)

# ------------------------------------------------------------------ live panels (no more raw JSON dumps)
with tab_data:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### Risk values")
        if risk:
            ctx = risk["context"]
            st.markdown("".join([pill(f"☔ {ctx['weather']}"), pill(f"🕒 {ctx['rush_hour'].replace('_', ' ')}"),
                                 pill(f"λ = {risk['lambda']}", "warn")]), unsafe_allow_html=True)
            st.markdown("**Roadworks zones:** " + (", ".join(map(str, ctx["roadworks_zones"])) or "none"))
            st.markdown("**Event zones:** " + (", ".join(map(str, ctx["event_zones"])) or "none"))
            df = pd.DataFrame({"zone": [f"Z{k}" for k in risk["P_delay_by_zone"]],
                               "P(delay)": list(risk["P_delay_by_zone"].values()),
                               "cost ×": list(risk["cost_multiplier_by_zone"].values())})
            dark_bar(df.set_index("zone")["P(delay)"], "#a78bfa", ylabel="P(delay)")
            st.dataframe(df, hide_index=True, width="stretch")
        else:
            st.info("Run run_all.py or refresh snapshots.")
    with c2:
        st.markdown("#### Rival episode")
        if rival:
            st.markdown("".join([pill(rival["rival_type"], "info"), pill(f"depth {rival['rival_search_depth']}"),
                                 pill(f"slip {rival['slip_probability']}", "warn"),
                                 pill(rival["outcome"], "ok" if rival["outcome"] == "win" else "bad")]),
                        unsafe_allow_html=True)
            a, b = st.columns(2)
            kpi(a, "Slips", rival["slips"]); kpi(b, "Replans", rival["replans"])
            st.write("")
            st.dataframe(pd.DataFrame({
                "Item": ["Window origin", "Window size", "Vehicle start", "Rival start", "Local goal", "Path length"],
                "Value": [str(rival["window_origin"]), str(rival["window_size"]), str(rival["vehicle_start"]),
                          str(rival["rival_start"]), str(rival["local_goal"]), str(len(rival["vehicle_path"]))]}),
                hide_index=True, width="stretch")
        else:
            st.info("Run run_all.py or refresh snapshots.")
    with c3:
        st.markdown("#### Planned routes")
        if route:
            st.markdown(f"**Depot:** `{tuple(route['depot'])}`")
            st.dataframe(pd.DataFrame([{"Stop": i + 1, "Row": s[0], "Col": s[1]} for i, s in enumerate(route["stops"])]),
                         hide_index=True, width="stretch")
            for key, lab in (("plain", "Plain"), ("risk_aware", "Risk-aware")):
                extra = {kk: vv for kk, vv in route[key].items() if kk != "cells"}
                st.markdown(f"**{lab}** · {len(route[key]['cells'])} cells")
                jsonbox(extra)
        else:
            st.info("Run run_all.py or refresh snapshots.")

# ------------------------------------------------------------------ schedule
with tab_sched:
    if st.button("⚡ Generate schedule", type="primary"):
        p = dict(project); p["vehicle_capacity"] = capacity; p["horizon_slots"] = horizon
        with st.spinner("Solving CSP…"):  # solver can take up to 15 s - previously froze with no feedback
            vehicles = make_vehicles(p); parcels = make_parcels(n_parcels, env, p)
            solver = FleetScheduler(vehicles, horizon_slots=horizon, charging_bays=p["charging_bays"],
                                    cost_fn=_oel_cost_factory(env), teleport_pairs=env.teleport_pairs)
            result = solver.backtracking_mrv(parcels, timeout_s=15) if n_parcels <= 60 else solver.min_conflicts(parcels, max_steps=12000)
            st.session_state.schedule = result.serializable()
    if "schedule" in st.session_state:
        s = st.session_state.schedule
        a, b, c, d = st.columns(4)
        kpi(a, "Method", f'<span style="font-size:1.15rem">{s["method"].replace("_", " ").replace("-", " ")}</span>')
        kpi(b, "Success", "✅ Yes" if s["success"] else "❌ No")
        kpi(c, "Assignments tried", f"{s['assignments_tried']:,}")
        kpi(d, "Runtime", f"{s['runtime_s']:.3f}s")
        st.write("")
        if s["assignments"]:
            df = pd.DataFrame([{"Parcel": k, "Vehicle": v[0] + 1, "Time slot": v[1]} for k, v in s["assignments"].items()])
            l, r = st.columns([1.4, 1])
            l.dataframe(df, hide_index=True, width="stretch", height=360)
            r.markdown("**Parcels per vehicle**")
            with r: dark_bar(df.groupby("Vehicle").size(), "#f472b6", 3.4, "parcels")
        else:
            st.warning(s["message"])
    else:
        st.info("Pick parcels / capacity / horizon in the sidebar, then generate a schedule.")

# ------------------------------------------------------------------ experiments
with tab_exp:
    P1 = OUT / "person1"
    if (P1 / "task4_config_comparison.csv").exists():
        st.dataframe(pd.read_csv(P1 / "task4_config_comparison.csv", comment="#"), hide_index=True, width="stretch")
        cols = st.columns(2)
        for col, f in zip(cols, ("task4_config_comparison.png", "task1_game_results.png")):
            if (P1 / f).exists(): col.image(str(P1 / f), width="stretch")
        with st.expander("More figures"):
            for f in ("task3_bn_graph.png", "task3_exact_vs_sampling.png", "task3_route_change_example.png", "task1_nodes_vs_depth.png"):
                if (P1 / f).exists(): st.image(str(P1 / f))
    else:
        st.info("Run `python run_all.py` to generate the experiment tables.")

# ------------------------------------------------------------------ dispatcher
with tab_chat:
    if not st.session_state.chat:
        st.info("Try: *deliver stop 3 first* · *is the east corridor risky now?*")
    for who, msg in st.session_state.chat:
        with st.chat_message(who):
            if who == "assistant":
                try: jsonbox(json.loads(msg))
                except Exception: st.write(msg)
            else:
                st.write(msg)

request = st.chat_input("Ask the control tower: e.g. deliver stop 3 first / is the east corridor risky now?")
if request:
    st.session_state.chat.append(("user", request))
    ans = st.session_state.dispatcher.dispatch(request)
    st.session_state.chat.append(("assistant", json.dumps(ans, indent=2, default=ob._json_default)))
    st.rerun()
