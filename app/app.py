"""Batch Risk Monitor: the manufacturing engineers' view of live batch risk.

Reads what the daily Jobs write to the Live_Batch_Viability NetApp Volume:
    risk_scores.csv     one row per batch per run day (from src/score_batches.py)
    batch_records.csv   which batches are running (from the simulator)
    batch_outcomes.csv  QC results of finished batches (from the simulator)

Run locally:   streamlit run app/app.py
In Domino:     published as an App via app.sh, with Live_Batch_Viability attached.

Optional "Re-score now": set ENDPOINT_URL and ENDPOINT_TOKEN on the App to call
the model endpoint for a fresh score of the selected batch.
"""

import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

VOLUME, SUBFOLDER = "Live_Batch_Viability", "Antibody_B"
MOUNT_ROOTS = ["/mnt/netapp-volumes", "/domino/netapp-volumes", "/mnt/data", "/domino/datasets", "/mnt"]


def find_live_dir() -> Path:
    """Where the live volume is mounted. Domino mounts NetApp Volumes at /mnt/netapp-volumes in
    Git-based projects and /domino/netapp-volumes in DFS projects; BATCH_LIVE_DIR overrides."""
    if os.environ.get("BATCH_LIVE_DIR"):
        return Path(os.environ["BATCH_LIVE_DIR"])
    for root in MOUNT_ROOTS:
        for candidate in (Path(root) / VOLUME / SUBFOLDER, Path(root) / VOLUME):
            if (candidate / "batch_records.csv").exists():
                return candidate
    return Path(MOUNT_ROOTS[0]) / VOLUME / SUBFOLDER


def mounted_folders() -> list:
    """What this App can see, to help diagnose a missing volume."""
    seen = []
    for root in MOUNT_ROOTS[:-1]:
        p = Path(root)
        if p.is_dir():
            seen += [str(c) for c in sorted(p.iterdir())[:20]]
    return seen


sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from features import GOLDEN_TITER, GOLDEN_VCD, LOW_DO_THRESHOLD  # noqa: E402

LIVE_DIR = find_live_dir()
SAMPLE_HOUR = 8  # daily lab sample time

# Process plots: column, title, kind, typical healthy range (band) or golden curve
PROCESS_PLOTS = [
    ("temperature_c", "Temperature (°C)", "sensor", (36.7, 37.1)),
    ("ph", "pH", "sensor", (6.95, 7.05)),
    ("dissolved_oxygen_pct", "Dissolved oxygen (% air sat.)", "sensor", (36.0, 44.0)),
    ("viable_cell_density_e6_ml", "Viable cell density (10⁶ cells/mL)", "lab", GOLDEN_VCD),
    ("viability_pct", "Viability (%)", "lab", None),
    ("titer_g_l", "Titer (g/L)", "lab", GOLDEN_TITER),
    ("glucose_g_l", "Glucose (g/L)", "lab", None),
    ("lactate_g_l", "Lactate (g/L)", "lab", None),
    ("agitation_rpm", "Agitation (rpm)", "sensor", None),
]
PURPLE, REF = "#5B32D6", "#8E8AA8"
ENDPOINT_URL = os.environ.get("ENDPOINT_URL")
ENDPOINT_TOKEN = os.environ.get("ENDPOINT_TOKEN")
HIGH_RISK, WATCH = 0.60, 0.30
STATUS_ORDER = {"High risk": 0, "Watch": 1, "On track": 2}
STATUS_ICON = {"High risk": "🔴 High risk", "Watch": "🟠 Watch", "On track": "🟢 On track"}

st.set_page_config(page_title="Batch Risk Monitor", page_icon="🧪", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 1400px;}
  div[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #E6E3EF; border-radius: 12px; padding: 14px 18px;}
  .muted {color: #5C5F7A; font-size: 0.9rem;}
  .driver {background:#F1ECFF; border-radius:8px; padding:8px 12px; margin-bottom:6px;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@st.cache_data(ttl=60)
def load(live_dir: str):
    d = Path(live_dir)
    scores = pd.read_csv(d / "risk_scores.csv", dtype={"model_version": str}) if (d / "risk_scores.csv").exists() else None
    records = pd.read_csv(d / "batch_records.csv") if (d / "batch_records.csv").exists() else None
    outcomes = pd.read_csv(d / "batch_outcomes.csv") if (d / "batch_outcomes.csv").exists() else pd.DataFrame()
    return scores, records, outcomes


@st.cache_data(ttl=60)
def load_readings(live_dir: str, batch_id: str) -> pd.DataFrame:
    files = sorted((Path(live_dir) / batch_id).glob(f"{batch_id}_day*.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df["elapsed_days"] = (df["run_day"] - 1) + df["hour"] / 24  # 0 = start of day 1
    return df


def process_chart(readings: pd.DataFrame, col: str, title: str, kind: str, ref, max_day: int):
    """One process variable over the run, against its typical range or the golden batch."""
    x = alt.X("elapsed_days:Q", title="Run day", scale=alt.Scale(domain=[0, 14]),
              axis=alt.Axis(values=list(range(0, 14, 2)), labelExpr="datum.value + 1"))
    data = readings[["elapsed_days", "run_day", "hour", col]].dropna()
    layers = []
    if isinstance(ref, tuple):
        layers.append(alt.Chart(pd.DataFrame({"lo": [ref[0]], "hi": [ref[1]]})).mark_rect(
            color=REF, opacity=0.15).encode(y="lo:Q", y2="hi:Q"))
    elif isinstance(ref, dict):
        gold = pd.DataFrame({"elapsed_days": [d - 1 + SAMPLE_HOUR / 24 for d in ref], "golden": list(ref.values())})
        layers.append(alt.Chart(gold).mark_line(color=REF, strokeDash=[4, 4]).encode(x=x, y="golden:Q"))
    if col == "dissolved_oxygen_pct":
        layers.append(alt.Chart(pd.DataFrame({"y": [LOW_DO_THRESHOLD]})).mark_rule(
            color="#B23A0B", strokeDash=[5, 5]).encode(y="y:Q"))
    mark = alt.Chart(data).mark_line(color=PURPLE, strokeWidth=1.2, point=kind == "lab")
    y_zero = col in ("viable_cell_density_e6_ml", "titer_g_l", "glucose_g_l", "lactate_g_l")
    layers.append(mark.encode(
        x=x, y=alt.Y(f"{col}:Q", title=None, scale=alt.Scale(zero=y_zero)),
        tooltip=[alt.Tooltip("run_day:Q", title="Run day"), alt.Tooltip("hour:Q", title="Hour"),
                 alt.Tooltip(f"{col}:Q", title=title)]))
    return alt.layer(*layers).properties(title=title, height=170)


def latest_per_batch(scores: pd.DataFrame) -> pd.DataFrame:
    s = scores.sort_values(["batch_id", "as_of_day", "scored_at"])
    return s.groupby("batch_id").tail(1)


def rescore(batch_id: str, lot: str) -> dict:
    files = sorted((LIVE_DIR / batch_id).glob(f"{batch_id}_day*.csv"))
    readings = pd.concat((pd.read_csv(f) for f in files), ignore_index=True).drop(columns=["timestamp", "batch_id"])
    payload = {"data": {"batch_id": batch_id, "raw_material_lot": lot,
                        "readings": readings.astype(object).where(readings.notna(), None).to_dict(orient="list")}}
    r = requests.post(ENDPOINT_URL, auth=(ENDPOINT_TOKEN, ENDPOINT_TOKEN), json=payload, timeout=30)
    r.raise_for_status()
    body = r.json()
    return body.get("result", body)


scores, records, outcomes = load(str(LIVE_DIR))

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("Batch Risk Monitor")
st.markdown(f'<span class="muted">mAb-01 · {LIVE_DIR.name} · Predicted chance each running batch '
            f'fails final QC, from live sensor and lab data. All data is synthetic.</span>',
            unsafe_allow_html=True)

if records is None:
    st.error(f"Can't find batch_records.csv for {VOLUME}/{SUBFOLDER}. Attach the {VOLUME} "
             "NetApp Volume to this App, or set BATCH_LIVE_DIR to the folder that holds it.")
    seen = mounted_folders()
    st.markdown("**Folders this App can see:**")
    st.code("\n".join(seen) if seen else "None of /mnt/netapp-volumes, /domino/netapp-volumes, /mnt/data, /domino/datasets exist.")
    st.stop()
if scores is None or scores.empty:
    st.info("No scores yet. They appear after the daily scoring Job (src/score_batches.py) has run.")
    st.stop()

running_ids = set(records.loc[records["status"] == "running", "batch_id"])
latest = latest_per_batch(scores)
live = latest[latest["batch_id"].isin(running_ids)].copy()
live["order"] = live["status"].map(STATUS_ORDER)
live = live.sort_values(["order", "risk_of_failure"], ascending=[True, False])

last_scored = scores["scored_at"].max()
versions = sorted(live["model_version"].unique())
info, refresh = st.columns([4, 1])
info.caption(f"Last scored {last_scored} PT · Model {live['model_name'].iloc[0] if len(live) else ''} "
             f"version {', '.join(versions)}")
if refresh.button("↻ Refresh data", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

# ---------------------------------------------------------------------------
# Summary tiles
# ---------------------------------------------------------------------------

c1, c2, c3, c4 = st.columns(4)
c1.metric("Batches running", len(running_ids))
c2.metric("High risk", int((live["status"] == "High risk").sum()))
c3.metric("Watch", int((live["status"] == "Watch").sum()))
not_scored = len(running_ids - set(live["batch_id"]))
c4.metric("Awaiting first score", not_scored, help="New batches are scored once their first run day completes.")

st.write("")

# ---------------------------------------------------------------------------
# Running batches + selected batch
# ---------------------------------------------------------------------------

table_col, detail_col = st.columns([3, 2], gap="large")

with table_col:
    st.subheader("Running batches")
    view = live.merge(records[["batch_id", "bioreactor_id"]], on="batch_id", how="left")
    view = pd.DataFrame({
        "Batch": view["batch_id"],
        "Run day": view["as_of_day"].map(lambda d: f"Day {d} of 14"),
        "Risk of failure": view["risk_of_failure"],
        "Status": view["status"].map(STATUS_ICON),
        "Top driver": view["top_drivers"].fillna("").map(lambda s: s.split("; ")[0] if s else "None flagged"),
        "Bioreactor": view["bioreactor_id"],
    })
    st.dataframe(
        view, hide_index=True, use_container_width=True,
        column_config={"Risk of failure": st.column_config.ProgressColumn(
            "Risk of failure", format="percent", min_value=0.0, max_value=1.0)},
    )

with detail_col:
    if live.empty:
        st.info("No running batch has been scored yet.")
    else:
        batch_id = st.selectbox("Selected batch", live["batch_id"].tolist(), index=0)
        row = live[live["batch_id"] == batch_id].iloc[0]
        rec = records[records["batch_id"] == batch_id].iloc[0]

        a, b = st.columns([2, 1])
        a.markdown(f"### {batch_id}")
        a.markdown(f'<span class="muted">Day {row["as_of_day"]} of 14 · {rec["site"]} · '
                   f'{rec["bioreactor_id"]} · Lot {rec["raw_material_lot"]}</span>', unsafe_allow_html=True)
        b.markdown(f'<div style="text-align:right"><span class="muted">Risk of failure</span><br>'
                   f'<span style="font-size:2.4rem;font-weight:700">{row["risk_of_failure"]:.0%}</span><br>'
                   f'{STATUS_ICON[row["status"]]}</div>', unsafe_allow_html=True)

        # Risk trend over run days
        hist = scores[scores["batch_id"] == batch_id].sort_values(["as_of_day", "scored_at"]).groupby("as_of_day").tail(1)
        line = alt.Chart(hist).mark_line(point=True, color="#5B32D6").encode(
            x=alt.X("as_of_day:Q", title="Run day", scale=alt.Scale(domain=[1, 14])),
            y=alt.Y("risk_of_failure:Q", title="Risk of failure", axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("as_of_day", title="Run day"),
                     alt.Tooltip("risk_of_failure", title="Risk", format=".0%"),
                     alt.Tooltip("model_version", title="Model version")])
        alert = alt.Chart(pd.DataFrame({"y": [HIGH_RISK]})).mark_rule(color="#B23A0B", strokeDash=[5, 5]).encode(y="y:Q")
        st.altair_chart((line + alert).properties(height=200), use_container_width=True)
        st.caption("Dashed line: 60% alert level (High risk).")

        st.markdown("**What's driving the score**")
        drivers = [d for d in str(row["top_drivers"]).split("; ") if d and d != "nan"]
        if drivers:
            for d in drivers:
                st.markdown(f'<div class="driver">{d}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="muted">Nothing flagged: the batch looks like a typical healthy run.</span>',
                        unsafe_allow_html=True)

        if ENDPOINT_URL and ENDPOINT_TOKEN:
            if st.button("Re-score now (calls the model endpoint)", use_container_width=True):
                try:
                    fresh = rescore(batch_id, rec["raw_material_lot"])
                    st.success(f"Endpoint: {fresh['risk_of_failure']:.0%} · {fresh['status']} "
                               f"(model version {fresh.get('model_version', '?')})")
                except Exception as e:  # show the problem, don't crash the page
                    st.error(f"Couldn't reach the endpoint: {e}")

        with st.expander("Behind this score"):
            st.markdown(
                f"- **Model:** {row['model_name']}, version {row['model_version']} (from the Model Registry)\n"
                f"- **Scored:** {row['scored_at']} PT by the daily scoring Job\n"
                f"- **Data:** hourly sensor readings and daily lab samples, run days 1–{row['as_of_day']}\n"
                f"- **Same code** as the model endpoint (`src/scoring.py`)")

# ---------------------------------------------------------------------------
# Process data for the selected batch
# ---------------------------------------------------------------------------

if not live.empty:
    readings = load_readings(str(LIVE_DIR), batch_id)
    if not readings.empty:
        st.write("")
        st.subheader(f"Process data · {batch_id}")
        st.caption("Hourly sensor readings and daily lab samples so far. Grey band: typical range for a "
                   "healthy run. Grey dashed line: golden batch. Red dashed line: low dissolved oxygen alarm.")
        max_day = int(readings["run_day"].max())
        cols = st.columns(3)
        for i, (col, title, kind, ref) in enumerate(PROCESS_PLOTS):
            if col in readings and readings[col].notna().any():
                cols[i % 3].altair_chart(process_chart(readings, col, title, kind, ref, max_day),
                                         use_container_width=True)

# ---------------------------------------------------------------------------
# Recently finished: what the model said vs. what happened
# ---------------------------------------------------------------------------

if not outcomes.empty:
    st.write("")
    st.subheader("Recently finished batches")
    st.caption("What the model predicted on day 5 (the last score before the day-6 decision point) "
               "against the actual QC result.")
    day5 = scores[scores["as_of_day"] == 5].sort_values("scored_at").groupby("batch_id").tail(1)
    done = outcomes.merge(day5[["batch_id", "risk_of_failure", "status"]], on="batch_id", how="left")
    done = done.merge(records[["batch_id", "start_date"]], on="batch_id", how="left").sort_values(
        "start_date", ascending=False).head(10)
    st.dataframe(pd.DataFrame({
        "Batch": done["batch_id"],
        "Day-5 risk": done["risk_of_failure"],
        "Day-5 status": done["status"].map(STATUS_ICON).fillna("Past day 5 when scoring began"),
        "QC result": done["failed_qc"].map({1: "❌ Failed", 0: "✅ Passed"}),
        "Reason": done["failure_reason"].fillna(""),
    }), hide_index=True, use_container_width=True,
        column_config={"Day-5 risk": st.column_config.ProgressColumn(
            "Day-5 risk", format="percent", min_value=0.0, max_value=1.0)})
