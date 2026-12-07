"""Turbofan RUL Predictor - Streamlit GUI for the LSTM models trained in the notebook.

Run the notebook first (it writes outputs/models/), then:

    streamlit run gui/app.py

Tabs
  * Single engine : predicted RUL, health status, trajectory, error vs a true RUL, sensor explorer,
                    warning when the engine is shorter than the window (front-padded input)
  * Compare       : overlay the predicted RUL trajectories of several engines
  * Fleet         : every engine ranked by urgency, status counts, CSV download,
                    RMSE / MAE and predicted-vs-true scatter when an RUL file is given
  * Experiment    : the measured results and plots from the notebook run
Window 10 / 30 / 50 or an ensemble (average of the three). Status thresholds are display only.
"""
import io
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rul_core import (RUL_CAP, WINDOWS, load_artifacts, make_windows, padded_windows,  # noqa: E402
                      predict_last, predict_trajectory, predict_windows, read_cmapss, read_rul,
                      status_of)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STATUS_COLORS = {"Healthy": "#16a34a", "Warning": "#f59e0b", "Critical": "#dc2626"}

# Numbers printed by the notebook run (seed 42). Shown as-is in the Experiment tab.
NOTEBOOK_FD001 = pd.DataFrame({
    "Model": ["Average-RUL baseline", "LSTM window 10", "LSTM window 30", "LSTM window 50"],
    "Train RMSE": [None, 17.175, 12.731, 11.202],
    "Val RMSE": [None, 15.537, 11.663, 10.184],
    "Test RMSE": [41.942, 17.972, 13.377, 14.784],
    "Test MAE": [34.830, 12.287, 9.631, 10.557],
})
NOTEBOOK_FD003 = pd.DataFrame({
    "Model": ["Average-RUL baseline", "LSTM window 10", "LSTM window 30", "LSTM window 50"],
    "RMSE": [41.289, 48.884, 49.101, 49.397],
    "MAE": [34.880, 32.514, 31.154, 32.013],
    "R2": [-0.111, -0.558, -0.572, -0.591],
})


@st.cache_resource(show_spinner=False)
def cached_artifacts(model_dir: str):
    return load_artifacts(model_dir)


@st.cache_data(show_spinner=False)
def fleet_predictions(df: pd.DataFrame, _models, _scaler, feature_cols, mode):
    rows = []
    for u, g in df.groupby("unit"):
        feats = _scaler.transform(g[feature_cols]).astype(np.float32)
        rows.append({"engine": int(u), "cycles_observed": int(len(g)),
                     "predicted_RUL": round(predict_last(_models, feats, mode), 2)})
    return pd.DataFrame(rows)


def style_fig(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25)


def badge(label: str) -> str:
    return (f"<span style='background:{STATUS_COLORS[label]};color:white;padding:4px 14px;"
            f"border-radius:999px;font-weight:600'>{label}</span>")


# ----------------------------------------------------------------------------- UI
st.set_page_config(page_title="Turbofan RUL Predictor", page_icon="✈", layout="wide")
st.title("Turbofan RUL Predictor")
st.caption("LSTM-based Remaining Useful Life estimation on NASA C-MAPSS")

with st.sidebar:
    st.header("Setup")
    model_dir = st.text_input("Model folder", value="outputs/models")
    up = st.file_uploader("Test file (test_FD001.txt / test_FD003.txt)", type=["txt"])
    path_in = st.text_input("...or path to a test file", value="")
    rul_up = st.file_uploader("Optional RUL file (RUL_FD001.txt) for scoring", type=["txt"])
    mode = st.radio("Window / model", ["10", "30", "50", "Ensemble"], index=1, horizontal=True,
                    help="Ensemble averages the predictions of the three window sizes.")
    st.subheader("Status thresholds (display only)")
    healthy_at = st.slider("Healthy at or above", 40, 125, 75)
    warning_at = st.slider("Warning at or above", 5, 70, 30)

tab_engine, tab_compare, tab_fleet, tab_exp = st.tabs(
    ["Single engine", "Compare engines", "Fleet overview", "Experiment results"])

# ---------------------------------------------------------------- experiment results (no models needed)
with tab_exp:
    st.subheader("FD001: baseline vs LSTM window size")
    st.dataframe(NOTEBOOK_FD001, hide_index=True, width="stretch")
    st.caption("Window 30 is best on the official FD001 test set; every LSTM beats the baseline. "
               "One seed, 100 test engines: differences of a few cycles may be noise.")
    st.subheader("FD003: models trained on FD001 only (no retraining)")
    st.dataframe(NOTEBOOK_FD003, hide_index=True, width="stretch")
    st.caption("None of the LSTMs beats the constant baseline on FD003, so transfer to the second fault mode is poor.")
    for fname, cap in [("03_fd001_rmse_by_window.png", "FD001 RMSE by window size"),
                       ("04_fd003_pred_vs_true.png", "FD003 predicted vs true RUL"),
                       ("05_fd003_trajectories.png", "Three FD003 engines through time")]:
        p = ROOT / "docs" / "images" / fname
        if p.exists():
            st.image(str(p), caption=cap)

if not (Path(model_dir) / "scaler_fd001.joblib").exists():
    for t in (tab_engine, tab_compare, tab_fleet):
        with t:
            st.error(f"No trained models in '{model_dir}'. Run the notebook first so it writes outputs/models/.")
    st.stop()

scaler, feature_cols, models = cached_artifacts(model_dir)

df = None
try:
    if up is not None:
        df = read_cmapss(up)
    elif path_in.strip():
        df = read_cmapss(path_in.strip())
except Exception as e:  # noqa: BLE001
    for t in (tab_engine, tab_compare, tab_fleet):
        with t:
            st.error(f"Could not read the test file: {e}")
    st.stop()

if df is None:
    for t in (tab_engine, tab_compare, tab_fleet):
        with t:
            st.info("Upload a C-MAPSS test file in the sidebar to begin.")
    st.stop()

true_rul = None
if rul_up is not None:
    try:
        true_rul = read_rul(rul_up)
        if len(true_rul) != df["unit"].nunique():
            st.warning(f"RUL file has {len(true_rul)} rows but the test file has {df['unit'].nunique()} engines; "
                       "scoring is skipped.")
            true_rul = None
    except Exception as e:  # noqa: BLE001
        st.warning(f"Could not read the RUL file: {e}")

engines = sorted(df["unit"].unique().tolist())
st.success(f"Loaded {len(engines)} engines, {len(df):,} rows.")


def engine_features(u):
    g = df[df["unit"] == u].sort_values("cycle")
    return g, scaler.transform(g[feature_cols]).astype(np.float32)


# ---------------------------------------------------------------- single engine
with tab_engine:
    c1, c2 = st.columns([1, 3])
    with c1:
        engine = st.selectbox("Engine ID", engines)
        default_true = f"{float(true_rul[engines.index(engine)]):.0f}" if true_rul is not None else ""
        true_txt = st.text_input("True RUL at last cycle (optional)", value=default_true,
                                 key=f"true_{engine}_{default_true}")
        sensors = st.multiselect("Sensors to plot", feature_cols, default=feature_cols[2:5])

    g, feats = engine_features(engine)
    cycles = g["cycle"].to_numpy()
    traj = predict_trajectory(models, feats, mode)
    last = float(traj[-1])
    label = status_of(last, healthy_at, warning_at)

    true_val = None
    if true_txt.strip():
        try:
            true_val = float(true_txt)
        except ValueError:
            st.warning("True RUL must be a number.")

    with c2:
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted RUL (cycles)", f"{last:.1f}")
        m2.metric("Last observed cycle", int(cycles[-1]))
        if true_val is not None:
            m3.metric("Error (pred - true)", f"{last - min(true_val, RUL_CAP):+.1f}",
                      help="True RUL is capped at 125, as in training.")
        st.markdown(badge(label), unsafe_allow_html=True)
        short = padded_windows(len(cycles), mode)
        if short:
            st.warning(f"This engine has only {len(cycles)} cycles, fewer than window(s) {short}. "
                       "Those windows are front-padded with the first reading, which can bias the "
                       "prediction upward.")

        fig, ax = plt.subplots(figsize=(8, 3.4))
        ax.plot(cycles, traj, color="#6366f1", lw=2.2, label=f"Predicted RUL ({mode})")
        ax.fill_between(cycles, traj, alpha=0.12, color="#6366f1")
        ax.axhline(healthy_at, color="#16a34a", ls=":", lw=1, label="Healthy threshold")
        ax.axhline(warning_at, color="#dc2626", ls=":", lw=1, label="Warning threshold")
        if true_val is not None:
            ax.scatter([cycles[-1]], [min(true_val, RUL_CAP)], color="#dc2626", s=70, zorder=3,
                       label="True RUL (last cycle, capped)")
        ax.set_xlabel("Operating cycle")
        ax.set_ylabel("Predicted RUL")
        ax.set_ylim(0, RUL_CAP + 10)
        ax.legend(fontsize=8)
        style_fig(ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("All window sizes for this engine")
    per_w = {f"window {w}": round(float(predict_windows(models[w], make_windows(feats, w))[-1]), 2)
             for w in WINDOWS}
    per_w["ensemble"] = round(float(np.mean(list(per_w.values()))), 2)
    st.dataframe(pd.DataFrame([per_w]), hide_index=True, width="stretch")

    if sensors:
        st.subheader("Sensor explorer")
        fig, axes = plt.subplots(len(sensors), 1, figsize=(8, 2.0 * len(sensors)), sharex=True)
        axes = np.atleast_1d(axes)
        for ax, s in zip(axes, sensors):
            ax.plot(g["cycle"], g[s], lw=1.3)
            ax.set_ylabel(s)
            style_fig(ax)
        axes[-1].set_xlabel("Operating cycle")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ---------------------------------------------------------------- compare engines
with tab_compare:
    picks = st.multiselect("Engines to compare (up to 6)", engines, default=engines[:3], max_selections=6)
    if picks:
        fig, ax = plt.subplots(figsize=(9, 4))
        for u in picks:
            gu, fu = engine_features(u)
            ax.plot(gu["cycle"], predict_trajectory(models, fu, mode), lw=1.8, label=f"engine {u}")
        ax.axhline(healthy_at, color="#16a34a", ls=":", lw=1)
        ax.axhline(warning_at, color="#dc2626", ls=":", lw=1)
        ax.set_xlabel("Operating cycle")
        ax.set_ylabel(f"Predicted RUL ({mode})")
        ax.set_ylim(0, RUL_CAP + 10)
        ax.legend(fontsize=8, ncol=3)
        style_fig(ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        rows = []
        for u in picks:
            _, fu = engine_features(u)
            p = predict_last(models, fu, mode)
            rows.append({"engine": u, "cycles_observed": len(fu), "predicted_RUL": round(p, 2),
                         "status": status_of(p, healthy_at, warning_at)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info("Pick at least one engine.")

# ---------------------------------------------------------------- fleet overview
with tab_fleet:
    fleet = fleet_predictions(df, models, scaler, feature_cols, mode)
    fleet["status"] = fleet["predicted_RUL"].apply(lambda r: status_of(r, healthy_at, warning_at))
    if true_rul is not None:
        fleet["true_RUL_capped"] = np.minimum(true_rul, RUL_CAP)
        fleet["error"] = (fleet["predicted_RUL"] - fleet["true_RUL_capped"]).round(2)

    counts = fleet["status"].value_counts().reindex(["Critical", "Warning", "Healthy"]).fillna(0).astype(int)
    k1, k2, k3 = st.columns(3)
    k1.metric("Critical", int(counts["Critical"]))
    k2.metric("Warning", int(counts["Warning"]))
    k3.metric("Healthy", int(counts["Healthy"]))

    if true_rul is not None:
        err = fleet["error"].to_numpy()
        s1, s2 = st.columns(2)
        s1.metric("RMSE vs official RUL (capped)", f"{np.sqrt(np.mean(err ** 2)):.2f}")
        s2.metric("MAE", f"{np.mean(np.abs(err)):.2f}")

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        ax.bar(counts.index, counts.values, color=[STATUS_COLORS[k] for k in counts.index])
        ax.set_ylabel("engines")
        style_fig(ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with right:
        if true_rul is not None:
            fig, ax = plt.subplots(figsize=(4.6, 3.2))
            ax.scatter(fleet["true_RUL_capped"], fleet["predicted_RUL"], s=16, c="#6366f1")
            ax.plot([0, RUL_CAP], [0, RUL_CAP], "k--", lw=1, label="ideal (y = x)")
            ax.set_xlabel("true RUL (capped)")
            ax.set_ylabel("predicted RUL")
            ax.legend(fontsize=8)
            style_fig(ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.caption("Upload the matching RUL file in the sidebar to see predicted vs true.")

    st.subheader("Engines ranked by predicted RUL (most urgent first)")
    ranked = fleet.sort_values("predicted_RUL").reset_index(drop=True)
    st.dataframe(ranked, hide_index=True, width="stretch")
    buf = io.StringIO()
    ranked.to_csv(buf, index=False)
    st.download_button("Download predictions as CSV", buf.getvalue(), file_name="rul_predictions.csv",
                       mime="text/csv")
