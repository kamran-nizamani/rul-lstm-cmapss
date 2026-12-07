"""Turbofan RUL Predictor - Streamlit GUI for the LSTM models trained in the notebook.

Run the notebook first (it writes outputs/models/), then:

    streamlit run gui/app.py

Features
  * Load a C-MAPSS test file (upload or path), FD001 or FD003, optional RUL file
  * Single-engine view: predicted RUL, health status, RUL trajectory, true-RUL error
  * Window 10 / 30 / 50 or an ensemble (average of all three)
  * Sensor explorer: plot any retained sensors for the selected engine
  * Fleet view: every engine ranked by predicted RUL, status counts, CSV download
  * With an RUL file: RMSE / MAE, predicted-vs-true scatter, per-engine error table
  * Adjustable Healthy / Warning thresholds (display only, not part of the research)
"""
import io
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUL_CAP = 125
WINDOWS = [10, 30, 50]
COLUMNS = ["unit", "cycle"] + [f"op{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STATUS_COLORS = {"Healthy": "#16a34a", "Warning": "#f59e0b", "Critical": "#dc2626"}


class LSTMRegressor(nn.Module):
    """Same architecture as the notebook (section 5.3)."""

    def __init__(self, n_features, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


@st.cache_resource(show_spinner=False)
def load_artifacts(model_dir: str):
    d = Path(model_dir)
    scaler = joblib.load(d / "scaler_fd001.joblib")
    feature_cols = json.load(open(d / "feature_columns.json"))["feature_cols"]
    models = {}
    for w in WINDOWS:
        ckpt = torch.load(d / f"lstm_window_{w}.pt", map_location=DEVICE)
        hp = ckpt["hparams"]
        m = LSTMRegressor(ckpt["n_features"], hp["hidden"], hp["layers"], hp["dropout"]).to(DEVICE)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        models[w] = m
    return scaler, feature_cols, models


def read_cmapss(source) -> pd.DataFrame:
    df = pd.read_csv(source, sep=r"\s+", header=None)
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"Expected {len(COLUMNS)} columns, found {df.shape[1]}. Is this a C-MAPSS file?")
    df.columns = COLUMNS
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df.sort_values(["unit", "cycle"]).reset_index(drop=True)


def read_rul(source) -> np.ndarray:
    r = pd.read_csv(source, sep=r"\s+", header=None)
    if r.shape[1] != 1:
        raise ValueError("RUL file must have exactly one column.")
    return r.iloc[:, 0].astype(float).to_numpy()


def make_windows(feats: np.ndarray, w: int) -> np.ndarray:
    """(n_cycles, f) -> (n_cycles, w, f); window i ends at cycle i, front-padded."""
    pad = np.repeat(feats[:1], w - 1, axis=0)
    padded = np.concatenate([pad, feats], axis=0)
    win = sliding_window_view(padded, window_shape=w, axis=0)
    return np.ascontiguousarray(win.transpose(0, 2, 1)).astype(np.float32)


@torch.no_grad()
def predict_windows(model, X: np.ndarray) -> np.ndarray:
    pred = model(torch.from_numpy(X).to(DEVICE)).cpu().numpy() * RUL_CAP
    return np.clip(pred, 0, RUL_CAP)


def predict_trajectory(models, feats, mode):
    """Predicted RUL at every cycle of one engine. mode = 10/30/50 or 'Ensemble'."""
    if mode == "Ensemble":
        return np.mean([predict_windows(models[w], make_windows(feats, w)) for w in WINDOWS], axis=0)
    return predict_windows(models[int(mode)], make_windows(feats, int(mode)))


def status_of(rul: float, healthy_at: float, warning_at: float) -> str:
    if rul >= healthy_at:
        return "Healthy"
    if rul >= warning_at:
        return "Warning"
    return "Critical"


def style_fig(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25)


def badge(label: str) -> str:
    return (f"<span style='background:{STATUS_COLORS[label]};color:white;padding:4px 14px;"
            f"border-radius:999px;font-weight:600'>{label}</span>")


@st.cache_data(show_spinner=False)
def fleet_predictions(df: pd.DataFrame, _models, _scaler, feature_cols, mode):
    rows = []
    for u, g in df.groupby("unit"):
        feats = _scaler.transform(g[feature_cols]).astype(np.float32)
        if mode == "Ensemble":
            per_w = {w: float(predict_windows(_models[w], make_windows(feats[-w:], w))[-1]) for w in WINDOWS}
            pred = float(np.mean(list(per_w.values())))
        else:
            w = int(mode)
            pred = float(predict_windows(_models[w], make_windows(feats[-w:], w))[-1])
        rows.append({"engine": int(u), "last_cycle": int(g["cycle"].max()), "predicted_RUL": round(pred, 2)})
    return pd.DataFrame(rows)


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

if not (Path(model_dir) / "scaler_fd001.joblib").exists():
    st.error(f"No trained models in '{model_dir}'. Run the notebook first so it writes outputs/models/.")
    st.stop()

scaler, feature_cols, models = load_artifacts(model_dir)

df = None
try:
    if up is not None:
        df = read_cmapss(up)
    elif path_in.strip():
        df = read_cmapss(path_in.strip())
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read the test file: {e}")
    st.stop()

if df is None:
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
tab_engine, tab_fleet = st.tabs(["Single engine", "Fleet overview"])

# ---------------------------------------------------------------- single engine
with tab_engine:
    c1, c2 = st.columns([1, 3])
    with c1:
        engine = st.selectbox("Engine ID", engines)
        default_true = ""
        if true_rul is not None:
            default_true = f"{float(true_rul[engines.index(engine)]):.0f}"
        true_txt = st.text_input("True RUL at last cycle (optional)", value=default_true,
                                 key=f"true_{engine}_{default_true}")
        sensors = st.multiselect("Sensors to plot", feature_cols, default=feature_cols[2:5])

    g = df[df["unit"] == engine].sort_values("cycle")
    feats = scaler.transform(g[feature_cols]).astype(np.float32)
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
