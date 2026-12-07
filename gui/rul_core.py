"""Model + data helpers shared by the GUI and the tests (no Streamlit dependency)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view

RUL_CAP = 125
WINDOWS = [10, 30, 50]
COLUMNS = ["unit", "cycle"] + [f"op{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def load_artifacts(model_dir):
    """Return (scaler, feature_cols, {window: model}) from the notebook's outputs/models folder."""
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
    """(n_cycles, f) -> (n_cycles, w, f); window i ends at cycle i, front-padded with the first reading."""
    pad = np.repeat(feats[:1], w - 1, axis=0)
    padded = np.concatenate([pad, feats], axis=0)
    win = sliding_window_view(padded, window_shape=w, axis=0)
    return np.ascontiguousarray(win.transpose(0, 2, 1)).astype(np.float32)


@torch.no_grad()
def predict_windows(model, X: np.ndarray) -> np.ndarray:
    pred = model(torch.from_numpy(X).to(DEVICE)).cpu().numpy() * RUL_CAP
    return np.clip(pred, 0, RUL_CAP)


def predict_trajectory(models, feats, mode):
    """Predicted RUL at every cycle of one engine. mode = '10' / '30' / '50' or 'Ensemble'."""
    if mode == "Ensemble":
        return np.mean([predict_windows(models[w], make_windows(feats, w)) for w in WINDOWS], axis=0)
    return predict_windows(models[int(mode)], make_windows(feats, int(mode)))


def predict_last(models, feats, mode) -> float:
    """Prediction for the last observed cycle only (what the official test protocol scores)."""
    ws = WINDOWS if mode == "Ensemble" else [int(mode)]
    vals = [float(predict_windows(models[w], make_windows(feats[-w:], w))[-1]) for w in ws]
    return float(np.mean(vals))


def padded_windows(n_cycles: int, mode) -> list:
    """Window sizes whose last window is partly front-padded because the engine is too short."""
    ws = WINDOWS if mode == "Ensemble" else [int(mode)]
    return [w for w in ws if n_cycles < w]


def status_of(rul: float, healthy_at: float, warning_at: float) -> str:
    if rul >= healthy_at:
        return "Healthy"
    if rul >= warning_at:
        return "Warning"
    return "Critical"
