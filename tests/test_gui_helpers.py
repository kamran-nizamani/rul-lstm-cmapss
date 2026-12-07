import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.preprocessing import MinMaxScaler

torch = pytest.importorskip("torch")
pytest.importorskip("streamlit")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gui"))


def _load_helpers():
    """Import the pure helpers from app.py without running the Streamlit UI."""
    src = (ROOT / "gui" / "app.py").read_text()
    head = src.split("# ----------------------------------------------------------------------------- UI")[0]
    ns = {"__name__": "gui_helpers"}
    exec(compile(head, "app_helpers", "exec"), ns)
    return ns


H = _load_helpers()


def test_make_windows_shape_and_padding():
    feats = np.arange(12, dtype=np.float32).reshape(6, 2)
    W = H["make_windows"](feats, 4)
    assert W.shape == (6, 4, 2)
    assert np.allclose(W[-1, -1], feats[-1]) and np.allclose(W[-1, 0], feats[-4])
    assert np.allclose(W[0], np.repeat(feats[:1], 4, axis=0))  # front padded


def test_status_thresholds():
    s = H["status_of"]
    assert s(100, 75, 30) == "Healthy"
    assert s(50, 75, 30) == "Warning"
    assert s(10, 75, 30) == "Critical"


def test_predictions_are_clipped_to_cap():
    model = H["LSTMRegressor"](5)
    X = np.random.RandomState(0).randn(8, 10, 5).astype(np.float32) * 100
    p = H["predict_windows"](model, X)
    assert p.min() >= 0 and p.max() <= 125


def test_trajectory_modes():
    models = {w: H["LSTMRegressor"](4) for w in (10, 30, 50)}
    feats = np.random.RandomState(1).rand(40, 4).astype(np.float32)
    single = H["predict_trajectory"](models, feats, "30")
    ens = H["predict_trajectory"](models, feats, "Ensemble")
    assert single.shape == ens.shape == (40,)
