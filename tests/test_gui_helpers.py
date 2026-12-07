import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gui"))
import rul_core as H  # noqa: E402


def notebook_last_window(feats, w):
    """Reference: notebook's build_last_windows for one engine."""
    tail = feats[-w:]
    if len(tail) < w:
        tail = np.concatenate([np.repeat(tail[:1], w - len(tail), axis=0), tail], axis=0)
    return tail


def test_make_windows_shape_and_padding():
    feats = np.arange(12, dtype=np.float32).reshape(6, 2)
    W = H.make_windows(feats, 4)
    assert W.shape == (6, 4, 2)
    assert np.allclose(W[-1, -1], feats[-1]) and np.allclose(W[-1, 0], feats[-4])
    assert np.allclose(W[0], np.repeat(feats[:1], 4, axis=0))


@pytest.mark.parametrize("n_cycles", [5, 30, 80])
def test_last_window_matches_notebook_protocol(n_cycles):
    feats = np.random.RandomState(n_cycles).rand(n_cycles, 3).astype(np.float32)
    for w in (10, 30, 50):
        assert np.allclose(H.make_windows(feats[-w:], w)[-1], notebook_last_window(feats, w))


def test_status_thresholds():
    assert H.status_of(100, 75, 30) == "Healthy"
    assert H.status_of(50, 75, 30) == "Warning"
    assert H.status_of(10, 75, 30) == "Critical"


def test_predictions_are_clipped_to_cap():
    model = H.LSTMRegressor(5)
    X = np.random.RandomState(0).randn(8, 10, 5).astype(np.float32) * 100
    p = H.predict_windows(model, X)
    assert p.min() >= 0 and p.max() <= H.RUL_CAP


def test_trajectory_and_last_agree():
    models = {w: H.LSTMRegressor(4).eval() for w in H.WINDOWS}
    feats = np.random.RandomState(1).rand(60, 4).astype(np.float32)
    for mode in ("10", "30", "50", "Ensemble"):
        traj = H.predict_trajectory(models, feats, mode)
        assert traj.shape == (60,)
        assert abs(traj[-1] - H.predict_last(models, feats, mode)) < 1e-3


def test_padded_windows():
    assert H.padded_windows(40, "Ensemble") == [50]
    assert H.padded_windows(40, "30") == []
    assert H.padded_windows(8, "Ensemble") == [10, 30, 50]
