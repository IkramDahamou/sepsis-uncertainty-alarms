import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import sequence_model as sm


def setup(seed=0):
    sm.keras.utils.set_random_seed(seed)
    n = np.array([10, 30, 50, 24])
    X = np.random.default_rng(0).normal(size=(n.sum(), 5)).astype("float32")
    return sm.build(5, 8, 0.5), X, np.r_[0, n.cumsum()[:-1]], n


def test_prediction_ignores_the_future_and_other_patients():
    model, X, starts, n = setup()
    p = sm.Predictor(model, X, starts, n).deterministic()
    changed = X.copy()
    changed[starts[2] + 20:] = 9  # future of patient 2, all of patient 3
    q = sm.Predictor(model, changed, starts, n).deterministic()
    np.testing.assert_allclose(p[:starts[2] + 20], q[:starts[2] + 20], atol=1e-6)
    assert np.abs(p - q)[starts[2] + 20:].max() > 1e-3
    alone = sm.Predictor(model, X[starts[1]:starts[1] + 30], np.array([0]), np.array([30])).deterministic()
    np.testing.assert_allclose(alone, p[starts[1]:starts[1] + 30], atol=1e-6)


def test_mc_dropout_is_random_and_leaves_model_unchanged():
    model, X, starts, n = setup()
    pred = sm.Predictor(model, X, starts, n)
    before = pred.deterministic()
    mean, sd = pred.mc(20)
    assert (sd > 0).all() and ((mean > 0) & (mean < 1)).all()
    np.testing.assert_array_equal(before, pred.deterministic())


def test_batches_cover_every_patient_once():
    n = np.random.default_rng(0).integers(8, 336, 1000)
    for rng in (None, np.random.default_rng(1)):
        assert sorted(np.concatenate(sm.batches(n, 64, rng))) == list(range(1000))
