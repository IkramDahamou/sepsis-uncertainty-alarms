import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import metrics as m
import policies as pol


def cohort(seed, n=300):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        T = rng.integers(10, 60)
        y = np.zeros(T, int)
        if i % 5 == 0:
            y[rng.integers(0, T - 5):] = 1
        out.append(pd.DataFrame({"patient": f"p{i:04d}", "ICULOS": range(1, T + 1), "SepsisLabel": y}))
    df = pd.concat(out, ignore_index=True)
    return df, np.clip(0.1 + 0.2 * df.SepsisLabel + rng.normal(0, 0.1, len(df)), 0.001, 0.999).to_numpy(), rng


def test_fast_metrics_match_reference_implementation():
    df, p, _ = cohort(0)
    A = pol.Alarms(df)
    for mute in (0, 6):
        a = A.apply(p, 0.25, mute=mute)
        ref = p >= 0.25
        ref = m.silence(ref, df.patient.to_numpy(), mute) if mute else ref
        np.testing.assert_array_equal(a, ref)
        r = m.alarm_metrics(df, ref)
        assert np.allclose(A.summary(a), (r["patient_sensitivity"], r["false_alarms_per_24h"]))


def test_persistence_is_within_patient():
    df = pd.DataFrame({"patient": ["a"] * 3 + ["b"] * 3, "ICULOS": [1, 2, 3] * 2, "SepsisLabel": 0})
    s = np.array([0, 1, 1, 1, 1, 0.0])
    assert pol.Alarms(df).apply(s, 0.5, persist=2).tolist() == [False, False, True, False, True, False]


def test_threshold_respects_target_and_useless_sd_gives_no_gain():
    df, p, rng = cohort(1)
    A = pol.Alarms(df)
    t = A.threshold(p, 1.0)
    assert A.summary(A.apply(p, t))[1] <= 1.0
    alpha, _ = pol.tune(A, p, np.full(len(p), 0.1), 1.0)
    assert alpha == 0
