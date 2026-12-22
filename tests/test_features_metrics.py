import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import challenge2019 as c
import metrics as m
from features import make_features


def toy(labels, start=1, name="a"):
    n = len(labels)
    return pd.DataFrame({"patient": name, "ICULOS": range(start, start + n), "SepsisLabel": labels})


def test_features_do_not_change_when_the_future_is_removed():
    df = c.load_table()
    df = df[df.patient.isin(df.patient.unique()[:200])].reset_index(drop=True)
    cut = df[df.ICULOS <= 15].reset_index(drop=True)
    full = make_features(df)[df.ICULOS <= 15].reset_index(drop=True)
    pd.testing.assert_frame_equal(full, make_features(cut))


def test_features_do_not_mix_patients():
    df = c.load_table()
    ids = df.patient.unique()[:50]
    df = df[df.patient.isin(ids)].reset_index(drop=True)
    one = df[df.patient == ids[7]]
    alone = make_features(one.reset_index(drop=True))
    pd.testing.assert_frame_equal(make_features(df).loc[one.index].reset_index(drop=True), alone)


def official_utility(labels, preds):
    """Direct transcription of the published per-patient scoring rule."""
    ts = np.argmax(labels) + 6 if any(labels) else np.inf
    u = 0
    for t, p in enumerate(preds):
        if t > ts + 3:
            continue
        if np.isinf(ts):
            u += -0.05 if p else 0
        elif p:
            u += max((t - ts + 12) / 6, -0.05) if t <= ts - 6 else (3 - (t - ts)) / 9
        else:
            u += 0 if t <= ts - 6 else -2 * (t - ts + 6) / 9
    return u


def test_utility_matches_reference_rule_and_bounds():
    rng = np.random.default_rng(1)
    frames = [toy([0] * 20 + [1] * 12, name="s1"), toy([0] * 30, name="n1"), toy([1] * 9, name="s2")]
    df = pd.concat(frames, ignore_index=True)
    best = np.concatenate([(m.hours_to_onset(f) >= -12) & (m.hours_to_onset(f) <= 3) for f in frames])
    ref = lambda a: sum(official_utility(f.SepsisLabel.to_numpy(), x)
                        for f, x in zip(frames, np.split(a, [32, 62])))
    assert m.utility(df, best) == 1 and m.utility(df, np.zeros(len(df), bool)) == 0
    for _ in range(20):
        a = rng.random(len(df)) < 0.4
        expected = (ref(a) - ref(a & False)) / (ref(best) - ref(a & False))
        assert np.isclose(m.utility(df, a), expected)


def test_alarm_metrics_and_silence():
    df = pd.concat([toy([0] * 20 + [1] * 10, name="s"), toy([0] * 18, name="n")], ignore_index=True)
    alarm = np.zeros(48, bool)
    alarm[[2, 20, 21, 40]] = True  # hour 3 too early, hours 21-22 in window (onset 27), one in n
    r = m.alarm_metrics(df, alarm)
    assert r["patient_sensitivity"] == 1 and r["median_lead_hours"] == 6
    assert np.isclose(r["false_alarms_per_24h"], 24 * 2 / 48) and r["alarm_ppv"] == 0.5
    assert np.flatnonzero(m.silence(alarm, df.patient.to_numpy(), 6)).tolist() == [2, 20, 40]
