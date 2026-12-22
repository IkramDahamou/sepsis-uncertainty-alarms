"""HiRID loader on small synthetic tables (no real HiRID data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import hirid  # noqa: E402
from challenge2019 import COLUMNS  # noqa: E402

T0 = pd.Timestamp("2010-01-01 08:00")


def tables(sepsis=True):
    general = pd.DataFrame({"patientid": [1, 2], "admissiontime": [T0, T0], "sex": ["M", "F"], "age": [70, 50]})
    rows = []
    for pid in (1, 2):
        for hour in range(30):
            t = T0 + pd.Timedelta(hours=hour, minutes=10)
            rows += [(pid, t, 0, 80.0 + hour, 200), (pid, t + pd.Timedelta(minutes=20), 0, 90.0 + hour, 200),
                     (pid, t, 0, 75.0, 110)]
            plt = 200.0 if (pid == 2 or hour < 15) else 40.0          # SOFA coag 0 -> 3 at hour 16
            rows.append((pid, t, 0, plt, 20000110))
        rows.append((pid, T0 + pd.Timedelta(hours=3), 2, 999.0, 200))  # invalidated: dropped
        rows.append((pid, T0 + pd.Timedelta(hours=2), 0, 5.0, 20005110))  # glucose 5 mmol/L
    obs = pd.DataFrame(rows, columns=["patientid", "datetime", "status", "value", "variableid"])
    drugs = pd.DataFrame({"patientid": [1, 1], "pharmaid": [163, 163],
                          "givenat": [T0 + pd.Timedelta(hours=11, minutes=5), T0 + pd.Timedelta(hours=19)],
                          "givendose": [1.0, 1.0], "recordstatus": [8, 8]})
    if not sepsis:
        drugs = drugs.iloc[:1]
    return general, obs, drugs


def test_format_units_and_hours():
    df = hirid.build(*tables())
    assert list(df.columns) == ["patient", "hospital"] + COLUMNS
    p2 = df[df.patient == "hirid_2"].set_index("ICULOS")
    assert p2.index.min() == 1 and p2.index.max() == 30 and p2.SepsisLabel.sum() == 0
    assert p2.loc[1, "HR"] == 85.0                      # median of 80 and 90 within hour 1
    assert p2.loc[4, "HR"] == 88.0                      # invalidated 999 ignored
    assert p2.loc[3, "Glucose"] == pytest.approx(90.08)  # 5 mmol/L -> mg/dL
    assert np.isnan(p2.loc[2, "Glucose"])               # no forward fill in the table itself
    assert set(df.Gender) == {0, 1} and df.TroponinI.isna().all() and df.Hct.isna().all()


def test_sepsis_onset_label_and_truncation():
    df = hirid.build(*tables())
    p1 = df[df.patient == "hirid_1"].set_index("ICULOS")
    # SI at hour 12 (first dose, second within 24 h); SOFA rise at hour 16 -> onset = 12
    assert p1.index.max() == 12 + hirid.AFTER_ONSET
    assert p1.SepsisLabel.idxmax() == 12 - hirid.SHIFT and p1.SepsisLabel.loc[6:].all()


def test_single_dose_is_not_suspicion():
    df = hirid.build(*tables(sepsis=False))
    assert df.SepsisLabel.sum() == 0 and df.groupby("patient").ICULOS.max().eq(30).all()


def test_refuses_onedrive():
    with pytest.raises(RuntimeError):
        hirid.check_location(Path("C:/Users/x/OneDrive/data"))
    hirid.check_location(Path("C:/SepsisNet_data/hirid"))
