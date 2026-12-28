import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import challenge2019 as c


@pytest.fixture(scope="module")
def data():
    df = c.load_table()
    return df, c.patient_table(df)


def test_counts_and_unique_hours(data):
    df, p = data
    assert p.hospital.value_counts().to_dict() == {"Emory": 20000}
    assert p.index.str.startswith("p1").all()  # hospital A ids start with p0
    assert not df.duplicated(["patient", "ICULOS"]).any()
    assert (df.groupby("patient").ICULOS.diff().dropna() == 1).all()


def test_external_hospital_is_separate_and_well_formed(data):
    if not (c.ROOT / "training_setA.zip").exists():
        pytest.skip("hospital A not downloaded")
    a, emory = c.load_external(), data[1]
    assert set(a.hospital) == {"BIDMC"} and a.patient.nunique() == 20336
    assert not set(a.patient) & set(emory.index)
    assert list(a.columns) == list(data[0].columns)
    assert (a.groupby("patient").ICULOS.diff().dropna() == 1).all()
    assert (a.groupby("patient").SepsisLabel.diff().dropna() >= 0).all()


def test_label_never_returns_to_zero(data):
    df, _ = data
    assert (df.groupby("patient").SepsisLabel.diff().dropna() >= 0).all()


def test_split_is_patient_level_and_reproducible(data):
    _, p = data
    s = c.assign_splits(p)
    assert s.equals(c.assign_splits(p))
    assert set(s) == set(c.SPLITS)
    rates = p.groupby(s).sepsis.mean()
    assert rates.max() - rates.min() < 0.002


def test_onset_and_forward_fill_use_no_future():
    df = pd.DataFrame({"patient": ["a"] * 3 + ["b"] * 2, "hospital": "A",
                       "ICULOS": [1, 2, 3, 1, 2], "SepsisLabel": [0, 0, 1, 1, 1],
                       "HR": [np.nan, 80, np.nan, np.nan, 90]})
    p = c.patient_table(df)
    assert p.onset_hour.tolist() == [9, 7]
    assert p.onset_censored.tolist() == [False, True]
    hr = c.forward_fill(df, ["HR"]).HR
    assert np.isnan(hr[0]) and hr[2] == 80 and np.isnan(hr[3])
