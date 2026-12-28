"""Load Challenge 2019 and define leakage-safe patient splits.

Emory (hospital B) is the development site: train / val / calib / test.
Hospital A (Beth Israel Deaconess, "BIDMC") is an external test only (protocol amendment 1,
28 December 2026). It lives in its own table, so load_table() still returns Emory alone.
HiRID (Bern) is loaded by a separate module.

SepsisLabel is already shifted by the organisers: it becomes 1 six hours BEFORE
onset. So onset hour = first positive hour + 6, unless the patient's first
recorded row is already positive (`onset_censored`): onset is then only known to
be at or before that value.
"""
import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("SEPSIS_DATA", "C:/SepsisNet_data/challenge2019"))
HOSPITALS = {"Emory": "training_setB"}
EXTERNAL = {"BIDMC": "training_setA"}
VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos",
        "Calcium", "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate",
        "Magnesium", "Phosphate", "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb",
        "PTT", "WBC", "Fibrinogen", "Platelets"]
STATIC = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]
COLUMNS = VITALS + LABS + STATIC + ["ICULOS", "SepsisLabel"]
SPLITS = {"train": 0.55, "val": 0.10, "calib": 0.15, "test": 0.20}


def build_table(hospitals: dict = HOSPITALS, table: str = "hourly.parquet") -> pd.DataFrame:
    """Parse the zip(s) into <ROOT>/<table> (one row per patient-hour)."""
    frames = []
    for hospital, folder in hospitals.items():
        with zipfile.ZipFile(ROOT / f"{folder}.zip") as z:
            names = sorted(z.namelist())
            texts = [z.read(n).decode().strip().split("\n") for n in names]
        if any(t[0].strip().split("|") != COLUMNS for t in texts):
            raise ValueError(f"Unexpected header in {folder}")
        body = "\n".join(line for t in texts for line in t[1:])
        df = pd.read_csv(io.StringIO(body), sep="|", names=COLUMNS)
        df.insert(0, "patient", np.repeat([n[:-4] for n in names], [len(t) - 1 for t in texts]))
        df.insert(1, "hospital", hospital)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df[["ICULOS", "SepsisLabel"]] = df[["ICULOS", "SepsisLabel"]].astype("int16")
    df.to_parquet(ROOT / table, index=False)
    return df


def load_table() -> pd.DataFrame:
    """Emory only."""
    path = ROOT / "hourly.parquet"
    return pd.read_parquet(path) if path.exists() else build_table()


def load_external() -> pd.DataFrame:
    """Hospital A only: external test, never used for fitting or tuning."""
    path = ROOT / "hourly_bidmc.parquet"
    return pd.read_parquet(path) if path.exists() else build_table(EXTERNAL, path.name)


def patient_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per patient: hospital, hours, sepsis, onset_hour, onset_censored."""
    g = df.groupby("patient", sort=True)
    out = g.agg(hospital=("hospital", "first"), hours=("ICULOS", "size"),
                first_hour=("ICULOS", "min"), sepsis=("SepsisLabel", "max"))
    first_pos = df[df.SepsisLabel == 1].groupby("patient").ICULOS.min()
    out["onset_hour"] = first_pos + 6
    out["onset_censored"] = first_pos.reindex(out.index).eq(out.first_hour)
    return out


def assign_splits(patients: pd.DataFrame, seed: int = 2026) -> pd.Series:
    """Patient-level split, stratified by sepsis."""
    split = pd.Series("", index=patients.index, name="split")
    rng = np.random.default_rng(seed)
    cuts = np.cumsum(list(SPLITS.values()))[:-1]
    for s in (0, 1):
        ids = patients.index[patients.sepsis == s].to_numpy()
        ids = rng.permutation(ids)
        for name, part in zip(SPLITS, np.split(ids, np.round(cuts * len(ids)).astype(int))):
            split[part] = name
    return split


def forward_fill(df: pd.DataFrame, cols: list[str] = VITALS + LABS) -> pd.DataFrame:
    """Carry the last PAST value forward within each patient (no future information)."""
    out = df.copy()
    out[cols] = df.groupby("patient", sort=False)[cols].ffill()
    return out
