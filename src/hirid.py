"""Load HiRID v1.1.1 (Bern University Hospital) into the hourly Challenge 2019 format.

The output has exactly the columns of the Emory table (challenge2019.COLUMNS) plus
`patient`, so the frozen Emory models and feature code run on it unchanged.

DATA USE: HiRID is credentialed data. Keep it outside OneDrive (ROOT below), never
copy patient-level rows to an online service or AI tool, and share only aggregates.

Sources of the mapping (read 22 Dec 2026, to re-check against the files themselves):
  - table schemas: https://hirid.intensivecare.ai/structure-of-the-published-data
  - variable ids and unit factors: ricu concept-dict.json (eth-mds/ricu, branch main)
Entries marked VERIFY rely on an assumption that must be checked with
experiments/step4_hirid_check.py before any model is evaluated.

Sepsis label, an approximation of the Challenge definition (HiRID has no culture data):
  suspected infection (SI) = first antibiotic dose followed by another antibiotic dose
  within 24 h; SOFA onset = first hour in [SI - 24 h, SI + 12 h] where SOFA has risen
  by >= 2 over its minimum since the start of that window; onset = earlier of the two.
  SepsisLabel = 1 from onset - 6 h; septic stays end at onset + 3 h, as in the
  Challenge data (checked on Emory: 919 of 919 uncensored septic records).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from challenge2019 import COLUMNS, LABS, VITALS

ROOT = Path(os.environ.get("HIRID_DATA", "C:/SepsisNet_data/hirid"))
MAX_HOURS = 336            # longest Emory record
AFTER_ONSET = 3            # Challenge records end 3 h after onset
SHIFT = 6                  # Challenge label starts 6 h before onset
INVALID_OBS = 2 | 32       # status bits: invalidated, notified but not measured
INVALID_DRUG = 2 | 32      # recordstatus bits: invalidated, notified but not administered

# Challenge column -> (HiRID variableids, factor to Challenge units, note)
VARIABLES = {
    "HR": ([200], 1, ""), "O2Sat": ([4000, 8280], 1, ""), "Temp": ([410, 400, 7100], 1, ""),
    "SBP": ([100], 1, ""), "MAP": ([110, 610], 1, ""), "DBP": ([120], 1, ""),
    "Resp": ([300, 310], 1, ""), "EtCO2": ([2200, 8290, 30010009], 1, ""),
    "BaseExcess": ([20001300], 1, ""), "HCO3": ([20004200], 1, ""),
    "FiO2": ([2010], 0.01, "% to fraction; VERIFY"), "pH": ([20000300], 1, ""),
    "PaCO2": ([20001200], 1, "VERIFY mmHg"), "SaO2": ([20000800], 1, ""),
    "AST": ([24000330], 1, ""), "BUN": ([20004100], 2.8, "urea mmol/L to BUN mg/dL"),
    "Alkalinephos": ([20002700], 1, ""), "Calcium": ([20005100], 4.008, "mmol/L to mg/dL"),
    "Chloride": ([24000439, 24000521], 1, ""),
    "Creatinine": ([20000600], 0.011312, "umol/L to mg/dL"),
    "Bilirubin_direct": ([24000560], 0.058467, "umol/L to mg/dL"),
    "Glucose": ([20005110, 24000523, 24000585], 18.016, "mmol/L to mg/dL"),
    "Lactate": ([24000524], 1, ""), "Magnesium": ([24000230], 2.431, "mmol/L to mg/dL"),
    "Phosphate": ([20002500], 3.097521, "mmol/L to mg/dL"),
    "Potassium": ([20000500, 24000520, 24000833, 24000867], 1, ""),
    "Bilirubin_total": ([20004300], 0.058467, "umol/L to mg/dL"),
    "TroponinI": ([], 1, "not in HiRID (troponin T only): left missing"),
    "Hct": ([], 1, "no HiRID source in ricu: left missing"),
    "Hgb": ([24000548, 24000836, 20000900], 1, "VERIFY unit (g/dL or g/L)"),
    "PTT": ([20004410], 1, ""), "WBC": ([20000700], 1, ""),
    "Fibrinogen": ([24000536], 100, "g/L to mg/dL"), "Platelets": ([20000110], 1, ""),
}
assert list(VARIABLES) == VITALS + LABS
SOFA_VARS = {"PaO2": ([20000200], 1), "GCS_eye": ([10000300], 1), "GCS_motor": ([10000200], 1),
             "GCS_verbal": ([10000100], 1), "Vent": ([15001552], 1)}  # Vent values 1-2 = invasive: VERIFY
NOREPI_EPI = [1000462, 1000656, 1000657, 1000658, 71, 1000649, 1000650, 1000655, 1000750]
DOBUTAMINE = [426]
ANTIBIOTICS = [
    163, 176, 181, 186, 189, 300, 326, 331, 351, 405, 1000234, 1000272, 1000273, 1000274,
    1000284, 1000299, 1000300, 1000302, 1000304, 1000305, 1000306, 1000315, 1000317, 1000318,
    1000320, 1000321, 1000322, 1000335, 1000348, 1000352, 1000363, 1000365, 1000390, 1000407,
    1000408, 1000424, 1000425, 1000426, 1000437, 1000483, 1000507, 1000508, 1000518, 1000519,
    1000549, 1000601, 1000648, 1000666, 1000670, 1000671, 1000760, 1000781, 1000791, 1000797,
    1000812, 1000825, 1000829, 1000830, 1000837, 1000838, 1000854, 1000855, 1000893, 1000894,
    1001005, 1001068, 1001075, 1001079, 1001084, 1001086, 1001095, 1001096, 1001097, 1001098,
    1001168, 1001169, 1001170, 1001171, 1001173, 1001193, 1001198]
assert len(ANTIBIOTICS) == 81


def check_location(root: Path = ROOT) -> None:
    if "onedrive" in str(Path(root).resolve()).lower():
        raise RuntimeError("HiRID must not be stored in a synced folder such as OneDrive.")


def _read(pattern: str, columns=None) -> pd.DataFrame:
    """Read every parquet (or csv) file under ROOT whose path matches the glob pattern."""
    files = sorted(ROOT.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no file matches {ROOT / pattern}")
    read = lambda f: (pd.read_parquet(f, columns=columns) if f.suffix == ".parquet"
                      else pd.read_csv(f, usecols=columns))
    return pd.concat([read(f) for f in files], ignore_index=True)


def load_raw():
    """General, observation and pharma tables. Folder names are matched loosely on purpose."""
    check_location()
    general = _read("**/general_table*.*sv") if list(ROOT.glob("**/general_table*.*sv")) \
        else _read("**/general_table*.parquet")
    obs = _read("**/observation_tables/**/*.parquet",
                ["patientid", "datetime", "status", "value", "variableid"])
    drugs = _read("**/pharma_records/**/*.parquet",
                  ["patientid", "pharmaid", "givenat", "givendose", "recordstatus"])
    return general, obs, drugs


def hour_index(times: pd.Series, admission: pd.Series) -> pd.Series:
    """Hour since ICU admission, starting at 1 like ICULOS (hour 1 = first 60 minutes)."""
    return ((pd.to_datetime(times) - pd.to_datetime(admission)).dt.total_seconds() // 3600 + 1)


def hourly_values(obs: pd.DataFrame, general: pd.DataFrame) -> pd.DataFrame:
    """One row per (patient, hour, variable): median for vital signs, last value otherwise."""
    obs = obs[(obs.status.fillna(0).astype(int) & INVALID_OBS) == 0].dropna(subset=["value"])
    ids = {i: (c, f) for c, (lst, f, _) in VARIABLES.items() for i in lst}
    ids |= {i: (c, f) for c, (lst, f) in SOFA_VARS.items() for i in lst}
    obs = obs[obs.variableid.isin(ids)].copy()
    obs["column"] = obs.variableid.map(lambda i: ids[i][0])
    obs["value"] = obs.value * obs.variableid.map(lambda i: ids[i][1])
    adm = obs.patientid.map(general.set_index("patientid").admissiontime)
    obs["ICULOS"] = hour_index(obs.datetime, adm)
    obs = obs[(obs.ICULOS >= 1) & (obs.ICULOS <= MAX_HOURS)].sort_values("datetime")
    keys = ["patientid", "ICULOS", "column"]
    vit = obs[obs.column.isin(VITALS)].groupby(keys).value.median()
    other = obs[~obs.column.isin(VITALS)].groupby(keys).value.last()
    return pd.concat([vit, other]).unstack("column")


def drug_hours(drugs: pd.DataFrame, general: pd.DataFrame, ids: list[int]) -> pd.DataFrame:
    d = drugs[drugs.pharmaid.isin(ids) & ((drugs.recordstatus.fillna(0).astype(int) & INVALID_DRUG) == 0)]
    d = d[d.givendose.fillna(1) > 0]
    adm = d.patientid.map(general.set_index("patientid").admissiontime)
    return d.assign(ICULOS=hour_index(d.givenat, adm), t=pd.to_datetime(d.givenat))


def sofa(h: pd.DataFrame) -> pd.Series:
    """Approximate hourly SOFA from values carried forward up to 24 h (missing = 0 points).
    Approximations: no urine output in the renal score; vasopressors scored 3 whenever
    norepinephrine or epinephrine is given (dose not graded), dobutamine 2."""
    v = h.groupby(level=0).ffill(limit=24)
    pf = v.PaO2 / v.FiO2.clip(lower=0.21)
    vent = v.Vent.isin([1, 2])
    resp = np.select([(pf < 100) & vent, (pf < 200) & vent, pf < 300, pf < 400], [4, 3, 2, 1], 0)
    resp = np.where(pf.isna(), 0, np.minimum(resp, np.where(vent, 4, 2)))
    coag = np.select([v.Platelets < 20, v.Platelets < 50, v.Platelets < 100, v.Platelets < 150], [4, 3, 2, 1], 0)
    liver = np.select([v.Bilirubin_total >= 12, v.Bilirubin_total >= 6, v.Bilirubin_total >= 2,
                       v.Bilirubin_total >= 1.2], [4, 3, 2, 1], 0)
    cardio = np.select([h.vaso_strong.fillna(0) > 0, h.dobutamine.fillna(0) > 0, v.MAP < 70], [3, 2, 1], 0)
    gcs = v.GCS_eye + v.GCS_motor + v.GCS_verbal
    cns = np.select([gcs < 6, gcs < 10, gcs < 13, gcs < 15], [4, 3, 2, 1], 0)
    renal = np.select([v.Creatinine >= 5, v.Creatinine >= 3.5, v.Creatinine >= 2, v.Creatinine >= 1.2], [4, 3, 2, 1], 0)
    return pd.Series(resp + coag + liver + cardio + cns + renal, index=h.index)


def suspicion_hour(abx: pd.DataFrame, window_h: int = 24, min_doses: int = 2) -> pd.Series:
    """First antibiotic dose followed by at least min_doses - 1 further doses within window_h."""
    out = {}
    for pid, g in abx.sort_values("t").groupby("patientid"):
        t = g.t.drop_duplicates().to_numpy()
        hours = g.drop_duplicates("t").ICULOS.to_numpy()
        for k in range(len(t)):
            n = np.sum((t > t[k]) & (t <= t[k] + np.timedelta64(window_h, "h")))
            if n + 1 >= min_doses:
                out[pid] = hours[k]
                break
    return pd.Series(out, dtype=float)


def onset_hour(score: pd.Series, si: pd.Series, before: int = 24, after: int = 12) -> pd.Series:
    """Earlier of SI and the first SOFA rise of >= 2 within [SI - before, SI + after]."""
    out = {}
    for pid, t_si in si.items():
        if pid not in score.index.get_level_values(0):
            continue
        s = score.loc[pid]
        w = s[(s.index >= t_si - before) & (s.index <= t_si + after)]
        rise = w - w.cummin()
        hit = rise.index[rise >= 2]
        if len(hit):
            out[pid] = min(t_si, hit[0])
    return pd.Series(out, dtype=float)


def build(general, obs, drugs) -> pd.DataFrame:
    """Hourly table in the Challenge format, with patient = 'hirid_<patientid>'."""
    h = hourly_values(obs, general)
    for name, ids in (("vaso_strong", NOREPI_EPI), ("dobutamine", DOBUTAMINE)):
        d = drug_hours(drugs, general, ids)
        h[name] = d.groupby(["patientid", "ICULOS"]).size().reindex(h.index)
    # complete hourly grid from hour 1 to the last observed hour of each patient
    last = h.reset_index().groupby("patientid").ICULOS.max().astype(int)
    grid = pd.MultiIndex.from_tuples([(p, t) for p, n in last.items() for t in range(1, n + 1)],
                                     names=["patientid", "ICULOS"])
    h = h.reindex(grid)
    for c in list(VARIABLES) + list(SOFA_VARS) + ["vaso_strong", "dobutamine"]:
        if c not in h:
            h[c] = np.nan
    abx = drug_hours(drugs, general, ANTIBIOTICS)
    onset = onset_hour(sofa(h), suspicion_hour(abx[(abx.ICULOS >= 1) & (abx.ICULOS <= MAX_HOURS)]))
    h = h.reset_index()
    h["onset"] = h.patientid.map(onset)
    h = h[h.onset.isna() | (h.ICULOS <= h.onset + AFTER_ONSET)]
    h["SepsisLabel"] = (h.ICULOS >= h.onset - SHIFT).astype(int)
    g = general.set_index("patientid")
    h["Age"] = h.patientid.map(g.age)
    h["Gender"] = h.patientid.map(g.sex.map({"M": 1, "F": 0}))  # Challenge: male = 1
    for c in ("Unit1", "Unit2", "HospAdmTime"):
        h[c] = np.nan  # not used by the models
    h["patient"] = "hirid_" + h.patientid.astype(str)
    h["hospital"] = "HiRID"
    return h[["patient", "hospital"] + COLUMNS].reset_index(drop=True)


def build_table() -> pd.DataFrame:
    df = build(*load_raw())
    df.to_parquet(ROOT / "hourly.parquet", index=False)
    return df
