"""Step 4a: build the HiRID hourly table and check the harmonisation with Emory.

usage: python experiments/step4_hirid_check.py
Run it yourself, locally. It prints AGGREGATES ONLY (no patient-level rows), which are
the only HiRID outputs that may be shared, including with an AI assistant.
Stop and fix the mapping if any variable is flagged: the frozen Emory models must not
be evaluated on HiRID before every flag is explained.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import hirid  # noqa: E402
from challenge2019 import LABS, VITALS, load_table, patient_table  # noqa: E402

out = hirid.ROOT / "hourly.parquet"
h = pd.read_parquet(out) if out.exists() else hirid.build_table()
split = pd.read_csv(HERE / "data/splits_seed2026.csv", index_col="patient").split
e = load_table()
e = e[e.patient.map(split) == "train"]          # Emory training patients only

p = patient_table(h)
print(f"HiRID: {len(p)} patients, {p.sepsis.sum()} with sepsis ({100 * p.sepsis.mean():.1f}%), "
      f"{int(p.onset_censored.sum())} positive from the first hour, {len(h)} patient-hours, "
      f"median {p.hours.median():.0f} h; Emory train: 5.7% sepsis, median 38 h")

rows = []
for c in VITALS + LABS:
    a, b = h[c].dropna(), e[c].dropna()
    r = {"variable": c, "hirid_present_%": 100 * h[c].notna().mean(), "emory_present_%": 100 * e[c].notna().mean(),
         "hirid_median": a.median() if len(a) else np.nan, "emory_median": b.median(),
         "hirid_p5": a.quantile(.05) if len(a) else np.nan, "hirid_p95": a.quantile(.95) if len(a) else np.nan,
         "emory_p5": b.quantile(.05), "emory_p95": b.quantile(.95)}
    ratio = r["hirid_median"] / r["emory_median"] if r["emory_median"] else np.nan
    r["flag"] = ("MISSING" if not len(a) else "UNIT?" if not 0.5 <= abs(ratio) <= 2 else "")
    r["note"] = hirid.VARIABLES[c][2]
    rows.append(r)
t = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(t.round(2).to_string(index=False))
print("\nFlagged:", ", ".join(t.variable[t.flag != ""] + " (" + t.flag[t.flag != ""] + ")") or "none")
t.to_csv(HERE / "experiments/results/step4_hirid_harmonisation.csv", index=False)
