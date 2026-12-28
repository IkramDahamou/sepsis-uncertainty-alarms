"""Step 5a: describe hospital A (Beth Israel Deaconess) and compare it with Emory training data.

usage: python experiments/step5_bidmc_check.py
Descriptive only: no model is loaded and no performance is computed.
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from challenge2019 import LABS, VITALS, load_external, load_table, patient_table  # noqa: E402

split = pd.read_csv(HERE / "data/splits_seed2026.csv", index_col="patient").split
e = load_table()
e = e[e.patient.map(split) == "train"]          # Emory training patients only
a = load_external()


def describe(df):
    p = patient_table(df)
    first = df.groupby("patient")[["Age", "Gender"]].first()
    return {"patients": len(p), "septic_patients": int(p.sepsis.sum()),
            "septic_pct": round(100 * p.sepsis.mean(), 2), "onset_censored": int(p.onset_censored.sum()),
            "patient_hours": len(df), "positive_hours_pct": round(100 * df.SepsisLabel.mean(), 2),
            "median_hours": float(p.hours.median()), "median_age": float(first.Age.median()),
            "men_pct": round(100 * first.Gender.mean(), 1),
            "missing_vitals_pct": round(100 * float(df[VITALS].isna().mean().mean()), 1),
            "missing_labs_pct": round(100 * float(df[LABS].isna().mean().mean()), 1)}


out = {"BIDMC": describe(a), "Emory_train": describe(e)}
print(json.dumps(out, indent=1))
(HERE / "experiments/results/step5_bidmc_cohort.json").write_text(json.dumps(out, indent=1))

rows = []
for c in VITALS + LABS:
    x, z = a[c].dropna(), e[c].dropna()
    r = {"variable": c, "bidmc_present_%": 100 * a[c].notna().mean(), "emory_present_%": 100 * e[c].notna().mean()}
    for name, v in (("bidmc", x), ("emory", z)):
        r |= {f"{name}_median": v.median(), f"{name}_p5": v.quantile(.05), f"{name}_p95": v.quantile(.95)}
    ratio = r["bidmc_median"] / r["emory_median"] if r["emory_median"] else float("nan")
    r["flag"] = "MISSING" if not len(x) or not len(z) else "" if 0.5 <= abs(ratio) <= 2 else "CHECK"
    rows.append(r)
t = pd.DataFrame(rows)
pd.set_option("display.width", 220, "display.max_columns", None)
print(t.round(2).to_string(index=False))
t.to_csv(HERE / "experiments/results/step5_bidmc_harmonisation.csv", index=False)
