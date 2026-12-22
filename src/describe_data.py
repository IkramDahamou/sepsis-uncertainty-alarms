"""Build the table and the frozen split, and write the cohort description."""
import json
from pathlib import Path

from challenge2019 import LABS, VITALS, assign_splits, load_table, patient_table

HERE = Path(__file__).resolve().parents[1]
df = load_table()
p = patient_table(df)
p["split"] = assign_splits(p)
p[["hospital", "sepsis", "split"]].to_csv(HERE / "data" / "splits_seed2026.csv")


def describe(q):
    rows = df[df.patient.isin(q.index)]
    return {"patients": len(q), "septic_patients": int(q.sepsis.sum()),
            "septic_pct": round(100 * q.sepsis.mean(), 2),
            "onset_censored": int(q.onset_censored.sum()), "patient_hours": len(rows),
            "positive_hours_pct": round(100 * rows.SepsisLabel.mean(), 2),
            "median_hours": float(q.hours.median()),
            "missing_vitals_pct": round(100 * float(rows[VITALS].isna().mean().mean()), 1),
            "missing_labs_pct": round(100 * float(rows[LABS].isna().mean().mean()), 1)}


out = {"hospital": {h: describe(q) for h, q in p.groupby("hospital")},
       "split": {s: describe(q) for s, q in p.groupby("split")}}
(HERE / "experiments/results/cohort.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
