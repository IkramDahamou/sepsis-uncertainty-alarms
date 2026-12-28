"""Gradient boosting on the internal test split (step 3), hospital A (step 5) or HiRID (step 4), threshold from Emory calib.

usage: step3_test_boosting.py [test|bidmc|hirid]
"""
import json, sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE / "src"))
from challenge2019 import ROOT
from metrics import alarm_metrics, discrimination, silence, threshold_for_burden
c = pd.read_parquet(ROOT / "models/step1_predictions.parquet"); c = c[c.split == "calib"]
EV = sys.argv[1] if len(sys.argv) > 1 else "test"
t = pd.read_parquet((__import__("hirid").ROOT / "predictions" if EV == "hirid" else ROOT / "models") / f"step1_predictions_{EV}.parquet")
out = discrimination(t, t.p.to_numpy())
for mute in (0, 6):
    thr = threshold_for_burden(c, c.p.to_numpy(), 1.0, mute)
    a = t.p.to_numpy() >= thr
    out[f"target1.0_mute{mute}"] = {"threshold": thr, **alarm_metrics(t, silence(a, t.patient.to_numpy(), mute) if mute else a)}
print(json.dumps(out, indent=1, default=float))
(HERE / f"experiments/results/step3_{EV}_boosting.json").write_text(json.dumps(out, indent=1, default=float))
