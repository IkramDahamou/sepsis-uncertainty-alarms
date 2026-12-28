"""Error detection within each decision: among alarm hours (false vs true alarm) and among
silent hours (missed vs correct). Avoids the confounding of the pooled AUROC, where most
errors are alarms and any score that rises with p looks good. Val split only."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE / "src"))
from challenge2019 import ROOT
from policies import Alarms
stem = f"lstm_u{sys.argv[1]}_d{sys.argv[2]}"
EV = sys.argv[3] if len(sys.argv) > 3 else "val"
pred_dir = lambda ev: __import__("hirid").ROOT / "predictions" if ev == "hirid" else ROOT / "models"
runs = {s: pd.read_parquet(ROOT / f"models/{stem}_s{s}.parquet") for s in range(1, 11)}
if EV != "val":  # "test" (step3), "bidmc" (step5) or "hirid" (step4): calib rows from Emory, evaluation rows appended
    runs = {s: pd.concat([r, pd.read_parquet(pred_dir(EV) / f"{stem}_s{s}_{EV}.parquet")], ignore_index=True)
            for s, r in runs.items()}
info = runs[1][["patient", "ICULOS", "SepsisLabel", "split"]]
cal, val = (info.split == "calib").to_numpy(), (info.split == EV).to_numpy()
Ac = Alarms(info[cal].reset_index(drop=True)); y = info.SepsisLabel.to_numpy()[val]
models = {f"mc{s}": (r.p_mc.to_numpy(float), r.sd_mc.to_numpy(float)) for s, r in runs.items()}
for i, g in enumerate((range(1, 6), range(6, 11))):
    q = np.stack([runs[s].p_det.to_numpy(float) for s in g]); models[f"ens{i+1}"] = (q.mean(0), q.std(0, ddof=1))
rows = []
for name, (p, sd) in models.items():
    t = Ac.threshold(p[cal], 1.0); pv, sv = p[val], sd[val]; on = pv >= t
    r = {"model": name, "alarm_hours": int(on.sum()), "false_share": float((y[on] == 0).mean()),
         "missed_hours": int((~on & (y == 1)).sum())}
    for part, mask, wrong in (("alarm", on, y == 0), ("silent", ~on, y == 1)):
        w = wrong[mask]
        r[f"{part}_sd"] = roc_auc_score(w, sv[mask])
        r[f"{part}_margin"] = roc_auc_score(w, -np.abs(pv[mask] - t))
    rows.append(r)
d = pd.DataFrame(rows); print(d.round(3).to_string(index=False))
for k in ("mc", "ens"):
    s = d[d.model.str.startswith(k)]
    print(k, {c: [round(s[c].mean(), 3), round(s[c].std(ddof=1), 3)] for c in s.columns[4:]},
          "sd>margin alarm", f"{(s.alarm_sd > s.alarm_margin).sum()}/{len(s)}",
          "silent", f"{(s.silent_sd > s.silent_margin).sum()}/{len(s)}")
(HERE / f"experiments/results/step2_errors_stratified{'' if EV == 'val' else '_' + EV}.json").write_text(d.to_json(orient="records", indent=1))
