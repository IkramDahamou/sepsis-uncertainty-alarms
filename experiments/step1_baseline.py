"""Step 1: simple baselines on Emory. The test split is never loaded here.

Fit on train, choose the configuration on val, set thresholds on calib, report on val.
Because val also chose the configuration, val scores are slightly optimistic.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from challenge2019 import ROOT, load_table  # noqa: E402
from features import columns, make_features  # noqa: E402
from metrics import (alarm_metrics, discrimination, silence, threshold_for_burden,  # noqa: E402
                     utility)

t0 = time.time()
split = pd.read_csv(HERE / "data/splits_seed2026.csv", index_col="patient").split
df = load_table()
df["split"] = df.patient.map(split)
df = df[df.split != "test"].reset_index(drop=True)
X = make_features(df)
part = {s: df.split == s for s in ("train", "val", "calib")}
y = df.SepsisLabel
D = {s: df[k] for s, k in part.items()}
print(f"{X.shape[1]} features, {time.time() - t0:.0f} s", flush=True)


def boost(cols, leaves=(15,), lr=0.05, max_iter=400):
    """Best (AUROC on val) over leaves and number of trees."""
    best = (-1, None)
    for n in leaves:
        m = HistGradientBoostingClassifier(learning_rate=lr, max_iter=max_iter, max_leaf_nodes=n,
                                           min_samples_leaf=200, l2_regularization=1.0,
                                           max_features=0.5, early_stopping=False, random_state=0)
        m.fit(X.loc[part["train"], cols], y[part["train"]])
        for i, p in enumerate(m.staged_predict_proba(X.loc[part["val"], cols]), 1):
            if i % 25 == 0:
                a = roc_auc_score(y[part["val"]], p[:, 1])
                if a > best[0]:
                    best = (a, {"leaves": n, "trees": i})
    cfg = best[1]
    m = HistGradientBoostingClassifier(learning_rate=lr, max_iter=cfg["trees"],
                                       max_leaf_nodes=cfg["leaves"], min_samples_leaf=200,
                                       l2_regularization=1.0, max_features=0.5,
                                       early_stopping=False, random_state=0)
    return m.fit(X.loc[part["train"], cols], y[part["train"]]), cfg


def report(name, model, cols, cfg=None):
    p = {s: model.predict_proba(X.loc[part[s], cols])[:, 1] for s in ("train", "calib", "val")}
    r = {"config": cfg, "n_features": len(cols),
         "train_auroc": roc_auc_score(y[part["train"]], p["train"]),
         **discrimination(D["val"], p["val"]),
         "mean_predicted": p["val"].mean(), "prevalence": y[part["val"]].mean(), "alarms": {}}
    pid = D["val"].patient.to_numpy()
    for target in (0.5, 1.0, 2.0):
        for mute in (0, 6):
            t = threshold_for_burden(D["calib"], p["calib"], target, mute)
            a = p["val"] >= t
            r["alarms"][f"target{target}_mute{mute}"] = {
                "threshold": t, **alarm_metrics(D["val"], silence(a, pid, mute) if mute else a)}
    grid = np.quantile(p["calib"], np.linspace(0.6, 0.999, 60))
    t = grid[np.argmax([utility(D["calib"], p["calib"] >= g) for g in grid])]
    r["utility"] = utility(D["val"], p["val"] >= t)
    a = r["alarms"]["target1.0_mute0"]
    print(f"{name:22s} AUROC {r['auroc']:.3f} {np.round(r['auroc_ci'], 3)} (train {r['train_auroc']:.3f}) "
          f"AUPRC {r['auprc']:.3f} {np.round(r['auprc_ci'], 3)} U {r['utility']:.3f} | sens "
          f"{a['patient_sensitivity']:.3f} FA/24h {a['false_alarms_per_24h']:.2f} "
          f"PPV {a['alarm_ppv']:.3f} lead {a['median_lead_hours']:.0f} | {cfg} {time.time() - t0:.0f} s", flush=True)
    return r, p


out = {}
lr = lambda: make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                           StandardScaler(), LogisticRegression(C=0.01, max_iter=300))
allc = columns(X)
out["time_only"], _ = report("time_only", lr().fit(X.loc[part["train"], ["ICULOS"]], y[part["train"]]), ["ICULOS"])
out["logistic"], _ = report("logistic", lr().fit(X.loc[part["train"], allc], y[part["train"]]), allc)
model, cfg = boost(allc, leaves=(7, 15, 31))
out["boosting"], p = report("boosting", model, allc, cfg)
for name, kw in {"boosting_no_pattern": {"pattern": False}, "boosting_no_time": {"time": False},
                 "boosting_values_only": {"pattern": False, "time": False}}.items():
    cols = columns(X, **kw)
    m2, c2 = boost(cols, leaves=(cfg["leaves"],))
    out[name], _ = report(name, m2, cols, c2)

(HERE / "experiments/results/step1_baseline.json").write_text(json.dumps(out, indent=1, default=float))
(ROOT / "models").mkdir(exist_ok=True)
joblib.dump({"model": model, "columns": allc}, ROOT / "models/step1_boosting.joblib")
pd.concat([D[s][["patient", "ICULOS", "SepsisLabel", "split"]].assign(p=p[s]) for s in ("calib", "val")]
          ).to_parquet(ROOT / "models/step1_predictions.parquet", index=False)
