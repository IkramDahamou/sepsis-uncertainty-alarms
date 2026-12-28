"""Step 2: does uncertainty improve alarms or error detection? (Emory, val split)

usage: step2_evaluate.py UNITS DROPOUT [val|test|bidmc|hirid] [nocensor]   seeds 1-10; default val. "test" = the single
final evaluation on the internal test split (step3_predict_test.py), same calib thresholds and alphas.
"nocensor": sensitivity analysis without evaluation patients positive from their first hour.
MC Dropout: 10 models. Deep ensembles: seeds 1-5 and 6-10 (two independent ensembles).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from challenge2019 import ROOT  # noqa: E402
from metrics import utility  # noqa: E402
from policies import Alarms, error_detection, tune  # noqa: E402

TARGET = 1.0
RULES = {"simple": {}, "persist2": {"persist": 2}, "mute6": {"mute": 6}}
stem = f"lstm_u{sys.argv[1]}_d{sys.argv[2]}"
EV = sys.argv[3] if len(sys.argv) > 3 else "val"
pred_dir = lambda ev: __import__("hirid").ROOT / "predictions" if ev == "hirid" else ROOT / "models"
runs = {s: pd.read_parquet(ROOT / f"models/{stem}_s{s}.parquet") for s in range(1, 11)}
if EV != "val":  # "test" (step3), "bidmc" (step5) or "hirid" (step4): calib rows from Emory, evaluation rows appended
    runs = {s: pd.concat([r, pd.read_parquet(pred_dir(EV) / f"{stem}_s{s}_{EV}.parquet")], ignore_index=True)
            for s, r in runs.items()}
NOCENSOR = "nocensor" in sys.argv[4:]
if NOCENSOR:  # calibration rows are untouched, so thresholds and alphas do not change
    first = runs[1][runs[1].split == EV].groupby("patient").SepsisLabel.first()
    drop = first.index[first == 1]
    print(f"sensitivity analysis: {len(drop)} {EV} patients positive from the first hour removed")
    runs = {s: r[~((r.split == EV) & r.patient.isin(drop))].reset_index(drop=True) for s, r in runs.items()}
info = runs[1][["patient", "ICULOS", "SepsisLabel", "split"]]
assert all(r[info.columns].equals(info) for r in runs.values())
D = {s: info[info.split == s].reset_index(drop=True) for s in ("calib", EV)}
A = {s: Alarms(d) for s, d in D.items()}
part = {s: (info.split == s).to_numpy() for s in D}

methods = {"mc_dropout": [(r.p_mc.to_numpy(float), r.sd_mc.to_numpy(float)) for r in runs.values()]}
det = {s: r.p_det.to_numpy(float) for s, r in runs.items()}
methods["ensemble"] = []
for g in (range(1, 6), range(6, 11)):
    q = np.stack([det[s] for s in g])
    methods["ensemble"].append((q.mean(0), q.std(0, ddof=1)))

rng = np.random.default_rng(0)
V = A[EV]
nv = len(V.ids)
W = np.stack([np.bincount(rng.integers(0, nv, nv), minlength=nv) for _ in range(2000)])


def boot(values, denom):
    """Point estimate and patient-bootstrap CI of sum(values)/sum(denom), averaged over models."""
    b = ((W @ values.T) / (W @ denom)[:, None]).mean(1)
    return [float((values.sum(1) / denom.sum()).mean()), *map(float, np.percentile(b, [2.5, 97.5]))]


y = D[EV].SepsisLabel.to_numpy()
desc = lambda v: [float(np.mean(v)), float(np.std(v, ddof=1))]
out = {"discrimination": {
    "single_det": {"auroc": desc([roc_auc_score(y, p[part[EV]]) for p in det.values()]),
                   "auprc": desc([average_precision_score(y, p[part[EV]]) for p in det.values()])}}}
for m, models in methods.items():
    out["discrimination"][m] = {
        "auroc": desc([roc_auc_score(y, p[part[EV]]) for p, _ in models]),
        "auprc": desc([average_precision_score(y, p[part[EV]]) for p, _ in models])}
    out[m] = {}
    err = []
    for rule, kw in RULES.items():
        H, F, alphas, H_same, burden = {0: [], 1: []}, {0: [], 1: []}, [], [], {0: [], 1: []}
        for p, sd in models:
            pc, sc, pv, sv = p[part["calib"]], sd[part["calib"]], p[part[EV]], sd[part[EV]]
            t0 = A["calib"].threshold(pc, TARGET, **kw)
            alpha, t1 = tune(A["calib"], pc, sc, TARGET, **kw)
            alphas.append(float(alpha))
            for k, (score, t) in enumerate([(pv, t0), (pv + alpha * sv, t1)]):
                hit, false = V.per_patient(V.apply(score, t, **kw))
                H[k].append(hit)
                F[k].append(false)
            # Sensitivity analysis: burden matched exactly on val, alpha still from calib
            same = [V.per_patient(V.apply(s, V.threshold(s, TARGET, **kw), **kw))[0] for s in (pv, pv + alpha * sv)]
            H_same.append(same[1].astype(float) - same[0])
            if rule == "simple":
                err.append({**error_detection(y, pv, sv, t0), "utility_p": utility(D[EV], pv >= t0)})
        H, F = {k: np.array(v, float) for k, v in H.items()}, {k: np.array(v, float) for k, v in F.items()}
        s, h = V.septic.astype(float), V.hours / 24
        out[m][rule] = {"alphas": alphas, "sens_p": boot(H[0] * s, s), "sens_p_sd": boot(H[1] * s, s),
                        "sens_diff": boot((H[1] - H[0]) * s, s), "burden_p": boot(F[0], h),
                        "burden_p_sd": boot(F[1], h), "burden_diff": boot(F[1] - F[0], h),
                        "sens_diff_matched": boot(np.array(H_same) * s, s)}
        r = out[m][rule]
        print(m, rule, "alpha", alphas, *[f"\n   {k}: " + " ".join(f"{x:.3f}" for x in v)
                                          for k, v in r.items() if k != "alphas"])
    e = pd.DataFrame(err)
    out[m]["error_detection"] = {c: desc(e[c]) for c in e}
    out[m]["error_detection"]["sd_beats_margin"] = f"{int((e.sd > e.margin).sum())}/{len(e)}"
    print(m, "errors", out[m]["error_detection"])
print(json.dumps(out["discrimination"], indent=1))
(HERE / f"experiments/results/step2_evaluate{'' if EV == 'val' else '_' + EV}{'_nocensor' if NOCENSOR else ''}.json").write_text(json.dumps(out, indent=1))
