"""Step 5c (post hoc, descriptive): equal-burden comparison in hospital A, model by model.

Same alphas (Emory calibration) and same matching (1 false alarm per 24 patient-hours on the
evaluation data) as "sens_diff_matched" in step2_evaluate.py. No new tuning.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from challenge2019 import ROOT  # noqa: E402
from policies import Alarms  # noqa: E402

RULES = {"simple": {}, "persist2": {"persist": 2}, "mute6": {"mute": 6}}
main = json.loads((HERE / "experiments/results/step2_evaluate_bidmc.json").read_text())
runs = [pd.read_parquet(ROOT / f"models/lstm_u128_d0.3_s{s}_bidmc.parquet") for s in range(1, 11)]
V = Alarms(runs[0])
models = {"mc_dropout": [(r.p_mc.to_numpy(float), r.sd_mc.to_numpy(float)) for r in runs], "ensemble": []}
for g in (slice(0, 5), slice(5, 10)):
    q = np.stack([r.p_det.to_numpy(float) for r in runs[g]])
    models["ensemble"].append((q.mean(0), q.std(0, ddof=1)))


def sens(score, kw):
    return float(V.summary(V.apply(score, V.threshold(score, 1.0, **kw), **kw))[0])


def one(m, rule, i):
    p, sd = models[m][i]
    a = main[m][rule]["alphas"][i]
    s0 = sens(p, RULES[rule])
    return {"method": m, "rule": rule, "model": i + 1, "alpha": a, "sens_p": s0,
            "diff": sens(p + a * sd, RULES[rule]) - s0 if a else 0.0}


rows = Parallel(n_jobs=6, prefer="threads")(delayed(one)(m, r, i) for m in models for r in RULES
                                           for i in range(len(models[m])))
d = pd.DataFrame(rows)
print(d.round(4).to_string(index=False))
s = d.groupby(["method", "rule"], sort=False).agg(sens_p=("sens_p", "mean"), diff=("diff", "mean"),
                                                  lo=("diff", "min"), hi=("diff", "max"))
print(s.round(4))
for (m, r), row in s.iterrows():                 # must reproduce the planned analysis
    assert abs(row["diff"] - main[m][r]["sens_diff_matched"][0]) < 1e-9, (m, r)
(HERE / "experiments/results/step5_bidmc_matched_detail.json").write_text(d.to_json(orient="records", indent=1))
