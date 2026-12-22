"""Calibration and subgroup analyses on the Emory internal test split (added after the final test, post hoc).

usage: python experiments/step3_calibration_subgroups.py
Nothing is re-fitted or re-tuned: same predictions, calibration-set thresholds and alphas as step2_evaluate.py.
Calibration: hourly predictions, calibration-in-the-large (intercept with logit offset), slope, Brier score,
observed/expected ratio. Subgroups: sex and age (<65, >=65), fixed before looking at subgroup results.
Writes experiments/results/step3_calibration_subgroups.json and article/figures/fig5_calibration.{pdf,png}.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from challenge2019 import ROOT, load_table  # noqa: E402
from policies import Alarms, tune  # noqa: E402

TARGET, NB = 1.0, 1000
stem = "lstm_u128_d0.3"
runs = {s: pd.concat([pd.read_parquet(ROOT / f"models/{stem}_s{s}.parquet"),
                      pd.read_parquet(ROOT / f"models/{stem}_s{s}_test.parquet")], ignore_index=True)
        for s in range(1, 11)}
info = runs[1][["patient", "ICULOS", "SepsisLabel", "split"]]
cal, tst = (info.split == "calib").to_numpy(), (info.split == "test").to_numpy()
Dc, Dt = info[cal].reset_index(drop=True), info[tst].reset_index(drop=True)
Ac, At = Alarms(Dc), Alarms(Dt)
y = Dt.SepsisLabel.to_numpy()

gb = pd.concat([pd.read_parquet(ROOT / "models/step1_predictions.parquet"),
                pd.read_parquet(ROOT / "models/step1_predictions_test.parquet")], ignore_index=True)
gbc, gbt = gb[gb.split == "calib"].reset_index(drop=True), gb[gb.split == "test"].reset_index(drop=True)
assert gbc[["patient", "ICULOS"]].equals(Dc[["patient", "ICULOS"]])
assert gbt[["patient", "ICULOS"]].equals(Dt[["patient", "ICULOS"]])

models = {"gradient_boosting": [(np.r_[gbc.p.to_numpy(float), gbt.p.to_numpy(float)], None)],
          "mc_dropout": [], "ensemble": []}
# arrays below are indexed on cal|tst rows only, calib first then test (same order as info)
idx = np.r_[np.flatnonzero(cal), np.flatnonzero(tst)]
nc = cal.sum()
for r in runs.values():
    models["mc_dropout"].append((r.p_mc.to_numpy(float)[idx], r.sd_mc.to_numpy(float)[idx]))
for g in (range(1, 6), range(6, 11)):
    q = np.stack([runs[s].p_det.to_numpy(float)[idx] for s in g])
    models["ensemble"].append((q.mean(0), q.std(0, ddof=1)))


# ---------------------------------------------------------------- calibration
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def logistic_fit(X, yy, offset):
    """Newton-Raphson for logistic regression with an offset; returns coefficients."""
    b = np.zeros(X.shape[1])
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(X @ b + offset)))
        g = X.T @ (yy - mu)
        H = (X * (mu * (1 - mu))[:, None]).T @ X
        step = np.linalg.solve(H, g)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def calibration(p, yy):
    lp = logit(p)
    one = np.ones((len(p), 1))
    intercept = logistic_fit(one, yy, lp)[0]
    slope = logistic_fit(np.c_[one, lp], yy, np.zeros(len(p)))[1]
    return {"intercept": float(intercept), "slope": float(slope), "brier": float(np.mean((p - yy) ** 2)),
            "oe_ratio": float(yy.mean() / p.mean()), "mean_pred": float(p.mean()), "observed": float(yy.mean())}


rng = np.random.default_rng(0)
pat = At.code
n_pat = len(At.ids)
rows_of = [np.flatnonzero(pat == i) for i in range(n_pat)]


def boot_rows():
    take = rng.integers(0, n_pat, n_pat)
    return np.concatenate([rows_of[i] for i in take])


out = {"note": "post hoc, internal test split; thresholds and alphas from the calibration set", "calibration": {}}
for m, lst in models.items():
    per = [calibration(p[nc:], y) for p, _ in lst]
    out["calibration"][m] = {k: [float(np.mean([d[k] for d in per])), float(np.std([d[k] for d in per], ddof=1))
                                 if len(per) > 1 else 0.0] for k in per[0]}
    # patient bootstrap CI of the model-averaged intercept and slope
    bs = []
    for _ in range(200):
        rr = boot_rows()
        bs.append([np.mean([calibration(p[nc:][rr], y[rr])[k] for p, _ in lst]) for k in ("intercept", "slope")])
    bs = np.array(bs)
    out["calibration"][m]["intercept_ci"] = np.percentile(bs[:, 0], [2.5, 97.5]).tolist()
    out["calibration"][m]["slope_ci"] = np.percentile(bs[:, 1], [2.5, 97.5]).tolist()
    print(m, {k: np.round(v, 4) for k, v in out["calibration"][m].items()}, flush=True)

# ---------------------------------------------------------------- subgroups
tab = load_table()
first = tab.groupby("patient")[["Age", "Gender"]].first()
demo = first.loc[At.ids]
groups = {"women": (demo.Gender == 0).to_numpy(), "men": (demo.Gender == 1).to_numpy(),
          "age_lt65": (demo.Age < 65).to_numpy(), "age_ge65": (demo.Age >= 65).to_numpy()}
W = np.stack([np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat) for _ in range(NB)])
s_all, h_all = At.septic.astype(float), At.hours / 24


def ratio(values, denom, mask):
    """Point estimate and patient bootstrap CI of sum(values)/sum(denom) within mask, averaged over models."""
    v, d = values * mask, denom * mask
    b = ((W @ v.T) / (W @ d)[:, None]).mean(1)
    return [float((v.sum(1) / d.sum()).mean()), *map(float, np.percentile(b, [2.5, 97.5]))]


hits, falses, sens_diff = {}, {}, {}
for m, lst in models.items():
    H0, H1, F0 = [], [], []
    for p, sd in lst:
        pc, pt = p[:nc], p[nc:]
        t0 = Ac.threshold(pc, TARGET)
        h0, f0 = At.per_patient(At.apply(pt, t0))
        H0.append(h0), F0.append(f0)
        if sd is not None:
            alpha, t1 = tune(Ac, pc, sd[:nc], TARGET)
            H1.append(At.per_patient(At.apply(pt + alpha * sd[nc:], t1))[0])
    hits[m], falses[m] = np.array(H0, float), np.array(F0, float)
    if H1:
        sens_diff[m] = np.array(H1, float) - hits[m]

out["subgroups"] = {}
row_group = {g: mask[pat] for g, mask in groups.items()}
for g, mask in groups.items():
    mk = mask.astype(float)
    rg = row_group[g]
    o = {"patients": int(mask.sum()), "with_sepsis": int((mask & At.septic).sum()),
         "positive_hour_rate": float(y[rg].mean())}
    for m, lst in models.items():
        o[m] = {"auroc": float(np.mean([roc_auc_score(y[rg], p[nc:][rg]) for p, _ in lst])),
                "auprc": float(np.mean([average_precision_score(y[rg], p[nc:][rg]) for p, _ in lst])),
                "oe_ratio": float(np.mean([y[rg].mean() / p[nc:][rg].mean() for p, _ in lst])),
                "sensitivity": ratio(hits[m] * s_all, s_all, mk),
                "burden": ratio(falses[m], h_all, mk)}
        if m in sens_diff:
            o[m]["sens_diff_uncertainty"] = ratio(sens_diff[m] * s_all, s_all, mk)
    out["subgroups"][g] = o
    print(g, json.dumps(o)[:600], flush=True)

(HERE / "experiments/results/step3_calibration_subgroups.json").write_text(json.dumps(out, indent=1))

# ---------------------------------------------------------------- figure 5: calibration plot
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "pdf.fonttype": 42})
MM = 1 / 25.4
fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 62 * MM), sharex=True, sharey=True, gridspec_kw={"wspace": 0.12})
titles = {"gradient_boosting": "Gradient boosting", "mc_dropout": "LSTM, MC Dropout (10 networks)",
          "ensemble": "Deep ensembles (2 \u00d7 5)"}
for ax, (m, lst) in zip(axes, models.items()):
    for p, _ in lst:
        pt = p[nc:]
        edges = np.unique(np.quantile(pt, np.linspace(0, 1, 21)))
        k = np.clip(np.searchsorted(edges, pt, side="right") - 1, 0, len(edges) - 2)
        mp = np.array([pt[k == i].mean() for i in range(len(edges) - 1)])
        ob = np.array([y[k == i].mean() for i in range(len(edges) - 1)])
        ax.plot(mp, np.maximum(ob, 3e-4), color=BLUE if m == "gradient_boosting" else ORANGE,
                marker="o", ms=2.5, lw=1, alpha=1 if len(lst) == 1 else 0.55)
    ax.plot([1e-4, 1], [1e-4, 1], color=INK, lw=0.8, ls=(0, (3, 2)))
    c = out["calibration"][m]
    ax.text(0.04, 0.96, f"intercept {c['intercept'][0]:.2f}\nslope {c['slope'][0]:.2f}\nO/E {c['oe_ratio'][0]:.2f}",
            transform=ax.transAxes, va="top", fontsize=6.5, color=INK2)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlim(3e-4, 1), ax.set_ylim(3e-4, 1)
    ax.set_title(titles[m], fontsize=8, loc="left", color=INK)
    ax.set_xlabel("Mean predicted risk")
axes[0].set_ylabel("Observed proportion of positive hours")
(HERE / "article/figures").mkdir(parents=True, exist_ok=True)
fig.savefig(HERE / "article/figures/fig5_calibration.pdf", bbox_inches="tight")
fig.savefig(HERE / "article/figures/fig5_calibration.png", bbox_inches="tight", dpi=200)
print("done")
