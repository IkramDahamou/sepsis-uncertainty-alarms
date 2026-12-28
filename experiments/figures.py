"""Figures for the article (results: Emory data only).

usage: python experiments/figures.py        writes article/figures/fig*.pdf and .png
Uses saved predictions of the 10 LSTM networks (128 units, dropout 0.3) on the calibration
and internal test splits, and the same alpha tuning as step2_evaluate.py (simple rule,
1 false alarm per 24 patient-hours). Colours: a colour-blind-safe pair; orange is
below 3:1 contrast on white, so every series also has a direct label and its own line style.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from challenge2019 import ROOT  # noqa: E402
from policies import Alarms, tune  # noqa: E402

OUT = HERE / "article/figures"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2,
                     "pdf.fonttype": 42, "savefig.dpi": 300})
MM = 1 / 25.4


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- data
stem = "lstm_u128_d0.3"
runs = {s: pd.concat([pd.read_parquet(ROOT / f"models/{stem}_s{s}.parquet"),
                      pd.read_parquet(ROOT / f"models/{stem}_s{s}_test.parquet")], ignore_index=True)
        for s in range(1, 11)}
info = runs[1][["patient", "ICULOS", "SepsisLabel", "split"]]
cal, tst = (info.split == "calib").to_numpy(), (info.split == "test").to_numpy()
Ac, At = Alarms(info[cal].reset_index(drop=True)), Alarms(info[tst].reset_index(drop=True))
models = {"mc": [(r.p_mc.to_numpy(float), r.sd_mc.to_numpy(float)) for r in runs.values()], "ens": []}
for g in (range(1, 6), range(6, 11)):
    q = np.stack([runs[s].p_det.to_numpy(float) for s in g])
    models["ens"].append((q.mean(0), q.std(0, ddof=1)))


# ---------------------------------------------------------------- figure 1: design
def figure1():
    """Flow diagram. Coordinates: x to the right, y downwards, in units of 1/1776 of the width."""
    navy, light = "#0b2a5b", "#dce9f8"
    with plt.rc_context({"font.family": "STIXGeneral", "mathtext.fontset": "stix"}):
        fig = plt.figure(figsize=(150 * MM, 150 * MM * 616 / 1776))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1776), ax.set_ylim(654, 38), ax.axis("off")

        def box(x0, y0, x1, y1, lines, rule=None, dashed=False):
            """lines: (text, y, style) with style n(ormal), b(old) or i(talic); rule: y of a separating line."""
            ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=16",
                                        fc="#f3f6fc" if dashed else light, ec=navy, lw=0.9, ls=(0, (4, 2.5)) if dashed else "-"))
            for t, y, st in lines:
                ax.text((x0 + x1) / 2, y, t, ha="center", va="center", fontsize=7.6, color="#111111",
                        weight="bold" if st == "b" else "normal", style="italic" if st == "i" else "normal")
            if rule:
                ax.plot([x0 + 30, x1 - 30], [rule, rule], color=navy, lw=0.7)

        def path(*pts, head=True):
            x, y = zip(*pts)
            ax.plot(x[:-1] if head else x, y[:-1] if head else y, color=navy, lw=1, solid_joinstyle="miter")
            if head:
                ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7, color=navy, lw=1, shrinkA=0, shrinkB=0))

        box(12, 245, 312, 525, [("Emory University", 290, "n"), ("Hospital (USA)", 332, "n"), ("20,000 patients", 426, "b"),
                                ("1,142 with sepsis", 474, "i")], rule=378)
        for t, n, y in (("Training", "11,000", 143), ("Validation", "2,000", 294), ("Calibration", "3,000", 441), ("Internal test", "4,000", 588)):
            box(428, y - 57, 668, y + 57, [(t, y - 21, "n"), (f"({n})", y + 21, "n")])
            path((352, y), (424, y))
        path((312, 385), (352, 385), head=False)
        path((352, 143), (352, 588), head=False)
        box(748, 60, 1180, 280, [("Models fitted and selected", 98, "b"), ("Gradient boosting", 146, "n"), ("LSTM, 10 seeds, MC Dropout", 192, "n"),
                                 ("2 ensembles of 5 networks", 238, "n")])
        box(748, 355, 1180, 527, [("Threshold and $\\alpha$ tuned", 397, "b"), ("for 1 false alarm", 441, "n"), ("per 24 patient-hours", 485, "n")])
        box(1296, 48, 1764, 318, [("External test: hospital A", 86, "b"), ("Beth Israel Deaconess (USA)", 130, "n"), ("20,336 patients", 194, "b"),
                                  ("1,790 with sepsis", 236, "i"), ("models and thresholds frozen", 282, "n")], rule=162, dashed=True)
        box(1296, 355, 1764, 527, [("Single final evaluation", 397, "b"), ("risk alone vs risk + $\\alpha\\cdot$uncertainty", 441, "n"),
                                   ("at equal alarm burden", 485, "n")])
        path((668, 143), (744, 143))                             # training -> models fitted
        path((668, 294), (708, 294), (708, 225), (744, 225))     # validation -> model selection
        path((668, 441), (744, 441))                             # calibration -> thresholds
        path((964, 280), (964, 351))                             # models -> thresholds
        path((1180, 143), (1292, 143))                           # frozen models -> hospital A
        path((1180, 441), (1292, 441))                           # thresholds -> internal evaluation
        path((1238, 441), (1238, 260), (1292, 260))              # frozen thresholds -> hospital A
        path((668, 588), (1530, 588), (1530, 531))               # internal test -> evaluation
        save(fig, "fig1_design")


# ---------------------------------------------------------------- figure 2: sensitivity vs burden
B = np.linspace(0.25, 3, 56)


def curve(score):
    """Patient sensitivity at each burden of grid B, on the test split."""
    ts = np.unique(np.quantile(score, np.linspace(0.85, 0.9995, 90)))
    pts = np.array([At.summary(At.apply(score, t))[::-1] for t in ts])  # (burden, sensitivity)
    o = np.argsort(pts[:, 0])
    return np.interp(B, pts[o, 0], np.maximum.accumulate(pts[o, 1]))


def figure2():
    D = []
    fig, axes = plt.subplots(2, 2, figsize=(180 * MM, 110 * MM), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1.2], "hspace": 0.12, "wspace": 0.22})
    for j, (key, title) in enumerate((("mc", "MC Dropout (10 networks)"), ("ens", "Deep ensembles (2 \u00d7 5 networks)"))):
        c0, c1 = [], []
        for p, sd in models[key]:
            alpha, _ = tune(Ac, p[cal], sd[cal], 1.0)
            c0.append(curve(p[tst])), c1.append(curve(p[tst] + alpha * sd[tst]))
        c0, c1 = 100 * np.array(c0), 100 * np.array(c1)
        ax = axes[0, j]
        ax.plot(B, c0.mean(0), color=BLUE, label="Risk alone")
        ax.plot(B, c1.mean(0), color=ORANGE, ls=(0, (4, 2)), label="Risk + \u03b1 \u00b7 uncertainty")
        ax.axvline(1, color=INK2, lw=0.8, ls=":")
        ax.text(1.04, 42, "target used\nfor tuning", fontsize=6.5, color=INK2, va="bottom")
        ax.legend(loc="upper left", frameon=False, fontsize=7, handlelength=3)
        ax.set_title(title, fontsize=8.5, loc="left", color=INK)
        ax.set_ylim(40, 90)
        if j == 0:
            ax.set_ylabel("Patients with sepsis\nalerted in time (%)")
        d = c1 - c0
        ax = axes[1, j]
        ax.fill_between(B, d.min(0), d.max(0), color=ORANGE, alpha=0.18, lw=0)
        ax.plot(B, d.mean(0), color=ORANGE, ls=(0, (4, 2)))
        ax.axhline(0, color=INK, lw=0.8)
        ax.axvline(1, color=INK2, lw=0.8, ls=":")
        lim = max(3, np.ceil(np.abs([d.min(), d.max()]).max()))
        ax.set_ylim(-lim, lim)
        D.append(lim)
        ax.set_xlabel("False alarms per 24 patient-hours")
        if j == 0:
            ax.set_ylabel("Difference\n(percentage points)")
    L = max(D)
    for ax in axes[1]:
        ax.set_ylim(-L, L)
    axes[1, 0].text(0.3, 0.8 * L, "band: range across networks or ensembles", fontsize=6.5, color=INK2)
    save(fig, "fig2_sensitivity_burden")


# ---------------------------------------------------------------- figure 3: error detection
def figure3():
    e = pd.DataFrame(json.load(open(HERE / "experiments/results/step2_errors_stratified_test.json")))
    e["label"] = [f"Network {m[2:]}" if m.startswith("mc") else f"Ensemble {m[3:]}" for m in e.model]
    y = np.arange(len(e))[::-1].astype(float)
    y[-2:] -= 0.6  # small gap before the ensembles
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 80 * MM), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, part, title in ((axes[0], "alarm", "Alarm hours: false vs true alarm"),
                            (axes[1], "silent", "Silent hours: missed sepsis vs correct")):
        for yi, a, b in zip(y, e[f"{part}_sd"], e[f"{part}_margin"]):
            ax.plot([a, b], [yi, yi], color="#c8c8c8", lw=1.2, zorder=1)
        ax.scatter(e[f"{part}_margin"], y, s=26, color=BLUE, marker="o", zorder=3, label="Distance to threshold")
        ax.scatter(e[f"{part}_sd"], y, s=30, color=ORANGE, marker="D", zorder=3, label="Uncertainty")
        ax.axvline(0.5, color=INK, lw=0.8)
        ax.set_title(title, fontsize=8.5, loc="left", color=INK)
        ax.set_xlabel("AUROC for identifying wrong decisions")
        ax.set_xlim(0.25, 0.85)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, e.label)
    axes[0].text(0.505, y[0] + 0.9, "chance", fontsize=6.5, color=INK2)
    axes[1].legend(loc="lower left", frameon=False, fontsize=7)
    for ax in axes:
        ax.set_ylim(y.min() - 0.8, y.max() + 1.4)
    save(fig, "fig3_error_detection")


# ---------------------------------------------------------------- figure 4: why pooled analysis misleads
def figure4():
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 68 * MM), gridspec_kw={"wspace": 0.5})
    edges = np.quantile(np.concatenate([p[tst] for p, _ in models["mc"]]), np.linspace(0, 1, 21))
    mid, allmed = 0.5 * (edges[1:] + edges[:-1]), []
    y = info.SepsisLabel.to_numpy()[tst]
    true_sd, false_sd = [], []
    for p, sd in models["mc"]:
        pt, st = p[tst], sd[tst]
        k = np.clip(np.searchsorted(edges, pt) - 1, 0, 19)
        med = np.array([np.median(st[k == i]) if (k == i).any() else np.nan for i in range(20)])
        axes[0].plot(mid, med, color="#c8c8c8", lw=0.8)
        allmed.append(med)
        t0 = Ac.threshold(p[cal], 1.0)
        on = pt >= t0
        true_sd.append(st[on & (y == 1)]), false_sd.append(st[on & (y == 0)])
    avg = np.nanmean(allmed, 0)
    axes[0].plot(mid, avg, color=ORANGE, marker="D", ms=3.5)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Predicted risk (MC Dropout mean, log scale)")
    axes[0].set_ylabel("Uncertainty (MC Dropout SD)")
    axes[0].set_title("a  Uncertainty rises with predicted risk", fontsize=8.5, loc="left", color=INK)
    axes[0].text(mid[1], np.nanmax(avg) * 0.9, "median per risk bin;\ngrey: each network,\norange: average",
                 fontsize=6.5, color=INK2, va="top")
    ax = axes[1]
    data = [np.concatenate(true_sd), np.concatenate(false_sd)]
    bp = ax.boxplot(data, vert=False, widths=0.5, showfliers=False, patch_artist=True,
                    medianprops={"color": INK, "lw": 1.5}, whiskerprops={"color": INK2}, capprops={"color": INK2})
    for b in bp["boxes"]:
        b.set(facecolor="#fde3d6", edgecolor=ORANGE)
    ax.set_yticks([1, 2], [f"True alarm hours\n(n = {len(data[0]):,})", f"False alarm hours\n(n = {len(data[1]):,})"])
    ax.set_xlabel("Uncertainty (MC Dropout SD)")
    ax.set_title("b  Uncertainty at the alarm threshold", fontsize=8.5, loc="left", color=INK)
    ax.grid(axis="y", visible=False)
    save(fig, "fig4_uncertainty_vs_risk")


for f in (figure1, figure2, figure3, figure4):
    f()
    print(f.__name__, "done", flush=True)
