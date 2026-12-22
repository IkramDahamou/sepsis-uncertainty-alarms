"""Hourly discrimination, alarm burden and the official Challenge utility.

Alarm window: 12 h before to 3 h after onset. Onset = first positive label + 6 h.
Any alarm outside that window, or in a patient without sepsis, is false.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def hours_to_onset(df: pd.DataFrame) -> np.ndarray:
    """Current hour minus onset hour (NaN for patients without sepsis)."""
    first = df.ICULOS.where(df.SepsisLabel == 1).groupby(df.patient).transform("min")
    return (df.ICULOS - (first + 6)).to_numpy(float)


def silence(alarm: np.ndarray, patient: np.ndarray, hours: int) -> np.ndarray:
    """After an alarm, mute the same patient for the next `hours` hours."""
    out = np.zeros_like(alarm)
    last_patient, last_i = None, 0
    for i in np.flatnonzero(alarm):
        if patient[i] != last_patient or i - last_i > hours:
            out[i], last_patient, last_i = True, patient[i], i
    return out


def alarm_metrics(df: pd.DataFrame, alarm: np.ndarray) -> dict:
    dt = hours_to_onset(df)
    window = (dt >= -12) & (dt <= 3)
    pid = df.patient.to_numpy()
    septic = pd.unique(pid[~np.isnan(dt)])
    hit = pd.Series(dt[alarm & window]).groupby(pid[alarm & window]).min()
    return {"patient_sensitivity": len(hit) / len(septic),
            "false_alarms_per_24h": 24 * float((alarm & ~window).sum()) / len(df),
            "alarm_ppv": float((alarm & window).sum() / max(alarm.sum(), 1)),
            "median_lead_hours": float(-hit.median()) if len(hit) else float("nan")}


def threshold_for_burden(df, p, target, mute=0) -> float:
    """Lowest threshold whose false-alarm burden stays at or below target."""
    grid = np.unique(np.quantile(p, np.linspace(0.5, 1, 1001)))
    pid = df.patient.to_numpy()

    def burden(t):
        a = p >= t
        return alarm_metrics(df, silence(a, pid, mute) if mute else a)["false_alarms_per_24h"]
    lo, hi = 0, len(grid) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if burden(grid[mid]) <= target else (mid + 1, hi)
    return float(grid[lo])


def utility(df: pd.DataFrame, alarm: np.ndarray) -> float:
    """Normalised PhysioNet 2019 utility: 1 = optimal, 0 = never alarm."""
    row = df.groupby("patient", sort=False).cumcount().to_numpy(float)
    first = pd.Series(row, df.index).where(df.SepsisLabel == 1).groupby(df.patient).transform("min")
    dt = row - (first.to_numpy() + 6)
    s = ~np.isnan(dt)
    u_pos = np.where(s, np.where(dt <= -6, np.maximum((dt + 12) / 6, -0.05), (3 - dt) / 9), -0.05)
    u_neg = np.where(s & (dt > -6), -2 * (dt + 6) / 9, 0.0)
    u_pos[s & (dt > 3)] = u_neg[s & (dt > 3)] = 0
    best = np.where(s & (dt >= -12) & (dt <= 3), u_pos, u_neg).sum()
    none = u_neg.sum()
    return float((np.where(alarm, u_pos, u_neg).sum() - none) / (best - none))


def discrimination(df, p, n_boot=300, seed=0) -> dict:
    """AUROC and AUPRC with 95% CI from a patient-level bootstrap."""
    y = df.SepsisLabel.to_numpy()
    code, ids = pd.factorize(df.patient)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[code]
        boots.append((roc_auc_score(y, p, sample_weight=w), average_precision_score(y, p, sample_weight=w)))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {"auroc": roc_auc_score(y, p), "auroc_ci": [lo[0], hi[0]],
            "auprc": average_precision_score(y, p), "auprc_ci": [lo[1], hi[1]]}
