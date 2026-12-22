"""Alarm rules with and without uncertainty, compared at an equal alarm burden.

Every tuned quantity (alpha, threshold) comes from the calibration split.
Split-conformal prediction on p alone is a monotone function of p, so it gives the
same alarms as a threshold on p; it is therefore not a separate alarm rule here.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from metrics import hours_to_onset

ALPHAS = np.array([-2, -1.5, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 1.5, 2])


class Alarms:
    """Pre-computed patient structure for fast alarm metrics on one split."""

    def __init__(self, df: pd.DataFrame):
        dt = hours_to_onset(df)
        self.window = (dt >= -12) & (dt <= 3)
        self.code, self.ids = pd.factorize(df.patient)
        self.start = np.r_[True, self.code[1:] != self.code[:-1]]
        self.n = len(df)
        self.hours = np.bincount(self.code)
        self.septic = np.bincount(self.code, ~np.isnan(dt)) > 0

    def apply(self, score, thr, persist=1, mute=0):
        """Alarm after `persist` consecutive hours above thr, then mute for `mute` hours."""
        a = score >= thr
        base = a.copy()
        for k in range(1, persist):
            prev = np.r_[np.zeros(k, bool), base[:-k]]
            same = np.r_[np.zeros(k, bool), self.code[k:] == self.code[:-k]]
            a &= prev & same
        if mute:
            out, last_c, last_i = np.zeros_like(a), -1, 0
            for i in np.flatnonzero(a):
                if self.code[i] != last_c or i - last_i > mute:
                    out[i], last_c, last_i = True, self.code[i], i
            a = out
        return a

    def per_patient(self, alarm):
        hit = np.bincount(self.code, alarm & self.window) > 0
        return hit, np.bincount(self.code, alarm & ~self.window)

    def summary(self, alarm):
        hit, false = self.per_patient(alarm)
        return hit[self.septic].mean(), 24 * false.sum() / self.n

    def threshold(self, score, target, **rule):
        """Lowest threshold with burden <= target (burden falls as thr rises)."""
        grid = np.quantile(score, np.linspace(0.7, 1, 601))
        lo, hi = 0, len(grid) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            ok = self.summary(self.apply(score, grid[mid], **rule))[1] <= target
            lo, hi = (lo, mid) if ok else (mid + 1, hi)
        return grid[lo]


def tune(cal: Alarms, p, sd, target, **rule):
    """Alpha and threshold for p + alpha*sd with best calibration sensitivity.
    Ties go to the smallest |alpha|, i.e. to the rule without uncertainty."""
    best = None
    for a in sorted(ALPHAS, key=abs):
        s = p + a * sd
        t = cal.threshold(s, target, **rule)
        sens = cal.summary(cal.apply(s, t, **rule))[0]
        if best is None or sens > best[0] + 1e-12:
            best = (sens, a, t)
    return best[1], best[2]


def error_detection(y, p, sd, thr) -> dict:
    """AUROC for spotting wrong hourly decisions at the alarm threshold."""
    wrong = (p >= thr) != (y == 1)
    logit = lambda q: np.log(np.clip(q, 1e-7, 1 - 1e-7) / (1 - np.clip(q, 1e-7, 1 - 1e-7)))
    return {"sd": roc_auc_score(wrong, sd), "margin": roc_auc_score(wrong, -np.abs(p - thr)),
            "margin_logit": roc_auc_score(wrong, -np.abs(logit(p) - logit(thr))),
            "p_itself": roc_auc_score(wrong, p)}
