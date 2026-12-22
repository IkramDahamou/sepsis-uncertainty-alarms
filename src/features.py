"""Hourly features that use only the current and past hours of the same patient."""
import numpy as np
import pandas as pd

from challenge2019 import LABS, VITALS

DYNAMIC = VITALS + LABS
WINDOW = 6


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rows must be ordered by patient then hour. Unit and HospAdmTime are left out:
    they are site-specific and may have no equivalent in HiRID."""
    pid = df.patient
    g = df.groupby("patient", sort=False)
    last = g[DYNAMIC].ffill()
    parts = [last.add_suffix("_last")]

    # Measurement pattern: hours since last measurement, number of measurements so far
    seen = df[DYNAMIC].notna()
    hour = pd.DataFrame(np.where(seen, df[["ICULOS"]], np.nan), index=df.index, columns=DYNAMIC)
    since = -hour.groupby(pid, sort=False).ffill().sub(df.ICULOS, axis=0)
    parts.append(since.add_suffix("_since"))
    parts.append(seen.astype("int32").groupby(pid, sort=False).cumsum().add_suffix("_count"))

    # Recent behaviour of vital signs
    roll = df[VITALS].groupby(pid, sort=False).rolling(WINDOW, min_periods=1)
    for stat in ("mean", "min", "max"):
        parts.append(getattr(roll, stat)().droplevel(0).reindex(df.index).add_suffix(f"_{stat}{WINDOW}"))
    parts.append((last - last.groupby(pid, sort=False).shift(WINDOW)).add_suffix(f"_diff{WINDOW}"))
    parts.append(df[["Age", "Gender", "ICULOS"]])
    return pd.concat(parts, axis=1).astype("float32")


def columns(X: pd.DataFrame, pattern: bool = True, time: bool = True) -> list[str]:
    """Feature subset, with or without the measurement pattern and time in ICU."""
    return [c for c in X.columns
            if (pattern or not c.endswith(("_since", "_count"))) and (time or c != "ICULOS")]
