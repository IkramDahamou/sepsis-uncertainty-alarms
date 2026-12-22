"""Supplementary table: Challenge variables, share of patient-hours with a measurement, median [IQR] (Emory, all 20,000 patients)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from challenge2019 import LABS, VITALS, load_table  # noqa: E402

d = load_table()
rows = []
for kind, cols in (("Vital sign", VITALS), ("Laboratory", LABS)):
    for c in cols:
        v = d[c].dropna()
        q = v.quantile([0.25, 0.5, 0.75])
        f = (lambda x: f"{x:.2f}") if abs(q[0.5]) < 10 else (lambda x: f"{x:.1f}") if q[0.5] < 100 else (lambda x: f"{x:.0f}")
        g = lambda x: f(x).replace("-", "$-$")
        rows.append(f"{c.replace('_', ' ')} & {kind} & {100 * d[c].notna().mean():.1f} & {g(q[0.5])} [{g(q[0.25])}, {g(q[0.75])}] \\\\")
out = HERE / "article/table_variables.tex"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(rows) + "\n")
print(len(d), d.patient.nunique()); print("\n".join(rows))
