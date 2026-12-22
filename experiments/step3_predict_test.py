"""Step 3: predictions on the Emory internal test split, run ONCE with frozen models.

usage: step3_predict_test.py SEED [THREADS]     LSTM 128 units, dropout 0.3, weights from step 2
       step3_predict_test.py boost              gradient boosting from step 1
Nothing is refitted except the input scaler, recomputed from the training split exactly as in
training. As a check, validation predictions are recomputed and must match the saved ones.
"""
import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from challenge2019 import ROOT, load_table  # noqa: E402

KEEP = ["patient", "ICULOS", "SepsisLabel", "split"]
df = load_table()
df["split"] = df.patient.map(pd.read_csv(HERE / "data/splits_seed2026.csv", index_col="patient").split)

if sys.argv[1] == "boost":
    import joblib
    from features import make_features
    X = make_features(df)  # causal, per patient: other patients do not change a row
    b = joblib.load(ROOT / "models/step1_boosting.joblib")
    p = b["model"].predict_proba(X[b["columns"]])[:, 1]
    old = pd.read_parquet(ROOT / "models/step1_predictions.parquet")
    v = (df.split == "val").to_numpy()
    assert np.allclose(p[v], old[old.split == "val"].p.to_numpy(), atol=1e-6), "val check failed"
    t = (df.split == "test").to_numpy()
    df.loc[t, KEEP].assign(p=p[t]).to_parquet(ROOT / "models/step1_predictions_test.parquet", index=False)
    print("boost test done, val check passed", int(t.sum()), "hours")
    sys.exit()

import tensorflow as tf  # noqa: E402
from sequence_model import Predictor, Scaler, build, raw_inputs  # noqa: E402

seed = int(sys.argv[1])
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 3
tf.config.threading.set_intra_op_parallelism_threads(threads)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.keras.utils.set_random_seed(1000 + seed)  # MC masks on test: fixed, distinct from training
name = f"lstm_u128_d0.3_s{seed}"
raw = raw_inputs(df)
dev = df.split != "test"
scaler = Scaler().fit(raw[dev & (df.split == "train")])  # identical to the training run
model = build(raw.shape[1], 128, 0.3)
model.load_weights(ROOT / f"models/{name}.weights.h5")


def predictor(s):
    d = df[df.split == s]
    n = d.groupby("patient", sort=False).size().to_numpy()
    return Predictor(model, scaler.transform(raw.loc[d.index]), np.r_[0, n.cumsum()[:-1]], n), d


pv, _ = predictor("val")
old = pd.read_parquet(ROOT / f"models/{name}.parquet")
assert np.allclose(pv.deterministic(), old[old.split == "val"].p_det.to_numpy(), atol=1e-5), "val check failed"
pt, d = predictor("test")
mean, sd = pt.mc(50)
d[KEEP].assign(p_det=pt.deterministic(), p_mc=mean, sd_mc=sd).to_parquet(
    ROOT / f"models/{name}_test.parquet", index=False)
print(name, "test done, val check passed", len(d), "hours", flush=True)
