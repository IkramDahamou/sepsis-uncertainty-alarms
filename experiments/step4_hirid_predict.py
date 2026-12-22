"""Step 4b: apply the frozen Emory models to HiRID. Run it yourself, locally.

usage: step4_hirid_predict.py SEED [THREADS]    LSTM 128 units, dropout 0.3 (seeds 1-10)
       step4_hirid_predict.py boost             gradient boosting from step 1

Requires hirid/hourly.parquet and experiments/results/step4_hirid_harmonisation.csv
(step4_hirid_check.py) with every flag explained. Nothing is refitted: the input scaler
is recomputed from the Emory training split exactly as in training, and Emory validation
predictions are recomputed as a check. Predictions are written next to the HiRID data
(outside OneDrive). Only aggregates are printed.
"""
import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import hirid  # noqa: E402
from challenge2019 import ROOT, load_table  # noqa: E402

KEEP = ["patient", "ICULOS", "SepsisLabel", "split"]
hirid.check_location()
if not (HERE / "experiments/results/step4_hirid_harmonisation.csv").exists():
    sys.exit("Run experiments/step4_hirid_check.py first and explain every flagged variable.")
H = pd.read_parquet(hirid.ROOT / "hourly.parquet").assign(split="hirid")
OUT = hirid.ROOT / "predictions"
OUT.mkdir(exist_ok=True)
emory = load_table()
emory["split"] = emory.patient.map(pd.read_csv(HERE / "data/splits_seed2026.csv", index_col="patient").split)
emory = emory[emory.split != "test"].reset_index(drop=True)

if sys.argv[1] == "boost":
    import joblib
    from features import make_features
    b = joblib.load(ROOT / "models/step1_boosting.joblib")
    old = pd.read_parquet(ROOT / "models/step1_predictions.parquet")
    pv = b["model"].predict_proba(make_features(emory)[b["columns"]])[:, 1][(emory.split == "val").to_numpy()]
    assert np.allclose(pv, old[old.split == "val"].p.to_numpy(), atol=1e-6), "Emory val check failed"
    p = b["model"].predict_proba(make_features(H)[b["columns"]])[:, 1]
    H[KEEP].assign(p=p).to_parquet(OUT / "step1_predictions_hirid.parquet", index=False)
    print(f"boosting: {len(H)} HiRID hours, mean risk {p.mean():.4f}, Emory check passed")
    sys.exit()

import tensorflow as tf  # noqa: E402
from sequence_model import Predictor, Scaler, build, raw_inputs  # noqa: E402

seed = int(sys.argv[1])
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 3
tf.config.threading.set_intra_op_parallelism_threads(threads)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.keras.utils.set_random_seed(2000 + seed)  # MC masks on HiRID: fixed, distinct from training and test
name = f"lstm_u128_d0.3_s{seed}"
raw = raw_inputs(emory)
scaler = Scaler().fit(raw[emory.split == "train"])
model = build(raw.shape[1], 128, 0.3)
model.load_weights(ROOT / f"models/{name}.weights.h5")


def predictor(df, X):
    n = df.groupby("patient", sort=False).size().to_numpy()
    return Predictor(model, scaler.transform(X), np.r_[0, n.cumsum()[:-1]], n)


v = (emory.split == "val").to_numpy()
old = pd.read_parquet(ROOT / f"models/{name}.parquet")
assert np.allclose(predictor(emory[v], raw[v]).deterministic(), old[old.split == "val"].p_det.to_numpy(),
                   atol=1e-5), "Emory val check failed"
rh = raw_inputs(H)
assert list(rh.columns) == list(raw.columns)
p = predictor(H, rh)
mean, sd = p.mc(50)
H[KEEP].assign(p_det=p.deterministic(), p_mc=mean, sd_mc=sd).to_parquet(OUT / f"{name}_hirid.parquet", index=False)
print(f"{name}: {len(H)} HiRID hours, mean risk {mean.mean():.4f}, mean sd {sd.mean():.4f}, Emory check passed")
