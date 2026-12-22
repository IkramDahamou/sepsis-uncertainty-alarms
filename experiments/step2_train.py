"""Step 2: train one causal LSTM on Emory and save calib/val predictions.

usage: step2_train.py SEED [UNITS] [DROPOUT] [THREADS]      (test split never loaded)
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from challenge2019 import ROOT, load_table  # noqa: E402
from sequence_model import Predictor, Scaler, batches, build, pad, raw_inputs  # noqa: E402

seed = int(sys.argv[1])
units = int(sys.argv[2]) if len(sys.argv) > 2 else 64
dropout = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
threads = int(sys.argv[4]) if len(sys.argv) > 4 else 4
tf.config.threading.set_intra_op_parallelism_threads(threads)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.keras.utils.set_random_seed(seed)
tf.config.experimental.enable_op_determinism()
t0 = time.time()

df = load_table()
df["split"] = df.patient.map(pd.read_csv(HERE / "data/splits_seed2026.csv", index_col="patient").split)
df = df[df.split != "test"].reset_index(drop=True)
raw = raw_inputs(df)
scaler = Scaler().fit(raw[df.split == "train"])
S = {}
for s in ("train", "val", "calib"):
    d = df[df.split == s]
    n = d.groupby("patient", sort=False).size().to_numpy()
    S[s] = (scaler.transform(raw.loc[d.index]), d.SepsisLabel.to_numpy("float32"),
            np.r_[0, n.cumsum()[:-1]], n, d[["patient", "ICULOS", "SepsisLabel", "split"]])

X, y, starts, lengths, _ = S["train"]
model = build(X.shape[1], units, dropout)
opt = tf.keras.optimizers.AdamW(2e-3, weight_decay=1e-4, clipnorm=1.0)
opt.build(model.trainable_variables)


@tf.function(reduce_retracing=True)
def step(x, t, w):
    with tf.GradientTape() as tape:
        ce = tf.nn.sigmoid_cross_entropy_with_logits(t, model(x, training=True))
        loss = tf.reduce_sum(ce * w) / tf.reduce_sum(w)
    opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
    return loss


rng = np.random.default_rng(seed)
val = Predictor(model, S["val"][0], S["val"][2], S["val"][3])
best, weights, wait, history = -1, None, 0, []
for epoch in range(1, 41):
    loss = np.mean([float(step(*map(tf.constant, pad(i, X, starts, lengths, y))))
                    for i in batches(lengths, 64, rng)])
    auc = roc_auc_score(S["val"][1], val.deterministic())
    history.append([loss, auc])
    print(f"seed {seed} epoch {epoch} loss {loss:.4f} val {auc:.4f} {time.time() - t0:.0f} s", flush=True)
    if auc > best:
        best, weights, wait = auc, model.get_weights(), 0
    else:
        wait += 1
        if wait == 6:
            break
model.set_weights(weights)

name = f"lstm_u{units}_d{dropout}_s{seed}"
out = []
for s in ("calib", "val"):
    p = Predictor(model, S[s][0], S[s][2], S[s][3])
    mean, sd = p.mc(50)
    out.append(S[s][4].assign(p_det=p.deterministic(), p_mc=mean, sd_mc=sd))
(ROOT / "models").mkdir(exist_ok=True)
out = pd.concat(out)
out.to_parquet(ROOT / f"models/{name}.parquet", index=False)
model.save_weights(ROOT / f"models/{name}.weights.h5")
v = out[out.split == "val"]
res = {"seed": seed, "units": units, "dropout": dropout, "epochs": len(history),
       "train_auroc": roc_auc_score(y, Predictor(model, X, starts, lengths).deterministic()),
       "val_auroc_det": roc_auc_score(v.SepsisLabel, v.p_det),
       "val_auroc_mc": roc_auc_score(v.SepsisLabel, v.p_mc),
       "val_auprc_det": average_precision_score(v.SepsisLabel, v.p_det),
       "val_auprc_mc": average_precision_score(v.SepsisLabel, v.p_mc),
       "seconds": time.time() - t0, "history": history}
(ROOT / f"models/{name}.json").write_text(json.dumps(res, default=float))
print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items() if k != "history"}, flush=True)
