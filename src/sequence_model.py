"""Causal LSTM that outputs a sepsis risk at every hour, with MC Dropout.

Unidirectional, so hour t only sees hours <= t. LayerNormalization replaces Batch
Normalization, which removes the training=True problem found in article 1.
Dropout masks are shared across time (variational dropout for recurrent nets).
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from features import DYNAMIC

BUCKET = 24


def raw_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Last value, measured-now flag and hours since last measurement, plus age, sex, time."""
    g = df.groupby("patient", sort=False)
    last = g[DYNAMIC].ffill()
    seen = df[DYNAMIC].notna()
    hour = pd.DataFrame(np.where(seen, df[["ICULOS"]], np.nan), index=df.index, columns=DYNAMIC)
    since = -hour.groupby(df.patient, sort=False).ffill().sub(df.ICULOS, axis=0)
    return pd.concat([last, df[["Age", "Gender"]], np.log1p(df[["ICULOS"]]),
                      np.log1p(since).add_suffix("_since"),
                      seen.astype("float32").add_suffix("_now")], axis=1)


class Scaler:
    """Mean/SD from training rows only; never-measured becomes the training mean (0)."""

    def fit(self, X):
        self.mean, self.std = X.mean(), X.std().replace(0, 1).fillna(1)
        return self

    def transform(self, X):
        return ((X - self.mean) / self.std).clip(-5, 5).fillna(0).to_numpy("float32")


def batches(lengths: np.ndarray, size: int, rng=None) -> list[np.ndarray]:
    """Patients of similar length together; order shuffled when rng is given."""
    key = np.ceil(lengths / BUCKET)
    order = np.lexsort((rng.random(len(lengths)) if rng is not None else lengths, key))
    cuts = np.flatnonzero(np.diff(key[order])) + 1
    out = [b for part in np.split(order, cuts) for b in np.split(part, range(size, len(part), size))]
    return [out[i] for i in rng.permutation(len(out))] if rng is not None else out


def pad(idx, X, starts, lengths, y=None):
    """Right-pad patients to a multiple of BUCKET. Returns x, (y, weight)."""
    T = int(np.ceil(lengths[idx].max() / BUCKET) * BUCKET)
    x = np.zeros((len(idx), T, X.shape[1]), "float32")
    t, w = np.zeros((len(idx), T), "float32"), np.zeros((len(idx), T), "float32")
    for i, k in enumerate(idx):
        s = slice(starts[k], starts[k] + lengths[k])
        x[i, :lengths[k]], w[i, :lengths[k]] = X[s], 1
        if y is not None:
            t[i, :lengths[k]] = y[s]
    return x, t, w


def build(n_features: int, units: int = 64, dropout: float = 0.3) -> keras.Model:
    inp = keras.Input((None, n_features))
    x = layers.Dense(units, activation="relu")(layers.SpatialDropout1D(dropout / 2)(inp))
    for _ in range(2):
        x = layers.LSTM(units, return_sequences=True)(layers.SpatialDropout1D(dropout)(x))
        x = layers.LayerNormalization()(x)
    x = layers.SpatialDropout1D(dropout)(x)
    return keras.Model(inp, layers.Dense(1, dtype="float32")(x)[..., 0])


class Predictor:
    def __init__(self, model, X, starts, lengths, size=256):
        self.model, self.X, self.starts, self.lengths = model, X, starts, lengths
        self.b = batches(lengths, size)
        self.call = tf.function(lambda x, training: tf.sigmoid(model(x, training=training)),
                                reduce_retracing=True)

    def _collect(self, f):
        """Apply f(x) -> tuple of (batch, time) arrays; return flat hourly vectors."""
        out = None
        for idx in self.b:
            x, _, w = pad(idx, self.X, self.starts, self.lengths)
            res = f(tf.constant(x))
            out = out or [np.zeros(len(self.X), "float32") for _ in res]
            for o, r in zip(out, res):
                for i, k in enumerate(idx):
                    o[self.starts[k]:self.starts[k] + self.lengths[k]] = r[i, :self.lengths[k]]
        return out

    def deterministic(self):
        return self._collect(lambda x: (self.call(x, False).numpy(),))[0]

    def mc(self, passes=50):
        def f(x):
            s = np.stack([self.call(x, True).numpy() for _ in range(passes)])
            return s.mean(0), s.std(0)
        return self._collect(f)
