"""Causal price/volume quality channels and training-calendar decay."""
import numpy as np
import pandas as pd


def quality_channels(raw, observed):
    age = np.full(observed.shape[1], 40., dtype=np.float32)
    stale = np.empty(observed.shape, dtype=np.float32)
    for t in range(len(observed)):
        age = np.where(observed[t], 0., np.minimum(age + 1., 40.))
        stale[t] = age / 40.
    return np.stack((observed.astype(np.float32),
                     (~np.isfinite(raw)).mean(-1), stale), axis=-1).astype(np.float32)


def training_date_weights(dates, anchors, cutoff, half_life):
    if not np.isfinite(half_life) or half_life <= 0:
        raise ValueError('half life must be finite and positive')
    selected = pd.DatetimeIndex(dates)[anchors]
    cutoff = pd.Timestamp(cutoff)
    if selected.tz is None and cutoff.tz is not None:
        cutoff = cutoff.tz_localize(None)
    age = np.asarray((cutoff - selected).total_seconds()) / (86400 * 365.25)
    if not len(age) or np.any(age <= 0):
        raise ValueError('weights require nonempty training dates strictly before cutoff')
    weights = np.exp2(-age / half_life)
    weights /= weights.mean()
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError('invalid training date weights')
    result = np.zeros(len(dates), dtype=np.float32)
    result[anchors] = weights
    return result
