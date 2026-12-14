"""Causal daily windows and small, frozen-representation portfolio readouts."""
import numpy as np
import pandas as pd
import torch
from torch import nn


def daily_window(frame, calendar, decision, length=256):
    days = pd.DatetimeIndex(calendar)
    days = days[days <= pd.Timestamp(decision)][-length:]
    if len(days) != length:
        raise ValueError(f'Insufficient market calendar before {decision}')
    past = frame.loc[frame.index <= pd.Timestamp(decision)].copy()
    prices = past[['open', 'high', 'low', 'close']]
    valid = (np.isfinite(prices).all(1) & prices.gt(0).all(1)
             & np.isfinite(past[['volume', 'amount']]).all(1)
             & past.volume.gt(0) & past.amount.ge(0))
    clean = past.loc[valid, ['open', 'high', 'low', 'close', 'volume', 'amount']]
    observed = clean.reindex(days).close.notna().to_numpy()
    if not observed.any():
        raise ValueError(f'No observed stock bars in window ending {decision}')
    # Carry only already-known prices. The left edge is explicit padding, not a quote.
    aligned = clean.reindex(clean.index.union(days)).sort_index()
    carried = aligned[['open', 'high', 'low', 'close']].ffill().reindex(days)
    carried = carried.fillna(carried.bfill())
    amounts = clean[['volume', 'amount']].reindex(days).fillna(0)
    values = np.column_stack([carried.to_numpy(), amounts.to_numpy()]).astype(np.float32)
    assert np.isfinite(values).all() and (values[:, :4] > 0).all()
    return values, observed, days


def stock_summaries(x, observed):
    """Six scale/quality channels and 32 fixed daily features, without fitting."""
    close = x[..., 3].astype(np.float64)
    returns = np.diff(np.log(close), axis=1)
    age = x.shape[1] - 1 - np.argmax(observed[:, ::-1], axis=1)
    stale = (x.shape[1] - 1 - age) / x.shape[1]
    scale = np.column_stack([np.log(close[:, -1]), np.log1p(x[:, -20:, 4].mean(1)),
        np.log1p(x[:, -20:, 5].mean(1)), returns[:, -20:].std(1), observed.mean(1), stale])
    features = []
    for horizon in (1, 5, 10, 20, 60, 120, 255):
        features.append(np.log(close[:, -1] / close[:, -1-horizon]))
    for horizon in (5, 20, 60, 120):
        features.extend([returns[:, -horizon:].std(1), returns[:, -horizon:].mean(1),
            ((x[:, -horizon:, 1] - x[:, -horizon:, 2]) / close[:, -horizon:]).mean(1)])
    for channel in (4, 5):
        for horizon in (5, 20, 60):
            features.append(np.log1p(x[:, -horizon:, channel].mean(1)))
    features.extend([np.log(close[:, -1] / close[:, -20:].mean(1)),
                     np.log(close[:, -1] / close[:, -60:].mean(1)),
                     np.log(close[:, -1] / close[:, -120:].mean(1)),
                     observed.mean(1), stale,
                     ((x[:, -5:, 3] - x[:, -5:, 0]) / close[:, -5:]).mean(1),
                     ((x[:, -20:, 3] - x[:, -20:, 0]) / close[:, -20:]).mean(1)])
    simple = np.column_stack(features)
    assert simple.shape[1] == 32 and scale.shape[1] == 6
    return scale.astype(np.float32), simple.astype(np.float32)


def pool_legs(z, scales, market):
    """Each week is one observation; stocks are an unordered pair of baskets."""
    parts = []
    for basket in (slice(0, 40), slice(40, 50)):
        value = z[:, basket]
        parts.extend([value.mean(1), value.std(1), np.quantile(value, .1, axis=1),
                      np.quantile(value, .9, axis=1)])
    for basket in (slice(0, 40), slice(40, 50)):
        parts.extend([scales[:, basket].mean(1), scales[:, basket].std(1)])
    parts.append(market)
    result = np.concatenate(parts, axis=1).astype(np.float32)
    assert result.shape[1] == 158 and np.isfinite(result).all()
    return result


class DirectionBCE(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(158, 32), nn.GELU(), nn.Linear(32, 1))
