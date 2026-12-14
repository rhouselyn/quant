"""Verbatim small numerical routines from the frozen P6 scripts. Verified against source during publication."""
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

SEEDS = tuple(range(42,47))


SIDES = {"long": (1, 20, 100), "short": (-1, 10, 50)}


def candidates(frame, side, exclude=()):
    known = frame.loc[np.isfinite(frame.score_long) & np.isfinite(frame.score_short)]
    if side == "short":
        liquid = known.loc[np.isfinite(known.amount) & known.amount.gt(0)]
        known = liquid.loc[liquid.amount.rank(pct=True).gt(.6) & liquid.short_ok & ~liquid.symbol.isin(exclude)]
    return known.sort_values(["score_"+side, "symbol"], ascending=[side == "short", True]).head(SIDES[side][2])


def inputs(pool, side, features):
    sign, k, _ = SIDES[side]
    b = sign*pool["score_"+side].to_numpy(float)
    rank = np.arange(1, len(pool)+1)
    boundary = b[min(k, len(b))-1]
    x = np.column_stack([pool[features].to_numpy(float), b, rank/max(len(b), 1), b-boundary])
    assert np.isfinite(x).all(), "Missing contemporaneous features in scored candidate"
    return x, b, rank


def model_for(kind, dim):
    model = nn.Sequential(nn.Linear(dim, 1)) if kind == "linear" else nn.Sequential(
        nn.Linear(dim, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def training_rows(source, features, side):
    cutoff = pd.Timestamp("2018-01-01", tz="Asia/Shanghai")
    rows = []
    for day, frame in source.groupby("date", sort=True):
        assert day < pd.Timestamp("2018-01-01")
        excluded = candidates(frame, "long").symbol.head(20) if side == "short" else ()
        pool = candidates(frame, side, excluded)
        if len(pool) < 2:
            continue
        x, b, rank = inputs(pool, side, features)
        maturity = pd.to_datetime(pool.label_available_at, utc=True)
        valid = pool[side+"_r"].notna().to_numpy() & maturity.lt(cutoff).to_numpy()
        assert not (pool[side+"_r"].notna() & maturity.isna()).any()
        decision = pd.to_datetime(pool.decision_at, utc=True)
        assert (maturity.loc[valid] > decision.loc[valid]).all()
        sign = SIDES[side][0]
        r = sign*pool[side+"_r"].to_numpy(float)
        ix = np.flatnonzero(valid)
        i, j = np.triu_indices(len(ix), 1)
        i, j = ix[i], ix[j]
        delta = r[i]-r[j]
        keep = delta != 0
        i, j, delta = i[keep], j[keep], delta[keep]
        if not len(i):
            continue
        weight = (.1 + np.exp(-abs(rank[i]-SIDES[side][1])/10)
                  + np.exp(-abs(rank[j]-SIDES[side][1])/10))*np.minimum(abs(delta)/.03, 3)
        rows.append(dict(date=day, x=x, b=b, i=i, j=j, y=np.sign(delta), weight=weight))
    assert len(rows) >= 40, f"Only {len(rows)} mature training weeks for {side}"
    return rows


def scale_rows(rows):
    # Each decision week has equal mass in the feature fit as in the loss.
    center = np.mean([r["x"].mean(0) for r in rows], axis=0)
    variance = np.mean([((r["x"]-center)**2).mean(0) for r in rows], axis=0)
    scale = np.maximum(np.sqrt(variance), 1e-6)
    tensor_rows = []
    for r in rows:
        t = {k: torch.as_tensor(v, dtype=torch.long if k in ("i", "j") else torch.float32)
             for k, v in r.items() if k != "date"}
        t["x"] = torch.tensor((r["x"]-center)/scale, dtype=torch.float32)
        tensor_rows.append(t)
    return center, scale, tensor_rows


def loss_for(model, row):
    delta = .25*torch.tanh(model(row["x"]).squeeze(-1))
    q = row["b"]+delta
    loss = (row["weight"]*F.softplus(-row["y"]*(q[row["i"]]-q[row["j"]]))).mean()
    return loss + .01*delta.square().mean()


@torch.no_grad()
def order(pool, side, features, fitted):
    if pool.empty:
        return pool
    x, b, _ = inputs(pool, side, features)
    if fitted is None:
        delta = np.zeros(len(pool))
    else:
        model, center, scale = fitted
        delta = .25*torch.tanh(model(torch.tensor((x-center)/scale, dtype=torch.float32)).squeeze(-1)).numpy()
    assert np.isfinite(delta).all() and np.max(abs(delta)) <= .250001
    return pool.assign(priority=b+delta).sort_values(["priority", "symbol"], ascending=[False, True])


def rank_mean(orders, seed_ids=SEEDS):
    assert len(orders) == len(seed_ids) and len(set(seed_ids)) == len(seed_ids)
    names = pd.Index(sorted(orders[0].symbol))
    assert names.is_unique
    columns = {}
    for seed, order in zip(seed_ids, orders):
        assert order.symbol.is_unique and set(order.symbol) == set(names)
        ranks = pd.Series(np.arange(len(names), dtype=np.int64), index=order.symbol)
        columns[f'rank_{seed}'] = ranks.reindex(names).to_numpy()
    result = pd.DataFrame(columns, index=names)[[f'rank_{seed}' for seed in sorted(seed_ids)]]
    # Sum integer ranks first: seed permutations cannot perturb exact Borda ties.
    result['mean_rank'] = result.sum(axis=1) / (len(orders) * max(len(names)-1, 1))
    result = result.rename_axis('symbol').reset_index()
    return result.sort_values(['mean_rank', 'symbol'], kind='stable').reset_index(drop=True)
