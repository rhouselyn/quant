"""Train an independent industry forecast and compare fixed B0 baskets."""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from torch import nn

from replay_industry_allocation import (
    CATALOG, RISK, ROOT, SPEC, STANDARD, TAPE, metrics, paired, phase_proxy,
    pick_targets, publish, replay, score_members, score_pair, snapshot, tilt,
)


class IndustryAttention(nn.Module):
    def __init__(self, groups, features, width=16):
        super().__init__()
        self.patch = nn.Linear(4 * features, width)
        self.position = nn.Parameter(torch.zeros(8, width))
        self.industry = nn.Parameter(torch.zeros(groups, width))
        self.time = nn.TransformerEncoderLayer(width, 2, 2*width, dropout=0, batch_first=True)
        self.cross = nn.TransformerEncoderLayer(width, 2, 2*width, dropout=0, batch_first=True)
        self.mean = nn.Linear(width, 1)
        nn.init.zeros_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)

    def tokens(self, paths, available):
        n, groups, _, features = paths.shape
        patches = paths.reshape(n * groups, 8, 4 * features)
        encoded = self.time(self.patch(patches) + self.position)[:, -1]
        tokens = encoded.reshape(n, groups, -1) + self.industry
        return self.cross(tokens, src_key_padding_mask=~available)

    def forward(self, paths, available):
        return self.mean(self.tokens(paths, available)).squeeze(-1)[:, :-1]


def panel(directory):
    sessions = pd.read_parquet(directory/"sessions.parquet").set_index("date").sort_index()
    universe = pd.read_csv(directory/"universe.csv").set_index("symbol").industry_id.sort_index()
    stocks = pd.read_parquet(directory/"weekly.parquet", columns=[
        "date", "symbol", "observed", "ret5", "vol20", "vchg"])
    stocks["group"] = stocks.symbol.map(universe)
    assert stocks.group.notna().all()
    group_sizes = universe.value_counts().sort_index()
    observed = stocks.loc[stocks.observed].copy()
    observed["breadth"] = (observed.ret5 > 0).astype(float).where(observed.ret5.notna())
    features = ["ret5", "vol20", "vchg", "breadth"]
    industry = observed.groupby(["date", "group"])[features].mean()
    coverage = observed.groupby(["date", "group"]).size().div(group_sizes, level="group")
    market = observed.groupby("date")[features].mean().assign(
        coverage=observed.groupby("date").size()/len(universe), relative=0.)
    industry["coverage"] = coverage
    industry["relative"] = industry.ret5 - industry.index.get_level_values("date").map(market.ret5)
    cols = [*features, "coverage", "relative"]
    dates, groups = sessions.index, group_sizes.index
    keys = pd.MultiIndex.from_product([dates, groups], names=["date", "group"])
    x = industry[cols].reindex(keys).to_numpy(dtype=float).reshape(len(dates), len(groups), len(cols))
    x = np.concatenate([x, market[cols].reindex(dates).to_numpy(dtype=float)[:, None, :]], axis=1)
    x[~np.isfinite(x)] = np.nan
    labels = pd.read_parquet(directory/"labels.parquet", columns=[
        "date", "symbol", "valid", "ret", "label_available_at"])
    merged = observed[["date", "symbol", "group"]].merge(
        labels, on=["date", "symbol"], how="left", validate="one_to_one")
    assert merged.valid.notna().all()
    merged["simple"] = np.expm1(merged.ret.where(merged.valid))
    grouped = merged.groupby(["date", "group"])
    complete = grouped.simple.count().eq(grouped.size())
    y = np.log1p(grouped.simple.mean().where(complete)).reindex(keys).to_numpy().reshape(len(dates),len(groups))
    maturity = grouped.label_available_at.max().where(complete).groupby("date").max().reindex(dates)
    assert (maturity.dropna() > sessions.loc[maturity.notna(), "decision_at"]).all()
    windows = np.lib.stride_tricks.sliding_window_view(x, 32, axis=0).transpose(0, 1, 3, 2).copy()
    available = np.isfinite(windows[:, :, -1, 0])
    available[:, -1] = True  # market token also represents a wholly missing market week
    return dates[31:], windows, available, y[31:], maturity.iloc[31:], universe


def fit(x, available, y, train, evaluate, capture=None, width=16):
    torch.manual_seed(42)
    assert not np.intersect1d(train, evaluate).size and train.max() < evaluate.min()
    mean = np.nanmean(x[train], axis=(0, 1, 2))
    std = np.maximum(np.nanstd(x[train], axis=(0, 1, 2)), 1e-6)
    z = np.concatenate([np.nan_to_num((x-mean)/std), np.isfinite(x)], axis=-1)
    mask = np.isfinite(y) & available[:, :-1]
    count = mask[train].sum(0)
    center = np.where(mask[train], y[train], 0.).sum(0) / (count + 25)
    residual = np.where(mask, y-center, 0.)
    cov = residual[train].T @ residual[train]/len(train)
    cov = .5*cov + .5*np.diag(np.diag(cov)) + np.eye(len(center))*1e-5
    initial = np.broadcast_to(center, (len(evaluate),len(center)))
    # Same time window and all industry inputs, compressed into four trailing averages for Ridge.
    summary = np.concatenate([z[:, :, -k:].mean(axis=2).reshape(len(x), -1) for k in (1,4,12,32)], axis=1)
    ridge = initial.copy()
    for g in range(len(center)):
        keep = train[mask[train,g]]
        if len(keep) >= 40:
            ridge[:,g] += Ridge(alpha=100).fit(summary[keep], residual[keep,g]).predict(summary[evaluate])
    precision = np.zeros((len(train),len(center),len(center)), dtype=np.float32)
    for row, m in enumerate(mask[train]):
        take = np.ix_(m,m)
        precision[row][take] = np.linalg.solve(cov[take], np.eye(m.sum()))
    tx = torch.from_numpy(z[train].astype(np.float32))
    tm = torch.from_numpy(available[train])
    ty = torch.from_numpy(residual[train].astype(np.float32))
    tp = torch.from_numpy(precision)
    model = IndustryAttention(z.shape[1], z.shape[-1], width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    losses = []
    for epoch in range(1,13):
        total = 0.
        for idx in torch.randperm(len(tx)).split(32):
            error = model(tx[idx], tm[idx]) - ty[idx]
            loss = .5 * torch.einsum("bi,bij,bj->b", error, tp[idx], error).mean()
            assert torch.isfinite(loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach())*len(idx)
        losses.append(dict(epoch=epoch,train_quad=total/len(tx)))
    with torch.no_grad():
        attention = initial + model(torch.from_numpy(z[evaluate].astype(np.float32)),
                                    torch.from_numpy(available[evaluate])).numpy()
        if capture is not None:
            capture.update(model=model, inputs=z.astype(np.float32),losses=losses)
    return dict(base=initial, ridge=ridge, attention=attention), cov


def calibration(means, realized, available):
    def center(x):
        count = np.isfinite(x).sum(axis=1, keepdims=True)
        return x - np.nansum(x, axis=1, keepdims=True)/np.maximum(count, 1)
    coefficients = {}
    for arm in ("ridge","attention"):
        valid = np.isfinite(realized) & available
        delta = center(np.where(valid, means[arm] - means["base"], np.nan))
        target = center(np.where(valid, realized - means["base"], np.nan))
        coefficients[arm] = float(np.clip(np.nansum(delta*target) /
                                          max(np.nansum(delta**2), 1e-12), 0, 1))
    return coefficients


def main(out, width=16):
    val, hist = (STANDARD/"snapshots"/phase for phase in ("validation", "history"))
    manifests = [snapshot(d) for d in (val,hist)]
    dates, x, available, y, maturity, universe = panel(hist)
    rd, rx, ra, ry, rm, ru = panel(val)
    common = len(rd)
    pd.testing.assert_index_equal(rd, dates[:common])
    pd.testing.assert_series_equal(ru, universe)
    np.testing.assert_allclose(rx, x[:common], equal_nan=True)
    np.testing.assert_array_equal(ra, available[:common])
    prefix = rd < pd.Timestamp("2018-01-01")
    np.testing.assert_allclose(ry[prefix], y[:common][prefix], equal_nan=True)
    assert rm[prefix].equals(maturity.iloc[:common][prefix])
    stop = dates.searchsorted("2018-01-01") - 5
    train = np.flatnonzero((np.arange(len(dates)) < stop) & (maturity < pd.Timestamp("2018-01-01", tz="Asia/Shanghai"))
                           & (np.isfinite(y) & available[:, :-1]).any(axis=1))
    assert len(train) > 400 and train.max() < stop
    cal_rows = train[-200:]
    calibration_predictions = {arm: [] for arm in ("base","ridge","attention")}
    for fold in np.split(cal_rows, 2):
        cutoff = dates[fold[0]].tz_localize("Asia/Shanghai")
        prefix = train[(train < fold[0]-5) & (maturity.iloc[train] < cutoff).to_numpy()]
        predicted, cov = fit(x, available, y, prefix, fold, width=width)
        for arm, loc in predicted.items():
            calibration_predictions[arm].append(np.expm1(loc + np.diag(cov)/2))
    shrink = calibration({k:np.concatenate(v) for k,v in calibration_predictions.items()},
                         np.expm1(y[cal_rows]), available[cal_rows,:-1])
    print(f"Training anchors {len(train)} through {dates[train[-1]].date()}, shrinkage {shrink}", flush=True)
    evaluate = np.flatnonzero(dates >= pd.Timestamp("2018-01-01"))
    state = {}
    means, cov = fit(x, available, y, train, evaluate, capture=state, width=width)
    groups = universe.unique()
    groups = np.sort(groups)
    forecasts = {arm:pd.DataFrame(loc, index=dates[evaluate], columns=groups) for arm,loc in means.items()}
    risk = pd.read_parquet(RISK, columns=["date","symbol","ewma"]).set_index(["date","symbol"]).ewma
    r = next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"]=="B0")
    spec = (*[ROOT/r[k] for k in ("run","validation_scores","lock","test_scores")], r)
    proxies = [phase_proxy(d,m,TAPE,TAPE.with_name("eligibility.parquet"),phase=p)
               for d,m,p in zip((val,hist),manifests,("validation","test"))]
    members,_ = score_members([spec], *manifests, TAPE, proxies[0][2])
    lock,scores = next(iter(members.values()))
    assert lock["long_epochs"] == [1,2,3]
    archived = pd.read_parquet(ROOT/"outputs/kit_risk_replay_v1/weekly.parquet")
    prediction_rows, results, contrasts, weekly = [], [], [], []
    for phase,(frame,schedule,_) in zip(("validation","test"),proxies):
        days = pd.DatetimeIndex(schedule.date)
        assert len(days) == (153 if phase=="validation" else 297)
        index = dates.get_indexer(days)
        assert (index>=0).all()
        source = score_pair(frame,scores[phase]["long"],scores[phase]["short"],schedule)
        targets = {}
        for day, data in source.groupby("date"):
            intended = pick_targets(data,*SPEC)
            assert len(intended) == 20
            stocks = [symbol for _,symbol in intended]
            g = universe.loc[stocks]
            q0 = g.value_counts().sort_index()/20
            ewma = risk.loc[day].reindex(stocks).groupby(g).agg(lambda a:a.mean(skipna=False))
            anchor = tilt(q0,-np.log(ewma.where(ewma.gt(0))),1.)
            valid = pd.Series(available[dates.get_loc(day),:-1],index=groups)
            base = np.expm1(forecasts["base"].loc[day] + np.diag(cov)/2)
            weights = {"risk":anchor}
            for arm in shrink:
                predicted = np.expm1(forecasts[arm].loc[day] + np.diag(cov)/2)
                weights[arm] = tilt(anchor,shrink[arm]*(predicted-base).reindex(q0.index).where(valid),.02)
            targets[day] = {}
            for arm,q in weights.items():
                delta = q-q0
                q = q0 + delta * min(1., .05/max(delta.abs().max(),1e-12))
                targets[day][arm] = {key:w*q[g[key[1]]]/q0[g[key[1]]] for key,w in intended.items()}
        for arm, predicted in forecasts.items():
            for day,i in zip(days,index):
                mask = np.isfinite(y[i]) & available[i,:-1]
                c = cov[np.ix_(mask,mask)]
                loc = predicted.loc[day].to_numpy()[mask]
                err = y[i,mask]-loc
                nll = .5*(len(err)*np.log(2*np.pi)+np.linalg.slogdet(c)[1]+err@np.linalg.solve(c,err))
                actual = np.expm1(y[i,mask])
                estimate = np.expm1(loc+np.diag(c)/2)
                prediction_rows.append(dict(phase=phase,arm=arm,date=day,groups=len(err),joint_nll=nll,
                                            mse=np.mean((actual-estimate)**2) if len(err) else np.nan))
        for fee in (10,30):
            books = {}
            for arm in ("b0","risk","ridge","attention"):
                book,events = replay(source,days,SPEC,cost_bps=fee,reweight=None if arm=="b0" else
                                     lambda day,_:targets[day][arm])
                case = dict(phase=phase,arm=arm,trade_bps=fee)
                if arm=="b0":
                    old = archived.query("phase == @phase and arm == 'b0' and trade_bps == @fee and missing_penalty == 0")
                    np.testing.assert_allclose(book.net,old.set_index("date").loc[days].net,atol=1e-12,rtol=0)
                    fills = events[["date","symbol"]].assign(filled=events.filled.gt(0))
                else:
                    pd.testing.assert_frame_equal(fills,events[["date","symbol"]].assign(filled=events.filled.gt(0)))
                results.append(dict(**case,**metrics(book)))
                weekly.append(book.assign(**case))
                for ctrl in books:
                    contrasts.append(dict(**case,control=ctrl,**paired(book.net.to_numpy(),books[ctrl].net.to_numpy())))
                books[arm] = book
        print(f"{phase}: replayed {len(days)} weeks",flush=True)

    def save(stage):
        for name,data in [("metrics",results),("paired",contrasts),("prediction_metrics",prediction_rows)]:
            pd.DataFrame(data).to_csv(stage/f"{name}.csv",index=False)
        pd.concat(weekly).to_parquet(stage/"weekly.parquet",index=False)
        np.savez_compressed(stage/"forecast.npz",covariance=cov,dates=dates[evaluate].to_numpy(),
                            groups=groups,available=available[evaluate,:-1],**means)
        pd.DataFrame(state["losses"]).to_csv(stage/"training_loss.csv",index=False)
        torch.save(state["model"].state_dict(),stage/"attention.pt")
        (stage/"fit.json").write_text(json.dumps(dict(shrinkage=shrink, train_weeks=len(train),
                                                   width=width, train_end=str(dates[train[-1]].date()))),encoding="utf-8")
    publish(out,save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--width",type=int,choices=(16,64),default=16)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main((ROOT/args.out).resolve(),args.width)
