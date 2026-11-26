"""Transfer the step-10 projection freeze to industry selection on B0."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.special import expit
from threadpoolctl import threadpool_limits

from attention_followup import LegPool
from dataset_allocation import SEEDS, fit_head
from quant_mvp.financial_return import build_model
from quant_mvp.hierarchy_data import arrays
from replay_industry_tails import leg_contributions
from replay_kit_risk import tail_mean
from replay_longshort_prediction import (
    CATALOG, ROOT, STANDARD, TAPE, metrics, paired, phase_proxy, pick_targets,
    publish, replay, score_members, score_pair, snapshot,
)


SPEC = (40, 10, .5, .5)
MODES = ("freeze10", "joint")
GRID = tuple(product(range(5, 11), range(1, 6)))


class IndustryPool(LegPool):
    def __init__(self):
        super().__init__(two_queries=False)

    def pool(self, projected):
        # Linear projection commutes with averaging within each of the two slots.
        return projected

    def forward(self, x, mask):
        return super().forward(x).squeeze(1)


def candidates(frame):
    known = frame.loc[np.isfinite(frame.score_long) & np.isfinite(frame.score_short)]
    long = known.sort_values(["score_long", "symbol"], ascending=[False, True]).head(100)
    liquid = known.loc[np.isfinite(known.amount) & known.amount.gt(0)]
    pool = liquid.loc[liquid.amount.rank(pct=True).gt(.6) & liquid.short_ok
                      & ~liquid.symbol.isin(long.symbol.head(40))]
    return long, pool.sort_values(["score_short", "symbol"]).head(50)


def orders(pools, long_groups=None, short_groups=None, caps=(40, 10)):
    long, short = pools
    if long_groups is not None:
        long = long.loc[long.group.isin(long_groups)]
    long = long.symbol.head(caps[0])
    if short_groups is not None:
        short = short.loc[short.group.isin(short_groups)]
    short = short.loc[~short.symbol.isin(long)].symbol.head(caps[1])
    assert not set(long).intersection(short)
    return {(1, s): .5/40 for s in long} | {(-1, s): .5/10 for s in short}


@torch.inference_mode()
def extract(directory, run, cfg, source, schedule):
    preprocessing = json.loads((run/"preprocessing.json").read_text(encoding="utf-8"))
    cfg = dict(cfg, cache_path=str(directory/"weekly.parquet"), market_path=str(directory/"market_features.csv"),
               universe_path=str(directory/"universe.csv"), scores_only=True, frozen_preprocessing=preprocessing)
    data = arrays(cfg)
    model = build_model(cfg, data[8], data[9]).eval()
    model.load_state_dict(torch.load(run/"epoch_3.pt", map_location="cpu", weights_only=True))
    features, available = data[0], data[4]
    dates, symbols = pd.DatetimeIndex(data[6]), pd.Index(data[7])
    groups = pd.read_csv(directory/"universe.csv").set_index("symbol").industry_id
    maturity = schedule.set_index("date").label_available_at
    pools, rows = {}, []
    for day, g in source.groupby("date"):
        long, short = candidates(g)
        pools[day] = tuple(p[["symbol"]].assign(group=p.symbol.map(groups)) for p in (long, short))
        assert len(long) == 100 and len(short) <= 50
        assert orders(pools[day]) == pick_targets(g, *SPEC)
        names = pd.Index(pd.concat([long.symbol, short.symbol]).unique())
        indices, t = symbols.get_indexer(names), dates.get_loc(day)
        assert (indices >= 0).all() and available[t, indices].all()
        patches = features[t-cfg["lookback"]+1:t+1, indices].transpose(1, 0, 2)
        enc = model.encode(torch.from_numpy(patches[None]))[0].numpy()
        embedding = pd.DataFrame(enc, index=names)
        for side, p in zip(("long", "short"), (long, short)):
            if p.empty:
                continue
            p = p.assign(group=p.symbol.map(groups))
            assert p.group.notna().all()
            ref = embedding.loc[p.symbol].to_numpy().mean(axis=0)
            returns = p[side+"_r"]
            known = returns.notna().mean() >= .95
            market = returns.fillna(0.).mean()
            mature = max(maturity.loc[day], p.label_available_at.max()) if returns.notna().any() else maturity.loc[day]
            assert mature > p.decision_at.iloc[0]
            for group, sector in p.groupby("group"):
                r = sector[side+"_r"]
                rel = r.fillna(0.).mean()-market if known and r.notna().mean() >= .95 else np.nan
                x = np.stack([np.r_[embedding.loc[sector.symbol].to_numpy().mean(axis=0), 1.],
                              np.r_[ref, -1.]]).astype(np.float32)
                rows.append(dict(date=day, decision_at=p.decision_at.iloc[0], mature_at=mature, side=side,
                                 group=group, names=len(sector), relative_return=rel, x=x))
    return pd.DataFrame(rows), pools


def prepare_fit(available, cutoff):
    dates = pd.Index(available.date.unique()).sort_values()
    assert len(dates) >= 40 and available.mature_at.lt(cutoff).all()
    # Keep the training labels prior to the first inner decision.
    inner_start = dates[int(len(dates)*.8)]
    boundary = available.loc[available.date.eq(inner_start), "decision_at"].iloc[0]
    train = np.flatnonzero(available.date.lt(inner_start) & available.mature_at.lt(boundary))
    inner = np.flatnonzero(available.date.ge(inner_start))
    assert len(train)>0 and len(inner)>0 and not np.intersect1d(train,inner).size
    x = np.stack(available.x)
    center, scale = x[train].mean(axis=(0, 1)), x[train].std(axis=(0, 1))+1e-6
    x = torch.from_numpy((x-center)/scale)
    mask = torch.ones(x.shape[:2], dtype=torch.bool)
    weights = np.zeros(len(x), dtype=np.float32)
    for ix in (train, inner):
        count = available.iloc[ix].groupby("date").date.transform("size").to_numpy()
        w = 1/count
        weights[ix] = w/w.mean()
    return x, mask, train, inner, center, scale, weights


def fit_industries(available, cutoff, side, losses, selections, *, target_column="relative_return"):
    x, mask, train, inner, center, scale, weights = prepare_fit(available,cutoff)
    r = available[target_column].to_numpy()
    target = (r > 0).astype(np.float32)
    positive = target[train].astype(bool)
    assert positive.any() and not positive.all()
    lo = np.average(r[train][~positive], weights=weights[train][~positive])
    hi = np.average(r[train][positive], weights=weights[train][positive])
    ensemble = {mode: [] for mode in MODES}
    for seed in SEEDS:
        traces = {}
        for mode in MODES:
            _, state, selection, trace = fit_head(
                x, mask, train, inner, target, np.zeros(len(x), dtype=bool), seed=seed,
                freeze=mode=="freeze10", model_factory=IndustryPool, sample_weight=torch.from_numpy(weights))
            net = IndustryPool().eval()
            net.load_state_dict(state)
            ensemble[mode].append(net)
            selections.append(dict(cutoff=cutoff, side=side, mode=mode, fit_weeks=available.iloc[train].date.nunique(),
                                   inner_weeks=available.iloc[inner].date.nunique(), **selection))
            losses.extend((cutoff, side, mode, seed, *row) for row in trace)
            traces[mode] = trace
        assert traces["freeze10"][:10] == traces["joint"][:10]
    return center, scale, lo, hi, ensemble


def predict(phase, dates, rows, train, cutoff, losses, selections):
    parts, state = [], {}
    for side in ("long", "short"):
        history = train.loc[train.side.eq(side)]
        current = rows.loc[rows.side.eq(side)]
        fitted, last_fit = None, -13
        for i, day in enumerate(dates):
            deadline = cutoff.loc[day]
            if i-last_fit >= 13 and (phase=="validation" or fitted is None):
                mature = history.loc[history.mature_at.lt(deadline)]
                if mature.date.nunique() >= 40:
                    fitted = fit_industries(mature, deadline, side, losses, selections)
                    last_fit = i
                    print(f"{phase}: fitted {side} at {day.date()}, {mature.date.nunique()} mature weeks", flush=True)
            day_rows = current.loc[current.date.eq(day)].drop(columns="x").copy()
            for mode in MODES:
                day_rows[mode] = np.nan
                day_rows[mode+"_prob"] = np.nan
            if fitted is not None and not day_rows.empty:
                center, scale, lo, hi, ensemble = fitted
                x = torch.from_numpy((np.stack(current.loc[day_rows.index, "x"])-center)/scale)
                with torch.inference_mode():
                    for mode, models in ensemble.items():
                        p = expit(np.mean([net(x, None).numpy() for net in models], axis=0))
                        day_rows[mode+"_prob"] = p
                        day_rows[mode] = lo+(hi-lo)*p
            parts.append(day_rows)
        if phase == "test":
            center, scale, lo, hi, models = fitted
            state[side] = dict(center=torch.from_numpy(center), scale=torch.from_numpy(scale),
                               lo=float(lo), hi=float(hi), heads={mode: [net.state_dict() for net in nets]
                                                                 for mode, nets in models.items()})
    return pd.concat(parts, ignore_index=True), state


def target_maps(forecast, pools):
    targets = {"b0": {day: orders(pool) for day, pool in pools.items()}}
    choices = []
    for (day, side), g in forecast.groupby(["date", "side"]):
        ordered = g.sort_values("group")
        for mode in MODES:
            rank = ordered.dropna(subset=[mode]).sort_values(mode, ascending=side=="short", kind="stable")
            if not rank.empty:
                choices.append(pd.DataFrame(dict(date=day, side=side, mode=mode, group=rank.group,
                                                 rank=np.arange(1,len(rank)+1))))
    ranks = pd.concat(choices, ignore_index=True)
    ranked = {(day, side, mode): g.group.tolist() for (day, side, mode), g
              in ranks.groupby(["date", "side", "mode"], sort=False)}
    for k, l in GRID:
        for mode in MODES:
            arm = f"{mode}_{k}x{l}"
            targets[arm] = {}
            for day, pool in pools.items():
                longs = ranked.get((day, "long", mode))
                shorts = ranked.get((day, "short", mode))
                targets[arm][day] = orders(pool, None if longs is None else longs[:k],
                                          None if shorts is None else shorts[:l])
        ref = targets[f"freeze10_{k}x{l}"]
        targets[f"matched_{k}x{l}"] = {day: orders(pool, caps=(sum(s==1 for s,_ in ref[day]),
                                                              sum(s==-1 for s,_ in ref[day])))
                                      for day, pool in pools.items()}
    return targets, ranks


def run_books(source, dates, targets, phase, weekly, stats, comparisons):
    # Restrict to the union of names actually targeted; the shared ledger reads only these quotes.
    keys = pd.DataFrame([(day,s) for day in dates for s in
                         {s for target in targets.values() for _,s in target[day]}], columns=["date","symbol"])
    source = source.merge(keys, on=["date","symbol"], validate="one_to_one")
    assert source.date.nunique() == len(dates)
    for fee, borrow in ((10,.0835),(30,.12)):
        books = {}
        for arm, positions in targets.items():
            book, events = replay(source, dates, SPEC, cost_bps=fee, borrow_ann=borrow,
                                  target_picker=lambda g,*_: positions[g.date.iloc[0]])
            book = book.set_index("date")
            if events.empty:
                raise ValueError(f"no covered events for {arm}")
            (lg, lt), (sg, st) = leg_contributions(book, events)
            book["long_net"] = lg-lt*fee/1e4
            book["short_net"] = sg-st*fee/1e4-book.borrow_cost
            np.testing.assert_allclose(book.long_net+book.short_net, book.net, atol=1e-12, rtol=0)
            case = dict(phase=phase, arm=arm, trade_bps=fee)
            books[arm] = book
            weekly.append(book.assign(**case).reset_index())
            stats.append(dict(**case, **metrics(book.reset_index()), tail10_bps=tail_mean(book.net.to_numpy())*1e4,
                              long_bps=book.long_net.mean()*1e4, short_bps=book.short_net.mean()*1e4,
                              long_tail10_bps=tail_mean(book.long_net.to_numpy())*1e4,
                              short_tail10_bps=tail_mean(book.short_net.to_numpy())*1e4,
                              intended_long=(book.intended_n-book.intended_short_n).mean(),
                              intended_short=book.intended_short_n.mean()))
        for arm, book in books.items():
            refs = ["b0"] if arm!="b0" else []
            if arm.startswith("freeze10_"):
                ref = arm.split("_", 1)[1]
                refs.extend([f"joint_{ref}", f"matched_{ref}"])
                match = books[f"matched_{ref}"]
                pd.testing.assert_series_equal(book.intended_short_n, match.intended_short_n)
                pd.testing.assert_series_equal(book.intended_n, match.intended_n)
            for ref in refs:
                comparisons.append(dict(phase=phase, arm=arm, trade_bps=fee, control=ref,
                                        **paired(book.net.to_numpy(), books[ref].net.to_numpy())))
        print(f"{phase}: replayed {len(books)} arms at {fee} bp", flush=True)


def main(out):
    dirs = [STANDARD/"snapshots"/p for p in ("validation", "history")]
    phases = ("validation", "test")
    manifests = [snapshot(d) for d in dirs]
    proxies = [phase_proxy(d,m,TAPE,TAPE.with_name("eligibility.parquet"),phase=p)
               for d,m,p in zip(dirs,manifests,phases)]
    member = next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"]=="B0")
    paths = [Path(member[k]) for k in ("run", "validation_scores", "lock", "test_scores")]
    members, _ = score_members([(*paths,member)],*manifests,TAPE,proxies[0][2])
    lock, scores = next(iter(members.values()))
    assert lock["long_epochs"]==[1,2,3] and lock["short_epochs"]==[6,7,8]
    cfg = yaml.safe_load((paths[0]/"config.yaml").read_text(encoding="utf-8"))
    forecasts, selections, losses, stats, weeks, comparisons, ranks, candidate_lists = [], [], [], [], [], [], [], []
    train, state = None, None
    for phase, directory, (frame,schedule,_) in zip(phases,dirs,proxies):
        dates = pd.DatetimeIndex(schedule.date)
        assert len(dates)==(153 if phase=="validation" else 297)
        source = score_pair(frame,scores[phase]["long"],scores[phase]["short"],schedule)
        rows, pools = extract(directory,paths[0],cfg,source,schedule)
        print(f"{phase}: extracted {len(rows)} industry-candidate representations", flush=True)
        candidate_lists.append(pd.concat([
            p.assign(phase=phase,date=day,side=side,rank=np.arange(1,len(p)+1))
            for day, parts in pools.items() for side,p in zip(("long","short"), parts)
        ], ignore_index=True))
        if phase=="validation":
            train = rows.dropna(subset=["relative_return"])
        forecast, state = predict(phase,dates,rows,train,schedule.set_index("date").decision_at,losses,selections)
        forecasts.append(forecast.assign(phase=phase))
        targets, selected_ranks = target_maps(forecast,pools)
        ranks.append(selected_ranks.assign(phase=phase))
        run_books(source,dates,targets,phase,weeks,stats,comparisons)

    def save(stage):
        for name,data in (("metrics",stats),("paired",comparisons),("selection",selections)):
            pd.DataFrame(data).to_csv(stage/f"{name}.csv",index=False)
        pd.DataFrame(losses,columns=["cutoff","side","mode","seed","step","train_bce","inner_bce"]).to_csv(
            stage/"training_loss.csv",index=False)
        combined = pd.concat(weeks,ignore_index=True)
        assert len(combined)==450*2*(1+3*len(GRID))
        assert not combined.duplicated(["phase","date","arm","trade_bps"]).any()
        for name, parts in (("weekly",[combined]),("forecasts",forecasts),("industry_ranks",ranks),
                            ("candidates",candidate_lists)):
            pd.concat(parts,ignore_index=True).to_parquet(stage/f"{name}.parquet",index=False)
        torch.save(state,stage/"heads.pt")
    publish(out,save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        main(parser.parse_args().out.resolve())
