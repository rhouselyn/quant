"""Hard industry filters using frozen forecasts and the original execution proxy."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from replay_industry_allocation import (
    CATALOG, ROOT, STANDARD, TAPE, metrics, paired, phase_proxy, publish, replay,
    score_members, score_pair, snapshot,
)
from eval_weekly_architecture import pick_targets

OUT = ROOT/"outputs"
SPEC = (20,10,.5,.5)
BORROW = .0835
KEYS = ["date","group"]
SHAPES = (("b0_3x3",3,3,False),("b0_5x5",5,5,False),("all_3x3",3,3,True))
ALLOCATION_SIGNALS = ["p6_industry","p6_selected","industry_ridge","selected_ridge","industry_plus_residual",
                      "absolute_logit_p","relative_logit_p","relative_magnitude","risk"]


def load_signals():
    alloc = pd.read_parquet(OUT/"industry_allocation_v1/report/signals.parquet")
    signals = alloc.set_index(KEYS)[ALLOCATION_SIGNALS].rename(columns={"risk":"low_volatility"})
    signals["low_volatility"] *= -1
    for width,directory in [(16,"industry_mlp_v1"),(64,"industry_mlp_width64_v1")]:
        f = pd.read_parquet(OUT/directory/"report/forecasts.parquet").set_index(KEYS)
        pd.testing.assert_index_equal(f.index,signals.index)
        signals[f"mlp_{width}"] = f.mlp
        if width==16:
            signals["embedding_ridge"] = f.ridge
        else:
            pd.testing.assert_series_equal(signals.embedding_ridge,f.ridge,check_names=False,check_exact=True)
    with np.load(OUT/"industry_attention_v1/report/forecast.npz") as f:
        for key,name in [("base","train_mean"),("ridge","path_ridge"),("attention","attention")]:
            values = np.expm1(f[key]+np.diag(f["covariance"])/2)
            if key!="base":
                values -= np.expm1(f["base"]+np.diag(f["covariance"])/2)
            s = pd.DataFrame(values,index=f["dates"],columns=f["groups"]).stack()
            signals[name] = s.reindex(signals.index)
    assert signals.index.is_unique and len(signals.columns)==15
    return signals.replace([np.inf,-np.inf],np.nan)


def industry_books(frame, signal, k, l, all_stocks):
    signal = signal.dropna().sort_index().sort_values(ascending=False,kind="stable")
    if len(signal)<k+l:
        return {},None
    top,bottom = signal.index[:k],signal.index[-l:]
    assert top.intersection(bottom).empty
    longs = frame.loc[frame.group.isin(top)]
    shorts = frame.loc[frame.group.isin(bottom)&frame.eligible_short]
    if not all_stocks:
        longs = longs.sort_values(["score_long","symbol"],ascending=[False,True]).head(SPEC[0])
        shorts = shorts.sort_values(["score_short","symbol"]).head(SPEC[1])
    picks = {}
    for side,stocks,slots,budget in [(1,longs,SPEC[0],SPEC[2]),(-1,shorts,SPEC[1],SPEC[3])]:
        if len(stocks):
            weight = budget/(len(stocks) if all_stocks else slots)
            picks.update({(side,s):weight for s in stocks.symbol})
            assert sum(w for (s,_),w in picks.items() if s==side)<=budget+1e-12
    assert len(picks)==len({s for _,s in picks})
    return picks,(top.tolist(),bottom.tolist())


def leg_contributions(book,events):
    fills = events.loc[events.filled.gt(0)]
    sides = []
    for side in (1,-1):
        holdings = fills.loc[fills.side.eq(side)]
        w = holdings.pivot(index="date",columns="symbol",values="filled").reindex(book.index).fillna(0.)
        r = holdings.pivot(index="date",columns="symbol",values="asset_r").reindex_like(w).fillna(0.)
        gross = (side*w*r).sum(axis=1)
        last = w.mul(1+r).div(1+book.net,axis=0).shift().fillna(0.)
        turnover = (w-last).abs().sum(axis=1)
        sides.append((gross,turnover))
    return sides


def main(out):
    data = pd.DataFrame(dict(symbol=list("abcd"),group=range(4),score_long=[1,2,3,4],
                             score_short=[1,2,3,4],eligible_short=True))
    sample, order = industry_books(data,pd.Series([1,2,3,4]),1,1,True)
    assert sample=={(1,"d"):.5,(-1,"a"):.5} and order==([3],[0])
    assert industry_books(data,pd.Series([1,2,3,4]),3,2,False)[0]=={}
    signals = load_signals()
    val,hist = [STANDARD/"snapshots"/n for n in ("validation","history")]
    manifests = [snapshot(d) for d in (val,hist)]
    proxies = [phase_proxy(d,m,TAPE,TAPE.with_name("eligibility.parquet"),phase=p)
               for d,m,p in zip((val,hist),manifests,("validation","test"))]
    r = next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"]=="B0")
    spec = [Path(r[k]) for k in ("run","validation_scores","lock","test_scores")]
    members,_ = score_members([(*spec,r)],*manifests,TAPE,proxies[0][2])
    lock,scores = next(iter(members.values()))
    assert lock["long_epochs"]==[1,2,3] and lock["short_epochs"]==[6,7,8]
    archive = pd.read_parquet(OUT/"kit_transfer_v1/report/weekly.parquet")
    rows, comparisons, weekly, orders = [], [], [], []
    for phase,directory,(frame,schedule,_) in zip(("validation","test"),(val,hist),proxies):
        dates = pd.DatetimeIndex(schedule.date)
        assert len(dates)==(153 if phase=="validation" else 297)
        source = score_pair(frame,scores[phase]["long"],scores[phase]["short"],schedule)
        universe = pd.read_csv(directory/"universe.csv").set_index("symbol").industry_id
        candidates = {}
        for day,g in source.groupby("date"):
            g = g.loc[np.isfinite(g.score_long)&np.isfinite(g.score_short)].copy()
            liquid = g.amount.where(np.isfinite(g.amount)&g.amount.gt(0)).rank(pct=True).gt(.6)
            candidates[day] = g.assign(group=g.symbol.map(universe),eligible_short=liquid&g.short_ok)
            active = {universe[s] for _,s in pick_targets(g,20,0,1.,0.)}
            assert active==set(signals.loc[day].index)
        baseline = {}
        for fee in (10,30):
            book,events = replay(source,dates,SPEC,cost_bps=fee,borrow_ann=BORROW)
            expected = archive.query("portfolio == 'research_B0_F0_s42_a1' and book == 'LS50' and phase == @phase "
                                     "and trade_bps == @fee and borrow_annual == @BORROW and missing_penalty == 0")
            np.testing.assert_allclose(book.net,expected.set_index("date").loc[dates].net,atol=1e-12,rtol=0)
            baseline[fee] = book.set_index("date")
        for variant,k,l,all_stocks in SHAPES:
            selected,active = {},{}
            for arm in signals:
                selected[arm],active[arm] = {},[]
                for day,tape in candidates.items():
                    targets,order = industry_books(tape,signals.loc[day,arm],k,l,all_stocks)
                    selected[arm][day] = targets
                    if order is not None:
                        active[arm].append(day)
                        orders.append(dict(phase=phase,date=day,variant=variant,arm=arm,
                                           long_groups=order[0],short_groups=order[1],
                                           target_long_n=sum(s==1 for s,_ in targets),
                                           target_short_n=sum(s==-1 for s,_ in targets)))
            common = dates[dates.isin(set.intersection(*(set(v) for v in active.values())))]
            assert len(common)>=16
            for arm,targets in {"b0":None,**selected}.items():
                for fee in (10,30):
                    if targets is None:
                        book,events = replay(source,dates,SPEC,cost_bps=fee,borrow_ann=BORROW)
                    else:
                        book,events = replay(source,dates,SPEC,cost_bps=fee,borrow_ann=BORROW,
                                              target_picker=lambda rows,*_:targets[rows.date.iloc[0]])
                    book = book.set_index("date")
                    (lg,lt),(sg,st) = leg_contributions(book,events)
                    book["long_net"] = lg-lt*fee/1e4
                    book["short_net"] = sg-st*fee/1e4-book.borrow_cost
                    np.testing.assert_allclose(book.long_net+book.short_net,book.net,atol=1e-12,rtol=0)
                    case = dict(phase=phase,variant=variant,arm=arm,trade_bps=fee)
                    weekly.append(book.assign(**case).reset_index())
                    for coverage,days in [("all",dates),("common",common)]:
                        v = book.loc[days]
                        meta = dict(**case,coverage=coverage,weeks=len(days),
                                    signal_weeks=len(active.get(arm,dates)),short_weeks=int(v.short_w.gt(0).sum()))
                        rows.append(dict(**meta,**{k:x for k,x in metrics(v.reset_index()).items() if k!="weeks"},
                                         long_bps=v.long_net.mean()*1e4,short_bps=v.short_net.mean()*1e4))
                        if arm!="b0":
                            comparisons.append(dict(**meta,**paired(v.net.to_numpy(),baseline[fee].loc[days].net.to_numpy())))
            print(f"{phase} {variant}: {len(common)} common weeks, {len(signals.columns)} signals",flush=True)

    def save(stage):
        pd.DataFrame(rows).to_csv(stage/"metrics.csv",index=False)
        pd.DataFrame(comparisons).to_csv(stage/"paired.csv",index=False)
        pd.concat(weekly,ignore_index=True).to_parquet(stage/"weekly.parquet",index=False)
        pd.DataFrame(orders).to_parquet(stage/"orders.parquet",index=False)
    publish(out,save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        main(args.out.resolve())
