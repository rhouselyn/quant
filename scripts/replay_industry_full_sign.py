"""Full-cross-section industry direction classification and hindsight replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.special import expit
from threadpoolctl import threadpool_limits

from quant_mvp.financial_return import build_model
from quant_mvp.hierarchy_data import arrays
from replay_industry_freeze10 import MODES, SPEC, fit_industries
from replay_industry_tails import leg_contributions
from replay_kit_risk import tail_mean
from replay_longshort_prediction import (
    CATALOG, ROOT, STANDARD, TAPE, metrics, paired, phase_proxy, pick_targets, publish,
    replay, score_members, score_pair, snapshot,
)


@torch.inference_mode()
def cross_section(directory, run, cfg, source, schedule, device):
    preprocessing = json.loads((run/"preprocessing.json").read_text(encoding="utf-8"))
    cfg = dict(cfg, cache_path=str(directory/"weekly.parquet"), market_path=str(directory/"market_features.csv"),
               universe_path=str(directory/"universe.csv"), scores_only=True, frozen_preprocessing=preprocessing)
    data = arrays(cfg)
    model = build_model(cfg, data[8], data[9]).eval()
    model.load_state_dict(torch.load(run/"epoch_3.pt", map_location="cpu", weights_only=True))
    model.to(device)
    features, available = data[0], data[4]
    dates = pd.DatetimeIndex(data[6])
    symbols = pd.Index(data[7])
    maturity = schedule.set_index("date").label_available_at
    rows = []
    for day, frame in source.groupby("date"):
        t = dates.get_loc(day)
        idx = np.flatnonzero(available[t])
        stocks = frame.set_index("symbol").loc[symbols[idx]]
        rankable = frame.loc[np.isfinite(frame.score_long)&np.isfinite(frame.score_short),"symbol"]
        assert rankable.isin(stocks.index).all()
        assert stocks.group.notna().all() and t>=cfg["lookback"]-1
        window = features[t-cfg["lookback"]+1:t+1, idx].transpose(1,0,2)
        x = torch.from_numpy(window).to(device)
        embedding = torch.cat([model.encode(chunk[None])[0] for chunk in x.split(128)]).cpu().numpy()
        assert np.isfinite(embedding).all()
        market = embedding.mean(axis=0)
        returns = stocks.long_r.fillna(0.).to_numpy()
        observed = stocks.long_r.notna().to_numpy()
        groups = stocks.group.to_numpy()
        known_at = stocks.label_available_at.max()
        mature_at = max(maturity.loc[day], known_at) if pd.notna(known_at) else maturity.loc[day]
        decision = stocks.decision_at.iloc[0]
        assert mature_at>decision
        for group in np.unique(groups):
            mask = groups==group
            size = int(mask.sum())
            industry = embedding[mask].mean(axis=0)
            inputs = np.stack([np.r_[industry, 1.], np.r_[market, -1.]]).astype(np.float32)
            rows.append(dict(date=day, group=group, decision_at=decision, mature_at=mature_at,
                             names=size, observed=int(observed[mask].sum()), industry_return=returns[mask].mean(),
                             x=inputs))
        assert sum(row["names"] for row in rows[-stocks.group.nunique():])==len(idx)
    return pd.DataFrame(rows)


def forecasts(phase, rows, train, losses, selections):
    current, last_fit = None, -13
    forecast = rows.drop(columns="x").copy()
    for mode in MODES:
        forecast[mode] = np.nan
    for i, (day, group) in enumerate(rows.groupby("date")):
        cutoff = group.decision_at.iloc[0]
        if i-last_fit>=13 and (phase=="validation" or current is None):
            mature = train.loc[train.mature_at.lt(cutoff)]
            if mature.date.nunique()>=40:
                current = fit_industries(mature, cutoff, "full", losses, selections,
                                         target_column="industry_return")
                last_fit = i
                print(f"{phase}: fit as of {day.date()}, {mature.date.nunique()} mature weeks", flush=True)
        if current is not None:
            center, scale, _, _, models = current
            x = torch.from_numpy((np.stack(group.x)-center)/scale)
            with torch.inference_mode():
                for mode, nets in models.items():
                    value = expit(np.mean([net(x,None).numpy() for net in nets], axis=0))
                    forecast.loc[group.index,mode] = value
    return forecast, current


def pick_signed(frame, signs=None, caps=SPEC[:2]):
    known = frame.loc[np.isfinite(frame.score_long)&np.isfinite(frame.score_short)]
    longs = known if signs is None else known.loc[known.group.map(signs).gt(0)]
    longs = longs.sort_values(["score_long","symbol"], ascending=[False,True]).symbol.head(caps[0])
    liquid = known.loc[np.isfinite(known.amount)&known.amount.gt(0)]
    shorts = liquid.loc[liquid.amount.rank(pct=True).gt(.6)&liquid.short_ok&~liquid.symbol.isin(longs)]
    if signs is not None:
        shorts = shorts.loc[shorts.group.map(signs).lt(0)]
    shorts = shorts.sort_values(["score_short","symbol"]).symbol.head(caps[1])
    return {(1,s):.5/40 for s in longs} | {(-1,s):.5/10 for s in shorts}


def targets_for(source, forecast):
    targets = {arm:{} for arm in ("b0","oracle",*MODES,"matched_oracle","matched_freeze10")}
    for day, frame in source.groupby("date"):
        targets["b0"][day] = pick_targets(frame,*SPEC)
        assert targets["b0"][day]==pick_signed(frame)
        data = forecast.loc[forecast.date.eq(day)].set_index("group")
        signs = {mode:np.sign(data[mode]-.5).dropna() for mode in MODES}
        signs["oracle"] = np.sign(data.industry_return)
        by_group = frame.set_index("symbol").group
        for arm, sign in signs.items():
            selected = pick_signed(frame,sign) if len(sign) else targets["b0"][day]
            targets[arm][day] = selected
            if len(sign):
                assert all(sign.loc[by_group.loc[s]]==side for side,s in selected)
            if arm in ("oracle","freeze10"):
                caps = tuple(sum(side==s for side,_ in selected) for s in (1,-1))
                match = pick_signed(frame,caps=caps)
                assert tuple(sum(side==s for side,_ in match) for s in (1,-1))==caps
                targets["matched_"+arm][day] = match
    return targets


def replay_arms(source, schedule, phase, targets, weekly, table, diffs, *, comparisons=None):
    dates = pd.DatetimeIndex(schedule.date)
    archive = pd.read_parquet(ROOT/"outputs/industry_freeze10_v1/report/weekly.parquet")
    for fee,borrow in ((10,.0835),(30,.12)):
        books = {}
        for arm, orders in targets.items():
            book, events = replay(source, dates, SPEC, cost_bps=fee, borrow_ann=borrow,
                                  target_picker=lambda g,*_: orders[g.date.iloc[0]])
            book = book.merge(schedule[["date","entry_at","exit_at"]],on="date",validate="one_to_one")
            book = book.set_index("date")
            (lg,lt),(sg,st) = leg_contributions(book,events)
            book["long_net"], book["short_net"] = lg-lt*fee/1e4, sg-st*fee/1e4-book.borrow_cost
            np.testing.assert_allclose(book.long_net+book.short_net,book.net,atol=1e-12,rtol=0)
            if arm=="b0":
                old = archive.query("phase==@phase and trade_bps==@fee and arm=='b0'").set_index("date")
                np.testing.assert_allclose(book.net,old.loc[dates].net,atol=1e-12,rtol=0)
            case = dict(arm=arm,phase=phase,trade_bps=fee)
            books[arm] = book
            weekly.append(book.assign(**case).reset_index())
            table.append(dict(**case,**metrics(book.reset_index()),tail10_bps=tail_mean(book.net.to_numpy())*1e4,
                              long_bps=book.long_net.mean()*1e4,short_bps=book.short_net.mean()*1e4,
                              long_tail10=tail_mean(book.long_net.to_numpy())*1e4,
                              short_tail10=tail_mean(book.short_net.to_numpy())*1e4,
                              intended_long=(book.intended_n-book.intended_short_n).mean(),
                              intended_short=book.intended_short_n.mean()))
        refs_by_arm = comparisons if comparisons is not None else {
            "oracle":("b0","matched_oracle","freeze10"), "freeze10":("b0","joint","matched_freeze10"), "joint":("b0",)}
        for arm, refs in refs_by_arm.items():
            for ref in refs:
                diffs.append(dict(phase=phase,trade_bps=fee,arm=arm,control=ref,
                                  **paired(books[arm].net.to_numpy(),books[ref].net.to_numpy())))
        print(f"{phase}: {len(dates)} weeks, {len(books)} arms at {fee} bp",flush=True)


def main(out, device):
    phases = ("validation","test")
    dirs = [STANDARD/"snapshots"/p for p in ("validation","history")]
    manifests = [snapshot(d) for d in dirs]
    proxies = [phase_proxy(d,m,TAPE,TAPE.with_name("eligibility.parquet"),phase=p)
               for d,m,p in zip(dirs,manifests,phases)]
    member = next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"]=="B0")
    paths = [Path(member[k]) for k in ("run","validation_scores","lock","test_scores")]
    members, _ = score_members([(*paths,member)],*manifests,TAPE,proxies[0][2])
    lock, scores = next(iter(members.values()))
    assert lock["long_epochs"]==[1,2,3] and lock["short_epochs"]==[6,7,8]
    cfg = yaml.safe_load((paths[0]/"config.yaml").read_text(encoding="utf-8"))
    train, final = None, None
    weekly, table, diffs, loss, selections, all_pred, quality, names = [],[],[],[],[],[],[],[]
    for phase, directory, (frame,schedule,_) in zip(phases,dirs,proxies):
        source = score_pair(frame,scores[phase]["long"],scores[phase]["short"],schedule)
        source["group"] = source.symbol.map(pd.read_csv(directory/"universe.csv").set_index("symbol").industry_id)
        rows = cross_section(directory,paths[0],cfg,source,schedule,device)
        print(f"{phase}: encoded {rows.names.sum()} stock-weeks, {len(rows)} industry-weeks on {device}",flush=True)
        covered = rows.observed.div(rows.names).ge(.95)
        if phase=="validation":
            train = rows.loc[covered].copy()
        prediction, final = forecasts(phase,rows,train,loss,selections)
        all_pred.append(prediction.assign(phase=phase,label_valid=covered))
        for mode in MODES:
            g = prediction.loc[covered & prediction[mode].notna()]
            actual = g.industry_return.gt(0)
            prob = g[mode]
            quality.append(dict(phase=phase,arm=mode,weeks=g.date.nunique(),samples=len(g),
                                accuracy=prob.gt(.5).eq(actual).mean(), brier=((prob-actual)**2).mean(),
                                up_rate=actual.mean(),
                                up_prediction_rate=prob.gt(.5).mean()))
        targets = targets_for(source,prediction)
        names.extend(dict(phase=phase,arm=arm,date=day,long_symbols=[s for side,s in book if side==1],
                          short_symbols=[s for side,s in book if side==-1])
                     for arm,ordered in targets.items() for day,book in ordered.items())
        replay_arms(source,schedule,phase,targets,weekly,table,diffs)

    def save(stage):
        for name, rows in (("metrics",table),("paired",diffs),("selection",selections),("classification",quality)):
            pd.DataFrame(rows).to_csv(stage/f"{name}.csv",index=False)
        pd.DataFrame(loss,columns=["cutoff","side","mode","seed","step","train_bce","inner_bce"]).to_csv(
            stage/"training_loss.csv",index=False)
        book = pd.concat(weekly,ignore_index=True)
        assert len(book)==5400 and not book.duplicated(["phase","date","arm","trade_bps"]).any()
        book.to_parquet(stage/"weekly.parquet",index=False)
        pd.concat(all_pred,ignore_index=True).to_parquet(stage/"predictions.parquet",index=False)
        pd.DataFrame(names).to_parquet(stage/"orders.parquet",index=False)
        center,scale,_,_,models = final
        torch.save(dict(center=torch.from_numpy(center),scale=torch.from_numpy(scale),
                        heads={mode:[net.state_dict() for net in nets] for mode,nets in models.items()}),stage/"heads.pt")
    publish(out,save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        main(args.out.resolve(),torch.device(args.device))
