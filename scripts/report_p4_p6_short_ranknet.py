"""Replay the three frozen-BCE variants and report paired history sensitivity."""
from pathlib import Path

import numpy as np
import pandas as pd

from complementary_books_data import ROOT, evaluation_frame, parquet, read, sha256, write
from complementary_books_report import ledger, paired, summary
from evaluate_dataset_three_year import score_pair
from quant_mvp.financial_scoring import fuse_probability_epochs
from r1111_common import perf_summary
from run_backbone_complementarity import FEES, OLD, markdown, targets


OUT = ROOT/"outputs/p4_p6_short_ranknet_v1"
DOC = ROOT/"docs/research_20261120_p4_p6_short_ranknet_results.md"
PRIOR = ROOT/"outputs/backbone_short_ranknet_transition_v1/excluded_dates.csv"
ARMS = ("ORIGINAL", "ALWAYS_NEW", "FIRST_SHORT")


def books(specs, frame, schedule):
    original, candidate = specs
    scores = []
    for spec in specs:
        raw = pd.read_parquet(spec["test_scores"])
        raw.date = pd.to_datetime(raw.date)
        raw = raw[raw.date.isin(schedule.date)]
        lock = read(Path(spec["lock"]))
        scores.append({s: fuse_probability_epochs(raw, lock[f"{s}_epochs"])
                       for s in (("long", "short") if spec is original else ("short",))})
    assert original["seed"] == candidate["seed"] and original["family"] == candidate["family"]
    old, new = scores
    original_books = targets(score_pair(frame, old["long"], old["short"], schedule))
    new_books = targets(score_pair(frame, old["long"], new["short"], schedule))
    assert all(original_books[d][0] == new_books[d][0] for d in schedule.date)
    return original_books, new_books


def cut_metrics(weekly):
    prior = pd.read_csv(PRIOR, parse_dates=["date"]).query("policy=='own'").sort_values("rank").date
    assert len(prior) == 5
    statistics, differences, cuts = [], [], []
    for family, data in weekly.groupby("family"):
        basis = data[data.fee.eq(10)].pivot(index="date", columns=["arm", "seed"], values="net").sort_index()
        prefix = basis.index.year < 2026
        assert prefix.sum()==255
        increments = (basis.FIRST_SHORT-basis.ORIGINAL).mean(axis=1)
        own = increments[prefix & increments.gt(0)].nlargest(5).index
        masks = {"full": np.full(len(basis),True), "through_2025": prefix}
        for label, dates in (("prior_b0", pd.DatetimeIndex(prior)), ("own", own)):
            cuts.extend(dict(family=family,policy=label,rank=i,date=date,delta_bp=1e4*increments.at[date])
                        for i,date in enumerate(dates,1))
            for n in (1,3,5):
                masks[f"{label}_top{n}"] = prefix & ~basis.index.isin(dates[:n])
        for (fee,arm,seed), g in data.groupby(["fee","arm","seed"]):
            np.testing.assert_array_equal(g.date,basis.index)
            for scope, mask in masks.items():
                retained = g[mask]
                if scope in ("full","through_2025"):
                    stats = summary(retained)
                else:
                    p = perf_summary(retained.net)
                    stats = dict(weeks=len(retained),net_pct=100*p["total"],max_drawdown=p["max_drawdown"],
                                 mean_bp=1e4*retained.net.mean())
                statistics.append(dict(family=family,fee=fee,arm=arm,seed=seed,scope=scope,**stats))
        for fee, g in data.groupby("fee"):
            t = g.pivot(index="date",columns=["arm","seed"],values="net").sort_index()
            assert not t.isna().any().any()
            for arm, ref in (("ALWAYS_NEW","ORIGINAL"),("FIRST_SHORT","ORIGINAL"),("FIRST_SHORT","ALWAYS_NEW")):
                d=t[arm]-t[ref]
                for scope,mask in masks.items():
                    def mdd(values):
                        return np.mean([perf_summary(values[s][mask])["max_drawdown"] for s in values])
                    differences.append(dict(family=family,fee=fee,arm=arm,reference=ref,scope=scope,weeks=int(mask.sum()),
                                            seeds_positive=int((d[mask].mean()>0).sum()),
                                            mdd_delta_pp=100*(mdd(t[arm])-mdd(t[ref])),
                                            **paired(d.mean(axis=1).to_numpy(),mask)))
    return map(pd.DataFrame,(statistics,differences,cuts))


def publish(base,new):
    _,frame,schedule=evaluation_frame("test")
    logit=pd.read_csv(OLD,parse_dates=["date"]).set_index("date").reindex(schedule.date).fixed_5
    assert logit.notna().all() and len(logit)==295
    side=logit.gt(0)
    trigger=~side & side.shift(fill_value=False)
    assert trigger[trigger.index.year<2026].sum()==25
    week=[]
    for s,t in zip(base,new):
        family,seed=s["family"],s["seed"]
        original,candidate=books((s,t),frame,schedule)
        first={d:candidate[d] if trigger.at[d] else original[d] for d in schedule.date}
        for arm,picked in zip(ARMS,(original,candidate,first)):
            for fee,borrow in FEES:
                w=ledger(frame,schedule,picked,side.astype(float).to_dict(),fee,borrow)
                week.append(w.assign(family=family,seed=seed,arm=arm,fee=fee,borrow=borrow))
    weekly=pd.concat(week,ignore_index=True)
    assert len(weekly)==14160 and not weekly.duplicated(["family","seed","arm","fee","date"]).any()
    net=weekly.pivot(index=["family","fee","seed","date"],columns="arm",values="gross_ret")
    on=net.index.get_level_values("date").map(trigger).to_numpy()
    np.testing.assert_array_equal(net.FIRST_SHORT,np.where(on,net.ALWAYS_NEW,net.ORIGINAL))
    perf,pair,cuts=cut_metrics(weekly)
    annual=[]
    for (family,fee,arm,seed,year),g in weekly.groupby(["family","fee","arm","seed",weekly.date.dt.year]):
        annual.append(dict(family=family,fee=fee,arm=arm,seed=seed,year=year,**summary(g)))
    parquet(OUT/"weekly.parquet",weekly)
    for name,d in (("performance",perf),("paired",pair),("excluded_dates",cuts),("yearly",pd.DataFrame(annual))):
        d.to_csv(OUT/f"{name}.csv",index=False)
    inputs=[OUT/p for p in ("input_manifest.json","specs.json","validation_locks.json","weekly.parquet",
                            "performance.csv","paired.csv","excluded_dates.csv","yearly.csv")]
    write(OUT/"complete.json",dict(weekly_rows=len(weekly),files={p.name:sha256(p) for p in inputs}))

    p=perf.assign(mdd_pct=lambda x:100*x.max_drawdown)
    p=p.groupby(["family","fee","scope","arm"])[["cagr_pct","net_pct","mdd_pct"]].mean().reset_index()
    lines=["# P4、P6 空侧跨界 RankNet 与多切空首周试验","",
           "状态完成。[协议](research_20261120_p4_p6_short_ranknet_protocol.md)。八个新训主干各八轮。共同冻结 BCE 与双费档。","",
           "## 2021–2025 与全期", "", markdown(p[p.scope.isin(["through_2025","full"])].round(2)),"",
           "## 删周后的累计净收益和最大回撤", "", markdown(p[~p.scope.isin(["through_2025","full"])].drop(columns="cagr_pct").round(2)),"",
           "## 首周及全程相对对照的周差与回撤差", "",
           markdown(pair.drop(columns=["p","empty_draws"]).round(2)),"",
           "14,160 条共同周账本。逐 seed、逐年、删周日期和费用均保存在 `outputs/p4_p6_short_ranknet_v1/`。删周保留原仓位与费用。四个种子共用已读行情。", ""]
    DOC.write_text("\n".join(lines),encoding="utf8")
