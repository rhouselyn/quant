"""Paired, ex-post robustness checks on the accepted P6 long weight ledgers."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/p6_long_weights_v1/a001"
OUT = ROOT / "outputs/p6_long_robustness_v1/a001"
MANIFEST = "1eaa37a385256c5e06ef846b68b1b86156a544393c0170c23f8a1590d965d553"
EPS_BP = 1e-8


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(net, days):
    nav = np.r_[1., (1+net).cumprod()]
    return np.array([net.mean()*1e4, 100*np.expm1(np.log1p(net).sum()*365.2425/days.sum()),
                     100*(1-nav/np.maximum.accumulate(nav)).max()])


def compare(group):
    a = stats(group.net_new, group.days)
    b = stats(group.net_old, group.days)
    return dict(weeks=len(group), long_weeks=int(group.is_long.sum()), gross_bp=group.gross_bp.mean(),
                saved_bp=group.saved_bp.mean(), net_bp=a[0]-b[0], cagr_diff_pp=a[1]-b[1],
                drawdown_diff_pp=a[2]-b[2])


def analyze(phase, rows):
    w = pd.read_parquet(SOURCE / f"{phase}_weekly.parquet")
    fills = pd.read_parquet(SOURCE / f"{phase}_orders.parquet")
    parent = pd.read_csv(SOURCE / f"{phase}_metrics.csv").set_index(["fee","arm"])
    steps = pd.read_csv(SOURCE / f"{phase}_steps.csv").set_index(["fee","old","new"])
    ids = ["date","side","symbol"]
    ref = fills[fills.arm.eq("BASE")].set_index(ids).sort_index()
    realized = {}
    for arm in ("BASE","TAIL","BOTH"):
        f = fills[fills.arm.eq(arm)].set_index(ids).sort_index()
        pd.testing.assert_index_equal(ref.index, f.index)
        pd.testing.assert_frame_equal(ref.xs(-1,level="side"), f.xs(-1,level="side").assign(arm="BASE"))
        np.testing.assert_array_equal(f.filled.gt(0), ref.filled.gt(0))
        realized[arm] = f.filled * f.asset_r.fillna(0.) * f.index.get_level_values("side")
    stock = ((realized["BOTH"]-realized["TAIL"])*1e4).rename("stock_bp").to_frame()
    for arm in ("TAIL","BOTH"):
        stock[arm.lower()+"_filled"] = fills[fills.arm.eq(arm)].set_index(ids).filled
    stock["asset_r"] = ref.asset_r
    stock = stock.reset_index()
    worst = stock.sort_values(["stock_bp","symbol"]).drop_duplicates("date").set_index("date")
    ranked_dates = {}
    for fee in (10,30):
        frames = {arm:w[w.fee.eq(fee)&w.arm.eq(arm)].set_index("date",verify_integrity=True).sort_index()
                  for arm in realized}
        for arm, f in frames.items():
            assert len(f) == (295 if phase=="test" else 153)
            np.testing.assert_allclose(realized[arm].groupby("date").sum().reindex(f.index,fill_value=0),
                                       f.gross_ret,rtol=0,atol=1e-12)
            np.testing.assert_allclose(f.turnover*fee/1e4,f.trading_cost,rtol=0,atol=1e-12)
        for old,new in (("BASE","TAIL"),("BASE","BOTH"),("TAIL","BOTH")):
            a,b = frames[new],frames[old]
            pd.testing.assert_index_equal(a.index,b.index)
            pd.testing.assert_frame_equal(a[["entry_at","exit_at","intended_short_n","intended_n"]],
                                          b[["entry_at","exit_at","intended_short_n","intended_n"]])
            g = pd.DataFrame(index=b.index)
            g["entry_at"],g["exit_at"] = b.entry_at,b.exit_at
            g["days"] = (b.exit_at-b.entry_at).dt.total_seconds()/86400
            g["is_long"] = b.intended_n.gt(0)&b.intended_short_n.eq(0)
            assert g.is_long.sum() == (225 if phase=="test" else 119)
            g["net_old"],g["net_new"] = b.net,a.net
            g["gross_bp"] = (a.gross_ret-b.gross_ret)*1e4
            g["saved_bp"] = (b.trading_cost-a.trading_cost)*1e4
            g["net_bp"] = (a.net-b.net)*1e4
            np.testing.assert_array_equal(a.borrow_cost,b.borrow_cost)
            np.testing.assert_allclose(g.net_bp,g.gross_bp+g.saved_bp,rtol=0,atol=1e-10)
            meta = dict(phase=phase,fee=fee,old=old,new=new)
            summary = compare(g)
            m = parent.loc[(fee,new)]
            base = parent.loc[(fee,old)]
            np.testing.assert_allclose([summary["net_bp"],summary["cagr_diff_pp"],summary["drawdown_diff_pp"]],
                [m.mean_bps-base.mean_bps,100*(m.cagr-base.cagr),100*(m.max_drawdown-base.max_drawdown)],atol=1e-9,rtol=0)
            np.testing.assert_allclose(g[["gross_bp","saved_bp","net_bp"]].mean(),
                steps.loc[(fee,old,new),["gross","trade_saving","net"]].to_numpy(float),atol=1e-10,rtol=0)
            years = [dict(**meta,year=year,**compare(group)) for year,group in g.groupby(g.index.year)]
            np.testing.assert_allclose(sum(y["net_bp"]*y["weeks"] for y in years),g.net_bp.sum(),atol=1e-9,rtol=0)
            rows["annual"].extend(years)
            if old == "TAIL":
                g["loss_with_saving"] = g.gross_bp.lt(-EPS_BP)&g.saved_bp.gt(EPS_BP)
                selected = g[g.loss_with_saving]
                assert selected.is_long.all()
                joined = selected.join(worst[["symbol","stock_bp","tail_filled","both_filled","asset_r"]])
                rows["buffer_tradeoff"].extend(joined.sort_values("net_bp").reset_index().assign(**meta).to_dict("records"))
                for label,group in g.groupby("loss_with_saving"):
                    rows["buffer_groups"].append(dict(**meta,loss_with_saving=label,net_negative=int(group.net_bp.lt(-EPS_BP).sum()),
                        **compare(group),net_contribution_bp=group.net_bp.sum()/len(g)))
                continue
            if fee == 10:
                ranked_dates[new] = g[g.is_long & g.net_bp.gt(EPS_BP)].sort_values("net_bp",ascending=False,kind="stable").index
            ranking = ranked_dates[new]
            cumulative = g.loc[ranking,"net_bp"].cumsum()
            flip = np.flatnonzero(cumulative.to_numpy() >= g.net_bp.sum())
            first = int(flip[0]+1) if len(flip) else None
            for k in sorted({0,1,3,5,10} | ({first} if first is not None else set())):
                dates = ranking[:k]
                keep = g.drop(dates)
                saved = g.loc[dates,"net_bp"].sum()
                np.testing.assert_allclose(keep.net_bp.sum()+saved,g.net_bp.sum(),atol=1e-9,rtol=0)
                rows["trim"].append(dict(**meta,k=k,first_nonpositive_k=first,removed_bp_sum=saved,**compare(keep)))
            rows["top_long"].extend(g.loc[ranking[:10]].reset_index().assign(rank=range(1,11),**meta).to_dict("records"))


def main():
    assert sha(SOURCE/"complete.json") == MANIFEST
    hashes = json.loads((SOURCE/"complete.json").read_text())["files"]
    for name,h in hashes.items():
        assert sha(SOURCE/name)==h
    rows = {k:[] for k in ("annual","trim","top_long","buffer_groups","buffer_tradeoff")}
    for phase in ("validation","test"):
        analyze(phase,rows)
    OUT.mkdir(parents=True,exist_ok=True)
    hashes = {}
    for name, records in rows.items():
        dest = OUT/(name+".csv")
        tmp = dest.with_suffix(".tmp")
        pd.DataFrame(records).to_csv(tmp,index=False)
        tmp.replace(dest)
        hashes[dest.name]=sha(dest)
    dest = OUT/"complete.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(parent=MANIFEST,source=sha(Path(__file__)),files=hashes,
                                  rows={k:len(v) for k,v in rows.items()}),indent=2),encoding="utf8")
    tmp.replace(dest)


if __name__=="__main__":
    main()
