"""Independently reconstruct the two observed payoff-state labels and audit the probability and weekly ledgers."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from audit_weekly_event_batch import audit

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/p6_payoff_states_v1/a001"
DEST=ROOT/"docs/evidence/20261203_p6_payoff_states/acceptance.json"
PARTS=["market","long_industry","short_industry","long_stock","short_stock"]


def main():
    result=audit(OUT)
    signals=pd.read_csv(OUT/"validation_signals.csv",parse_dates=["date","previous"])
    f=ROOT/"outputs/p6_muon_linear_seeds_v1/orders/validation/P6_MUON_SQRELU_linear"
    universe=pd.read_csv(ROOT/"data/sw_580_observed_features_2000_fri_path30/universe.csv").set_index("symbol").industry_id
    frames=pd.read_parquet(f/"L20.parquet",columns=["date","symbol","long_r","short_r","score_long","score_short",
                                                       "long_entry","short_entry","exit_at","entry_at","label_available_at"])
    ranks=pd.read_parquet(f/"ranks.parquet",filters=[("long_n","=",0)]).sort_values(["mean_rank","symbol"])
    reference={}
    clock={}
    for d,g in frames[frames.date.isin(signals.date)].groupby("date"):
        g=g[g.score_long.notna()&g.score_short.notna()].set_index("symbol")
        group=universe.reindex(g.index)
        longs=g.long_r.where(g.long_entry,0.).fillna(0.)
        shorts=g.short_r.where(g.short_entry,0.).fillna(0.)
        peers=longs.groupby(group).mean()
        here=ranks[ranks.date==d]
        ls=here[here.side=="long"].symbol.head(20)
        ss=here[here.side=="short"].symbol.head(10)
        residual=longs[ls].mean()-peers.reindex(group[ls]).mean()+shorts[ss].mean()-peers.reindex(group[ss]).mean()
        market=longs.mean()
        days=(g.exit_at.iloc[0]-g.entry_at.iloc[0]).days
        clock[d]=max(g.label_available_at.max(),g.exit_at.iloc[0].normalize()+pd.Timedelta(hours=18))
        reference[d]=(market,residual,days,longs[ls].mean()+shorts[ss].mean()+.0835*days/365)
    fit=json.loads((OUT/"fit.json").read_text())
    train=pd.read_parquet(OUT/"training_payoffs.parquet").set_index("date")
    states=(2*train.market.ge(0).astype(int)+(train.long_stock+train.short_stock).ge(0).astype(int))
    np.testing.assert_array_equal(states,train.state)
    means=np.stack([(train.loc[states==k,PARTS].sum()+13*train[PARTS].mean())/(sum(states==k)+13) for k in range(4)])
    np.testing.assert_allclose(means,fit["means"],atol=1e-12,rtol=0)
    check=[]
    for row in signals.itertuples():
        p=np.asarray([row.p0,row.p1,row.p2,row.p3])
        assert min(p)>=0 and abs(p.sum()-1)<1e-12
        m,u,h,gap=reference[row.date]
        values=p@means
        np.testing.assert_allclose(values,[getattr(row,k) for k in PARTS],atol=1e-12,rtol=0)
        np.testing.assert_allclose([row.long_value,row.short_value],[sum(values[[0,1,3]]),-sum(values[[0,2,4]])-.0835*h/365],atol=1e-12,rtol=0)
        assert row.side==(1 if row.long_value>=row.short_value else -1)
        refclock={**train.known.to_dict(),**clock}
        now=row.date.tz_localize("Asia/Shanghai")+pd.Timedelta(hours=15)
        latest=max((d for d,k in refclock.items() if d<row.date and k<now),default=None)
        assert row.previous==latest
        check.append(dict(arm=row.arm,date=str(row.date.date()),market_up=m>=0,residual_up=u>=0,p_market=p[2:].sum(),
                          p_residual=p[1]+p[3],side_correct=(gap>=0)==(row.side>0)))
    check=pd.DataFrame(check)
    result["validation_state_scores"]={}
    for arm,g in check.groupby("arm"):
        result["validation_state_scores"][arm]=dict(weeks=len(g),market_auc=roc_auc_score(g.market_up,g.p_market),
                                                     stock_auc=roc_auc_score(g.residual_up,g.p_residual),correct_raw=int(g.side_correct.sum()))
    DEST.parent.mkdir(parents=True,exist_ok=True)
    tmp=DEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(DEST)
    print(result["weekly_rows"],result["validation_state_scores"])


if __name__=="__main__":
    main()
