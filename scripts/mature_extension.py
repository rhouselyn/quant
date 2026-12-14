"""Rebuild the registered BCE direction and append two weeks to a frozen portfolio."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
EXTRA = pd.DatetimeIndex(["2026-10-16", "2026-10-23"])
BRIDGE = pd.Timestamp("2026-10-09")


def cache_path(seed):
    return ROOT / "outputs/directional_2018" / ("features.npz" if seed == 42 else f"features_s{seed}.npz")


def original_signals():
    import rank_risk_parent as parent
    days = pd.DatetimeIndex([BRIDGE, *EXTRA])
    scores = []
    for seed in (42, 43, 44):
        with np.load(cache_path(seed)) as data:
            if not scores:
                dates = pd.DatetimeIndex(data["dates"])
                ix = dates.get_indexer(days)
                assert (ix >= 0).all() and dates.is_unique
                available, symbols = data["available"][ix], data["symbols"]
            np.testing.assert_array_equal(dates, data["dates"])
            np.testing.assert_array_equal(available, data["available"][ix])
            np.testing.assert_array_equal(symbols, data["symbols"])
            scores.append(parent.standard_scores(data["score"][ix], available))
    groups = parent.groups_for(dict(available=available, symbols=symbols, score=np.mean(scores,axis=0)), days)
    groups = [(l[:40],s[:10]) for l,s in groups]
    assert all(len(l)==40 and len(s)==10 for l,s in groups)
    raw, heads = {}, []
    for seed in (42, 43, 44):
        with np.load(cache_path(seed)) as data:
            z=data["z"][ix]
        x=torch.from_numpy(np.stack([parent.stock_inputs(z,i,basket)[2] for i,basket in enumerate(groups)]))
        raw[seed]=x
        cp=torch.load(ROOT/f"outputs/bce_resample_low_grid_v1/fixed_5_{seed}.pt",weights_only=True,map_location="cpu")
        m=parent.LegPool(False).eval()
        m.load_state_dict(cp["state"])
        with torch.inference_mode():
            heads.append(m((x-cp["mu"])/cp["sd"]).flatten().numpy())
    signal=pd.Series(np.mean(heads,axis=0),index=days,name="fixed_5")
    registered=pd.read_csv(ROOT/"outputs/bce_final_audit_v1/complete_calendar_signals.csv",parse_dates=["date"]).set_index("date")
    np.testing.assert_allclose(signal.at[BRIDGE],registered.at[BRIDGE,"fixed_5"],atol=2.e-6,rtol=0)
    older=pd.read_csv(ROOT/"outputs/short_ranknet_mature_weeks_v1/signals.csv",parse_dates=["date"]).set_index("date")
    assert (signal.at[EXTRA[-1]]>0)==(older.at[EXTRA[-1],"logit"]>0)
    return signal,raw


def replay_with_carry(frame, complete_calendar, archive, new_plans):
    import rank_risk_parent as parent
    official=pd.read_parquet(archive/"test_weeks.parquet")
    events=pd.read_parquet(archive/"test_events.parquet")
    assert set(official.arm.unique())==set(new_plans)
    results=[]
    for arm, extra in new_plans.items():
        past=events[events.arm.eq(arm)]
        orders={d:{(v.side,v.symbol):v.desired for v in g.itertuples()} for d,g in past.groupby("date")}
        assert set(extra)==set(EXTRA) and not set(extra)&set(orders)
        orders.update(extra)
        for fee,borrow in ((10,.0835),(30,.12)):
            w,_=parent.replay(frame,complete_calendar,(20,10,0.,0.),fee,borrow,
                              target_picker=lambda g,*_:orders.get(g.date.iloc[0],{}))
            reference=official[official.arm.eq(arm)&official.fee.eq(fee)].set_index("date")
            reproduced=w.set_index("date").loc[reference.index]
            assert len(reference)==295 and len(w)==297
            for name in ("net","gross_ret","trading_cost","borrow_cost","turnover","long_w","short_w"):
                np.testing.assert_allclose(reproduced[name],reference[name],atol=1.e-12,rtol=0)
            results.append(w[w.date.isin(EXTRA)].assign(arm=arm,fee=fee))
    return pd.concat(results,ignore_index=True)
