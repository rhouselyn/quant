"""Paired, realized-week sensitivity for the frozen WEEK_CURRENT controller."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from gross_side_attribution import BASE, OUT as PARENT, ROOT, metrics, verified

OUT = ROOT / "outputs/gross_week_concentration_v1/a001"
ARM = "WEEK_CURRENT"
SIDES = {"long": 1, "short": -1}


def main():
    source = PARENT / "weeks.parquet"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "fa84412298f184f24500849914bf1b9bcd73bc396761ef49d7968a6650f66768"
    data = pd.read_parquet(source).query("arm == @ARM")
    clock = verified(BASE, "test.json", "test_weeks.parquet").query("fee==30").set_index("date")
    reference = pd.read_csv(PARENT / "metrics.csv").query("arm == @ARM").set_index(["split", "fee", "policy"])
    timing = pd.read_csv(PARENT / "attribution.csv").query("arm == @ARM and effect=='timing'").set_index(["split", "fee"])
    years, sizing, trims, detail = [], [], [], []
    for (split, fee), group in data.groupby(["split", "fee"]):
        d = group.query("policy=='dynamic'").set_index("date").sort_index()
        s = group.query("policy=='side'").set_index("date").sort_index()
        assert d.index.is_unique and d.index.equals(s.index) and d.sign.equals(s.sign)
        w = pd.DataFrame(dict(sign=d.sign, dynamic=d.net, fixed=s.net,
                              dynamic_gross=d.gross, fixed_gross=s.gross, delta_bp=(d.net-s.net)*10000))
        assert np.isfinite(w.to_numpy()).all() and set(w.sign)=={-1, 1}
        header = dict(split=split, fee=fee)
        detail.append(w.assign(**header))
        for year, y in [("all", w), *w.groupby(w.index.year)]:
            row = dict(**header, year=year, n=len(y), mean_bp=y.delta_bp.mean())
            for side, sign in SIDES.items():
                leg = y[y.sign==sign]
                row[side+"_n"] = len(leg)
                row[side+"_bp"] = leg.delta_bp.sum()/len(y)
                row[side+"_conditional_bp"] = leg.delta_bp.mean()
                diff = leg.dynamic_gross - leg.fixed_gross
                for label, mask in (("higher",diff>1e-12),("lower",diff < -1e-12),("equal",diff.abs()<=1e-12)):
                    values = leg.delta_bp[mask]
                    sizing.append(dict(**header, year=year, side=side, exposure=label, n=len(values),
                                       contribution_bp=values.sum()/len(y), conditional_bp=values.mean()))
            np.testing.assert_allclose(row["long_bp"]+row["short_bp"], row["mean_bp"], atol=1e-10)
            if year=="all":
                for key in ("long_bp","short_bp"):
                    np.testing.assert_allclose(row[key],timing.loc[(split,fee),key],atol=1e-10)
            years.append(row)
        c = clock.loc[w.index]
        days = (c.exit_at - c.entry_at).dt.total_seconds()/86400
        span = (c.exit_at.max() - c.entry_at.min()).total_seconds()/86400
        for pool in ("all", *SIDES):
            candidates = w if pool=="all" else w[w.sign==SIDES[pool]]
            ranked = candidates.delta_bp.sort_values(ascending=False,kind="stable")
            for k in ([0,1,3,5,10] if pool=="all" else [1,3,5,10]):
                removed = ranked.index[:k]
                keep = w.drop(removed)
                horizon = (span-days.loc[removed].sum())/365.2425
                row = dict(**header, pool=pool, k=k, n=len(keep), mean_bp=keep.delta_bp.mean(),
                           removed_share=w.loc[removed,"delta_bp"].sum()/w.delta_bp.sum(),
                           removed_dates=" ".join(removed.strftime("%Y-%m-%d")))
                for side, sign in SIDES.items():
                    row[side+"_bp"] = keep.loc[keep.sign==sign,"delta_bp"].sum()/len(keep)
                for book, policy in (("dynamic","dynamic"),("fixed","side")):
                    for key, value in metrics(keep[book].to_numpy(),horizon).items():
                        if k==0:
                            np.testing.assert_allclose(value,reference.loc[(split,fee,policy),key],atol=1e-10)
                        row[book+"_"+key] = value
                trims.append(row)
    for name, frame in (("year",pd.DataFrame(years)),("sizing",pd.DataFrame(sizing)),
                        ("trim",pd.DataFrame(trims)),("weeks",pd.concat(detail).reset_index())):
        frame.to_csv(OUT/(name+".csv"),index=False,mode="x")


if __name__=="__main__":
    main()
