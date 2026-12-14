"""Evaluate and select long-only and short-only research accounts independently."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT = study.ROOT
ANCHOR = ROOT/"outputs/announcement_drift_v1/a001"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def dump(p,value):
    save(p,lambda t:t.write_text(json.dumps(value,allow_nan=False,indent=2),encoding="utf8"))


def incumbent(phase,side):
    files = read(ANCHOR/"complete.json")["files"]
    frames = []
    for kind in ("weeks","events"):
        path = ANCHOR/f"{phase}_{kind}.parquet"
        assert sha(path)==files[path.name]
        frames.append(pd.read_parquet(path,filters=[("arm","=",side)]))
    sign = 1 if side=="L" else -1
    assert frames[1].side.eq(sign).all()
    return tuple(frames)


def requested(out,phase,rules):
    if phase=="validation":
        return {s:list(rules) for s in ("L","S")}
    lock = read(out/"selection.json")
    assert lock["fit"]==sha(out/"fit.json") and lock["metrics"]==sha(out/"validation_metrics.csv")
    return {s:[name] if name else [] for s,name in lock["selected"].items()}


def finish(out,phase,by_side):
    import rank_risk_parent as stat
    weekly = pd.concat([w for pairs in by_side.values() for w,_ in pairs],ignore_index=True)
    events = pd.concat([e for pairs in by_side.values() for _,e in pairs],ignore_index=True)
    assert not weekly.duplicated(["date","arm","fee"]).any()
    save(out/f"{phase}_weeks.parquet",lambda p:weekly.to_parquet(p,index=False))
    save(out/f"{phase}_events.parquet",lambda p:events.to_parquet(p,index=False))
    rows = []
    for (arm,fee),w in weekly.groupby(["arm","fee"]):
        side = arm[0]
        ref = weekly[weekly.arm.eq(side)&weekly.fee.eq(fee)].set_index("date")
        for label,g in [("all",w),("through2025",w[w.date.dt.year<=2025]),*w.groupby(w.date.dt.year)]:
            a,b = g.net.to_numpy(),ref.loc[g.date].net.to_numpy()
            rows.append(dict(arm=arm,fee=fee,period=str(label),weeks=len(g),weekly_bps=a.mean()*1e4,
                             **stat.independently_calculated(g),**stat.paired(a,b)))
    t = pd.DataFrame(rows)
    path = out/f"{phase}_metrics.csv"
    save(path,lambda p:t.to_csv(p,index=False))
    chosen,eligible = {},{}
    u = t[t.period.eq("all")].set_index(["arm","fee"])
    cut = t[t.period.eq("through2025")].set_index(["arm","fee"])
    for s in by_side:
        base = u.loc[s]
        eligible[s] = []
        for a in sorted(set(weekly.arm)):
            if not a.startswith(s+"_"):
                continue
            f = u.loc[a]
            ok = (f[["cagr","weekly_bps","sharpe"]]>base[["cagr","weekly_bps","sharpe"]]).all().all() and (f.max_drawdown<base.max_drawdown).all()
            if phase=="test":
                ok = ok and (cut.loc[a].cagr>cut.loc[s].cagr).all()
            if ok:
                eligible[s].append(a)
        chosen[s] = max(eligible[s],key=lambda a:(u.loc[a].cagr-base.cagr).min()) if eligible[s] else None
    if phase=="validation":
        dump(out/"selection.json",dict(selected={s:a[2:] if a else None for s,a in chosen.items()},eligible=eligible,
                                       fit=sha(out/"fit.json"),metrics=sha(path)))
    else:
        dump(out/"complete.json",dict(accepted=chosen,selected=read(out/"selection.json")["selected"],
                                      files={p.name:sha(p) for p in out.iterdir() if p.suffix in (".csv",".parquet") or p.name in ("selection.json","fit.json")}))


def inputs():
    return [ANCHOR/"complete.json",*[ANCHOR/f"{p}_{k}.parquet" for p in ("validation","test") for k in ("weeks","events")]]
