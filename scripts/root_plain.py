"""Stateless ROOT decisions. Only signed historical losses, trend, rosters and stock vectors."""
from __future__ import annotations

import argparse
import json
from math import fsum,isfinite
from pathlib import Path
from types import SimpleNamespace

import remaining_loss as depth
import root_two_window as windows

core = windows.core
VERSION = "plain/1"
ARMS = ("PULSE","DEPTH","UNION","SPLIT")
FIELDS = ("active","date","b0","p6","t2","trend")


def project(case):
    """Reduce the root/1 input schema before entering the policy."""
    m = case["market"]
    keys = FIELDS if m["active"] else FIELDS[:2]
    return dict(version=VERSION,market={k:m[k] for k in keys},features=case["features"],shock=case["shock"])


def validate(item):
    if set(item)!={"version","market","features","shock"} or item["version"]!=VERSION:
        raise ValueError("expected a plain/1 input, without forecasts or prior state")
    raw = item["market"]
    day = core.check_day(raw["date"])
    if raw["active"] is False:
        if set(raw)!=set(FIELDS[:2]) or item["features"] is not None or item["shock"] is not None:
            raise ValueError("unexpected cash inputs")
        return day,None
    if raw["active"] is not True or set(raw)!=set(FIELDS) or not isfinite(raw["trend"]):
        raise ValueError("missing or additional market field")
    for symbols in (raw["b0"],raw["p6"],raw["t2"]):
        if not all(isinstance(s,str) and s.strip() for s in symbols) or len(symbols)!=len(set(symbols)):
            raise ValueError("invalid stock roster")
    if set(item["features"])!={"symbols","x42","x43","x44"} or item["features"]["symbols"] is None:
        raise ValueError("exactly three input matrices and their roster are required")
    a = item["shock"]
    if set(a)!={"date","through","sessions","long","short"} or a["date"]!=day or core.check_day(a["through"])>day:
        raise ValueError("missing or ineligible price observation")
    sessions = [core.check_day(s) for s in a["sessions"]]
    if len(sessions)!=272 or sessions!=sorted(set(sessions)) or sessions[-1]!=a["through"]:
        raise ValueError("272 historical sessions are required")
    return day,SimpleNamespace(**raw)


def scale(main,opposite,slow):
    a,b = [windows.horizon(main,opposite,0.,slow,d) for d in (5,20)]
    pulse = min(a["net"],b["net"])
    draw = depth.schedule(main,opposite,0.,slow,20)
    h = draw["hedge"]
    weights = dict(PULSE=pulse,DEPTH=h,UNION=max(pulse,h),SPLIT=fsum((pulse,h))*.5)
    if not all(0.<=v<=.25 for v in weights.values()) or (slow>=0 and any(weights.values())):
        raise ValueError("invalid protection")
    return dict(five=a,twenty=b,depth=draw,protect=weights,slow_signed=slow)


def step(item,models):
    day,m = validate(item)
    if m is None:
        return dict(date=day,active=False,decision=None,facts=None,targets={k:[] for k in ARMS})
    buy,sell,k,blend,moved = core.policy.sleeves(m,"BUDGET")
    z = core.head.explain(models,item["features"])
    z.pop("orders")
    bullish = z["choose_long"]
    slow = (m.trend+.12*7/365)*(1. if bullish else -1.)
    main,other = item["shock"]["long"],item["shock"]["short"]
    f = scale(main,other,slow) if bullish else scale(other,main,slow)
    f.update(through=item["shock"]["through"],only_t2=k,t2_blend=blend,short_shift=moved)
    targets = {key:core.holdings(core.policy.positions((buy,sell),bullish,h)) for key,h in f["protect"].items()}
    return dict(date=day,active=True,decision=z,facts=f,targets=targets)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--case",type=Path,required=True)
    arg.add_argument("--weights",type=Path)
    arg.add_argument("--arm",choices=ARMS)
    arg.add_argument("--top",type=int,default=5)
    opts = arg.parse_args()
    try:
        if not 0<=opts.top<=50:
            raise ValueError("choose between zero and 50 contributors")
        data = core.parse(opts.case.read_text("utf-8-sig"))
        v = step(data,core.load_models(opts.weights))
        if opts.arm:
            v["targets"] = {opts.arm:v["targets"][opts.arm]}
        if v["active"]:
            v["decision"]["tokens"] = v["decision"]["tokens"][:opts.top]
        print(json.dumps(v,allow_nan=False,ensure_ascii=False,indent=2))
    except (OSError,ValueError,TypeError,KeyError,IndexError,ArithmeticError) as exc:
        arg.error(str(exc))


if __name__=="__main__":
    main()
