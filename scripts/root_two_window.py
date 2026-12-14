"""Offline ROOT direction followed by two independent, two-horizon protection rules."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import root_strategy as core

RULES = ("XBOTH","XSYNC")


def horizon(main, other, floor, signed_trend, days):
    """Historical distribution ends exactly 20 sessions before the decision."""
    if days not in (5,20):
        raise ValueError("a horizon of 5 or 20 is required")
    x,y = np.asarray(main,float),np.asarray(other,float)
    if any(q.shape!=(272,) or not np.isfinite(q).all() for q in (x,y)):
        raise ValueError("require two complete series of 272 losses")
    if not (0. <= floor <= .25 and np.isfinite(signed_trend)) or abs(round(100*floor)-100*floor)>1.e-10:
        raise ValueError("invalid risk floor or forecast")
    def risk(losses):
        return np.sqrt(np.square(np.clip(losses,0.,None)).mean(axis=-1))
    def measure(exposure):
        values = (1.-exposure)*x+exposure*y
        history = np.lib.stride_tricks.sliding_window_view(values[:252],days)
        limit = float(np.percentile(risk(history),90,method="linear"))
        return float(risk(values[-days:])),limit
    raw,threshold = measure(0.)
    now,cap = measure(floor)
    amount = 0.
    if signed_trend<0. and raw>threshold+1.e-14:
        amount = min(.25,.5*(1.-threshold/raw))
    need = float(floor)
    reason = "below_limit"
    if now>cap+1.e-14:
        if signed_trend>=0.:
            reason = "trend_agrees"
        elif floor>=.25:
            reason = "already_full"
        else:
            grid = np.arange(round(100*floor),26)/100.
            levels = risk((1.-grid[:,None])*x[-days:]+grid[:,None]*y[-days:])
            best = float(levels.min())
            index = int(np.flatnonzero(levels<=max(best,cap)+1.e-14)[0])
            need = float(grid[index])
            reason = "first_feasible" if best<=cap+1.e-14 else "least_bad"
    return dict(window=days,raw=raw,threshold=threshold,net=amount,
                observed=now,cap=cap,required=need,reason=reason)


def protection(main,other,floor,signed_trend):
    h5,h20 = [horizon(main,other,floor,signed_trend,d) for d in (5,20)]
    both = min(h5["net"],h20["net"])
    sync = min(h5["required"],h20["required"])
    if not (0.<=both<=.25 and floor<=sync<=.25):
        raise ValueError("invalid two-horizon weights")
    return dict(five=h5,twenty=h20,floor=floor,slow=signed_trend,XBOTH=both,XSYNC=sync)


def step(item,models):
    ans = core.step(item,models)
    if not ans["active"]:
        ans.update(two_window=None,targets={k:[] for k in RULES})
        return ans
    f = ans["facts"]
    up = f["choose_long"]
    shock = item["shock"]
    main,other = shock["long"],shock["short"]
    if not up:
        main,other = other,main
    plan = protection(main,other,f["floor"],f["slow"]*(1. if up else -1.))
    for a,b in [("required","full_guard"),("cap","limit"),("observed","rms")]:
        if abs(plan["twenty"][a]-f[b])>1.e-12:
            raise ValueError("single-window protection did not reconcile")
    market = core.policy.Market.pretrade(item["market"])
    legs = core.policy.sleeves(market,"BUDGET")[:2]
    ans["two_window"] = plan
    ans["targets"] = {k:core.holdings(core.policy.positions(legs,up,plan[k])) for k in RULES}
    f["protect"] = {k:plan[k] for k in RULES}
    return ans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",required=True,type=Path)
    parser.add_argument("--weights",type=Path)
    parser.add_argument("--arm",choices=RULES)
    parser.add_argument("--top",type=int,default=5)
    opts = parser.parse_args()
    if not 0<=opts.top<=50:
        parser.error("select 0–50 contributors")
    try:
        result = step(core.parse(opts.case.read_text("utf-8-sig")),core.load_models(opts.weights))
        if result["active"]:
            result["decision"]["tokens"] = result["decision"]["tokens"][:opts.top]
        if opts.arm:
            result["targets"] = {opts.arm:result["targets"][opts.arm]}
        print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
    except (OSError,ValueError,KeyError,TypeError,IndexError,ArithmeticError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
