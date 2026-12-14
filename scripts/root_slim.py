"""ROOT with four stateless protection rules. Offline, no brokerage or market access."""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SEEDS = (42,43,44)
RULES = ("PULSE","DEPTH","UNION","SPLIT")
WEIGHTS = {
    42: "4c8e1e7611555c92d33533fc2074f4fbbc3f086de978a18de4e79c0c2273f04d",
    43: "42c0dcb2c7d22aba4b92fce5729467efd1acd2b9ef5323ee51bd91969c921dd1",
    44: "6a1531b40191f6938665bdabc428bdc16edb4c1c4bf55a84ebe2f1c109c157c3",
}
EPS = 1.e-14


def parse(raw):
    def unique(pairs):
        out = dict(pairs)
        if len(out)!=len(pairs):
            raise ValueError("duplicate JSON key")
        return out
    def fail(_):
        raise ValueError("invalid number")
    return json.loads(raw,object_pairs_hook=unique,parse_constant=fail)


def weights(root=None):
    folder = Path(root) if root else Path(__file__).resolve().parent/"weights"
    models = {}
    for s,step in zip(SEEDS,(100,14,81),strict=True):
        data = (folder/f"s{s}.json").read_bytes()
        if hashlib.sha256(data).hexdigest()!=WEIGHTS[s]:
            raise ValueError(f"incorrect hash for s{s}")
        q = parse(data)
        if (q["seed"],q["chosen"],q["objective"],q["arm"])!=(s,step,"ROOT","RESID"):
            raise ValueError(f"unexpected model s{s}")
        model = {k:np.array(v,dtype=np.float64) for k,v in q["params"].items()}
        model.update(center=np.array(q["center"],float),scale=np.array(q["scale"],float),step=step)
        models[s] = model
    return models


def as_day(text):
    if not isinstance(text,str) or date.fromisoformat(text).isoformat()!=text:
        raise ValueError("use a valid YYYY-MM-DD date")
    return text


def keys(value,required):
    if not isinstance(value,dict) or set(value)!=set(required):
        raise ValueError("unexpected field set, expected "+", ".join(required))


def number(x):
    if type(x) not in (int,float) or not math.isfinite(x):
        raise ValueError("numeric value required")
    return float(x)


def identifiers(array,n):
    if (not isinstance(array,list) or len(array)!=n or not all(isinstance(x,str) and x.strip() for x in array)
            or len(set(array))!=n):
        raise ValueError(f"{n} distinct symbols required")


def vector(data,shape):
    z = np.asarray(data)
    if z.shape!=shape or z.dtype.kind not in "fiu" or not np.isfinite(z).all():
        raise ValueError("expected finite numeric values with shape "+str(shape))
    return z.astype(float,copy=False)


def inspect(item):
    keys(item,("version","market","features","shock"))
    if item["version"]!="plain/1":
        raise ValueError("a plain/1 case is required")
    m = item["market"]
    day = as_day(m["date"])
    if m["active"] is False:
        keys(m,("date","active"))
        if item["features"] is not None or item["shock"] is not None:
            raise ValueError("cash weeks cannot use active inputs")
        return day,None
    keys(m,("date","active","trend","b0","p6","t2"))
    if m["active"] is not True:
        raise ValueError("invalid weekly eligibility")
    number(m["trend"])
    if not isinstance(m["b0"],dict):
        raise ValueError("expected a B0 weight map")
    identifiers(list(m["b0"]),20)
    if not all(number(w)>0. for w in m["b0"].values()) or abs(math.fsum(m["b0"].values())-1.)>1.e-10:
        raise ValueError("invalid long weights")
    for key in ("p6","t2"):
        identifiers(m[key],10)
    f = item["features"]
    keys(f,("symbols","x42","x43","x44"))
    identifiers(f["symbols"],50)
    x = {s:vector(f[f"x{s}"],(50,129)) for s in SEEDS}
    if not all(np.all(y[:40,-1]==1.) and np.all(y[40:,-1]==-1.) for y in x.values()):
        raise ValueError("expected forty +1 and ten -1 side indicators")
    z = item["shock"]
    keys(z,("date","through","sessions","long","short"))
    calendar = [as_day(k) for k in z["sessions"]]
    if (z["date"]!=day or len(calendar)!=272 or sorted(set(calendar))!=calendar
            or calendar[-1]!=as_day(z["through"]) or calendar[-1]>day):
        raise ValueError("need a complete price calendar through the current decision")
    for side in ("long","short"):
        vector(z[side],(272,))
    return day,x


def means(inputs):
    """First pair of means is unchanged. Each subsequent row omits one input."""
    a,b = inputs[:40],inputs[40:]
    result = np.empty((51,2,129))
    result[:,0],result[:,1] = a.mean(0),b.mean(0)
    result[1:41,0] = (a.sum(0)-a)/39.
    result[41:,1] = (b.sum(0)-b)/9.
    return result


def leg_values(centers,p):
    def norm(x,layer):
        centered = x-x.mean(axis=-1,keepdims=True)
        div = np.sqrt(np.mean(centered*centered,axis=-1,keepdims=True)+1.e-5)
        return centered/div*p[layer+".weight"]+p[layer+".bias"]

    def linear(x,layer):
        return np.einsum("...i,ki->...k",x,p[layer+".weight"])+p[layer+".bias"]

    x = (centers-p["center"])/p["scale"]
    q = norm(linear(x,"proj"),"norm")
    v = linear(q,"ffn.0")
    sig = np.fromiter((math.erfc(-z/math.sqrt(2.)) for z in v.flat),float,count=v.size).reshape(v.shape)
    residual = norm(q+linear(.5*v*sig,"ffn.2"),"final_norm")
    return np.sum(residual*p["output.weight"].reshape(2,32),axis=-1)


def direction(features,identities,models):
    results = []
    all_scores = []
    for s in SEEDS:
        m = models[s]
        raw = leg_values(means(features[s]),m)
        bias = float(m["output.bias"][0])
        z = raw.sum(1)+bias
        if not np.isfinite(z).all():
            raise ValueError("nonfinite head score")
        results.append(dict(seed=s,step=m["step"],long=float(raw[0,0]),short=float(raw[0,1]),
                            bias=bias,score=float(z[0])))
        all_scores.append(z)
    z = np.array(all_scores).mean(0)
    side = bool(z[0]>0.)
    impact = [dict(rank=i+1 if i<40 else i-39,side=1 if i<40 else -1,symbol=name,
                   score_without=float(v),difference=float(z[0]-v),flip=bool((v>0.)!=side))
              for i,(name,v) in enumerate(zip(identities,z[1:],strict=True))]
    impact.sort(key=lambda r:-abs(r["difference"]))
    return dict(score=float(z[0]),main_long=side,heads=results,flips=sum(r["flip"] for r in impact),omit=impact)


def quantile(values):
    v = sorted(float(x) for x in values)
    q,r = divmod(9*(len(v)-1),10)
    return v[q]+(v[q+1]-v[q])*(r/10.)


def paths(z):
    capital = np.cumprod(1.-z,axis=-1)
    if not np.isfinite(capital).all() or np.min(capital)<=0.:
        raise ValueError("invalid stress path")
    return 1.-capital[...,-1]/np.maximum(1.,np.max(capital,axis=-1))


def guards(main,other,slow):
    """Evaluate the pure main basket first. There is no previous target or base hedge."""
    a = vector(main,(272,))
    b = vector(other,(272,))
    against = number(slow)<0.
    windows = {}
    for width in (5,20):
        daily = np.maximum(a,0.)**2
        # 252-width+1 complete periods wholly inside the preceding reference span.
        variance = np.convolve(daily[:252],np.ones(width)/width,mode="valid")
        upper = quantile(np.sqrt(variance))
        observed = float(np.sqrt(np.sum(daily[-width:])/width))
        high = observed>upper+EPS
        h = min(.25,.5*(1.-upper/observed)) if against and high else 0.
        windows[width] = dict(observed=observed,limit=upper,high=high,hedge=h)
    pulse = min(v["hedge"] for v in windows.values())
    mat = a[np.arange(233)[:,None]+np.arange(20)]
    budget = quantile(paths(mat))
    curve = np.arange(26)[:,None]/100.
    scenarios = paths((1.-curve)*a[-20:]+curve*b[-20:])
    amount = float(scenarios[0])
    at = 0
    reason = "within_budget"
    if amount>budget+EPS:
        reason = "trend_supports_main"
        if against:
            below = np.flatnonzero(scenarios<=budget+EPS)
            if len(below):
                at,reason = int(below[0]),"first_feasible"
            else:
                at = int(np.flatnonzero(scenarios<=min(scenarios)+EPS)[0])
                reason = "smallest_loss"
    depth = at/100.
    protects = dict(PULSE=pulse,DEPTH=depth,UNION=max(pulse,depth),SPLIT=.5*(pulse+depth))
    return dict(slow_signed=slow,opposed=against,five=windows[5],twenty=windows[20],
                loss=amount,budget=budget,minimum=float(scenarios.min()),at_depth=float(scenarios[at]),
                reason=reason,protect=protects)


def baskets(m):
    p,t = m["p6"],m["t2"]
    new = len(set(t)-set(p))
    fraction = min(.5,1./new) if new else 0.
    short = {}
    for roster,part in ((p,1.-fraction),(t,fraction)):
        for name in roster:
            if part:
                short[name] = short.get(name,0.)+part/10.
    if abs(math.fsum(short.values())-1.)>EPS or math.fsum(short[k] for k in set(t)-set(p))>.1+EPS:
        raise ValueError("incorrect short allocation")
    return m["b0"],short,new,fraction


def step(case,models):
    day,x = inspect(case)
    if x is None:
        return dict(date=day,active=False,decision=None,facts=None,targets={k:[] for k in RULES})
    m,shock = case["market"],case["shock"]
    decision = direction(x,case["features"]["symbols"],models)
    up = decision["main_long"]
    slow = (m["trend"]+.12*7/365)*(1. if up else -1.)
    sides = ("long","short") if up else ("short","long")
    facts = guards(shock[sides[0]],shock[sides[1]],slow)
    long,short,count,blend = baskets(m)
    facts.update(through=shock["through"],new_names=count,t2_blend=blend,short_shift=count*blend/10.)
    targets = {}
    for k,h in facts["protect"].items():
        if not 0<=h<=.25:
            raise ValueError("bad risk allocation")
        result = []
        for s,leg in ((1,long),(-1,short)):
            gross = (1.-h) if ((s>0)==up) else h
            if gross:
                result.extend(dict(side=s,symbol=name,weight=gross*w) for name,w in sorted(leg.items()))
        if abs(math.fsum(r["weight"] for r in result)-1.)>1.e-10:
            raise ValueError("gross target not normalized")
        targets[k] = result
    return dict(date=day,active=True,decision=decision,facts=facts,targets=targets)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case",type=Path,required=True)
    cli.add_argument("--arm",choices=RULES)
    cli.add_argument("--top",type=int,default=5,help="number of omission sensitivities to show")
    cli.add_argument("--weights",type=Path)
    opts = cli.parse_args()
    if not 0<=opts.top<=50:
        cli.error("top must be between 0 and 50")
    try:
        res = step(parse(opts.case.read_text("utf-8-sig")),weights(opts.weights))
        if res["active"]:
            res["decision"]["omit"] = res["decision"]["omit"][:opts.top]
        if opts.arm:
            res["targets"] = {opts.arm:res["targets"][opts.arm]}
        print(json.dumps(res,ensure_ascii=False,allow_nan=False,indent=2))
    except (ValueError,KeyError,IndexError,TypeError,ArithmeticError,OSError) as err:
        cli.error(str(err))


if __name__=="__main__":
    main()
