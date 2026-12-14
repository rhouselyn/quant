"""Select executable stock baskets that reproduce the native encoder's two reference baskets."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import run_gaussian_direction as gaussian
import run_self_priced_accounts as account
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT = study.ROOT,Path(__file__).resolve().parent.parent
GAUSS = ROOT/"outputs/gaussian_direction_v1/a001"
ACCT = ROOT/"outputs/self_priced_accounts_v1/a001"
CANDIDATES = ("TRACK_BCE","TRACK_VALUE","COST_VALUE")
CONTROLS = ("RANK_BCE","RANK_VALUE")


def dump(name,v):
    save(OUT/name,lambda p:p.write_text(json.dumps(v,indent=2,allow_nan=False),encoding="utf8"))


def optimize(block,reference,cap,held,kind):
    """One-for-one replacements, with ranks providing the start and deterministic tie breaks."""
    assert len(block)>=cap and len(held)==len(block) and block.ndim==2
    used = np.arange(cap)
    target = reference.mean(0)
    unit_cost = .002/cap if kind=="COST_VALUE" else 0.
    def distance(error):
        return np.mean(error*error,axis=-1) if kind=="TRACK_BCE" else np.sum(abs(error),axis=-1)
    def objective(indices):
        delta = block[indices].mean(0)-target
        return float(distance(delta)+unit_cost*np.count_nonzero(~held[indices]))
    first = objective(used)
    current = first
    steps = 0
    if kind not in CONTROLS:
        for _ in range(50):
            left = np.setdiff1d(np.arange(len(block)),used,assume_unique=True)
            if not len(left):
                break
            error = block[used].mean(0)-target
            diff = error+(block[left][None,:,:]-block[used][:,None,:])/cap
            new_names = np.count_nonzero(~held[used])+held[used,None].astype(int)-held[left]
            cost = distance(diff)+unit_cost*new_names
            i,j = np.unravel_index(np.argmin(cost),cost.shape)
            if cost[i,j] >= current-1e-13:
                break
            used[i] = left[j]
            new = objective(used)
            assert new < current and len(np.unique(used))==cap
            current,steps = new,steps+1
    return used,first,current,steps


def economic_weights(model):
    beta = np.zeros(774)
    beta[np.asarray(model["keep"],dtype=bool)] = np.asarray(model["MEAN"][1])/model["scale"]
    return beta.reshape(3,2,129)


def preflight():
    rng = np.random.default_rng(416)
    features = rng.normal(size=(20,6))
    for mode in (*CANDIDATES,*CONTROLS):
        used,start,end,steps = optimize(features,features[10:],10,np.zeros(20,bool),mode)
        assert end<=start and len(set(used))==10
        if mode in CANDIDATES:
            assert end<start and steps>0
    close = np.array([[.0001],[0.]])
    assert optimize(close,close[1:],1,np.array([True,False]),"TRACK_VALUE")[0][0]==1
    assert optimize(close,close[1:],1,np.array([True,False]),"COST_VALUE")[0][0]==0
    model = json.loads((GAUSS/"fit.json").read_text())
    w = economic_weights(model)
    a = rng.normal(size=(10,774))
    b = rng.normal(size=(10,774))
    np.testing.assert_allclose(gaussian.predict(model,a,"MEAN")-gaussian.predict(model,b,"MEAN"),(a-b)@w.ravel(),atol=1e-10)
    dump("fit.json",dict(value=sha(GAUSS/"fit.json"),original_weeks=model["train_weeks"],
                         swaps=True,cost_band=True,closed_form=True,
                         heads={s:sha(account.model_path(s)) for s in gaussian.SEEDS}))


def cache(days):
    import rank_risk_parent as rank
    scores,arrays,heads = [],[],[]
    for s in gaussian.SEEDS:
        with np.load(account.native.cache(s)) as f:
            ix = pd.DatetimeIndex(f["dates"]).get_indexer(days)
            assert min(ix)>=0
            if scores:
                np.testing.assert_array_equal(names,f["symbols"])
                np.testing.assert_array_equal(mask,f["available"][ix])
            names,mask = f["symbols"],f["available"][ix]
            scores.append(rank.standard_scores(f["score"][ix],mask))
            arrays.append(f["z"][ix])
        heads.append(torch.load(account.model_path(s),weights_only=True,map_location="cpu"))
    ranks = np.mean(scores,axis=0)
    groups = rank.groups_for(dict(symbols=names,available=mask,score=ranks),days)
    return names,mask,ranks,arrays,heads,groups


def pool_vector(stocks,long_ids,short_ids):
    row = np.empty((2,129))
    row[:,:128] = [stocks[ids].mean(0,dtype=float) for ids in (long_ids,short_ids)]
    row[:,128] = [1.,-1.]
    return row


def forecasts(pooled,heads,model):
    fixed = []
    for cp,u in zip(heads,pooled):
        _,a,b = account.representation(cp,u[None])
        fixed.append(a.sum()+b)
    value = gaussian.predict(model,np.asarray(pooled).reshape(1,774),"MEAN").item()
    return float(np.mean(fixed)),value


def coordinates(stocks,heads,weights,requests,side):
    # Stock-independent shifts (side code, projection bias, centering) cancel for equal-mass baskets.
    fixed,values = [],[]
    for k,(z,c) in enumerate(zip(stocks,heads)):
        block = z[requests].astype(float)
        weight = c["state"]["proj.weight"][:,:128].numpy()/c["sd"][:128].numpy()
        fixed.append(block@weight.T)
        values.append(block@weights[k,side,:128])
    return np.concatenate(fixed,axis=1),np.column_stack(values)


def evaluate(phase):
    sig = study.calendar(phase)
    arms = ["BASE",*CANDIDATES,*CONTROLS] if phase=="validation" else study.phase_arms(OUT,phase,CANDIDATES)
    frame,schedule,original = study.phase_inputs(phase,sig)
    plans = {a:{d:{} for d in sig.index} for a in arms}
    for d,z in sig.dropna().items():
        side,g,n = ("long",1,20) if z>0 else ("short",-1,10)
        plans["BASE"][d] = {(g,s):1/n for s in original.get((d,side),[])[:n]}
    if len(arms)>1:
        state = json.loads((OUT/"fit.json").read_text())
        assert state["value"]==sha(GAUSS/"fit.json")
        model = json.loads((GAUSS/"fit.json").read_text())
        weights = economic_weights(model)
        names,mask,ranks,embeds,heads,groups = cache(sig.index)
        context = frame.set_index(["date","symbol"])[["amount","short_ok"]]
        forecasts_log,choices = [],[]
        last = {a:{1:set(),-1:set()} for a in arms[1:]}
        for i,(d,old_direction) in enumerate(sig.items()):
            l,s = groups[i]
            if len(l)<40 or len(s)<10:
                assert not np.isfinite(old_direction)
                last = {a:{1:set(),-1:set()} for a in arms[1:]}
                continue
            ref = (l[:40],s[:10])
            stocks = [z[i] for z in embeds]
            frozen,market_value = forecasts([pool_vector(z,*ref) for z in stocks],heads,model)
            assert np.isfinite(old_direction) and abs(frozen-old_direction)<3e-6,(d,frozen,old_direction)
            valid = np.flatnonzero(mask[i]&np.isfinite(ranks[i]))
            c = context.xs(d).reindex(names[valid])
            liquid = c.amount.where(c.amount.gt(0)).rank(pct=True).gt(.6)&c.short_ok.fillna(False)
            permitted = valid[liquid.to_numpy(bool)]
            longs = valid[np.lexsort((names[valid],-ranks[i,valid]))[:100]]
            shorts = permitted[np.lexsort((names[permitted],ranks[i,permitted]))[:50]]
            if min(len(longs)/20,len(shorts)/10)<1:
                last = {a:{1:set(),-1:set()} for a in arms[1:]}
                continue
            sides = []
            for j,ids in enumerate((longs,shorts)):
                both = np.r_[ids,ref[j]]
                fixed,value = coordinates(stocks,heads,weights,both,j)
                sides.append((ids,fixed,value))
            for a in arms[1:]:
                raw_bce = a.endswith("BCE")
                chosen = []
                record = dict(date=d,arm=a,old_logit=frozen,old_value=market_value)
                for j,(ids,fixed,value) in enumerate(sides):
                    sign,cap,tag = (1,20,"long") if j==0 else (-1,10,"short")
                    x = fixed if raw_bce else value
                    held = np.isin(ids,list(last[a][sign]))
                    picks,start,end,steps = optimize(x[:len(ids)],x[len(ids):],cap,held,a)
                    selected = ids[picks]
                    chosen.append(selected)
                    record.update({tag+"_before":start,tag+"_after":end,tag+"_swaps":steps,
                                   tag+"_reference_names":len(set(selected)&set(ref[j]))})
                logit,estimate = forecasts([pool_vector(z,*chosen) for z in stocks],heads,model)
                long = (logit if raw_bce else estimate)>0
                j,sign,cap = (0,1,20) if long else (1,-1,10)
                plans[a][d] = {(sign,n):1/cap for n in names[chosen[j]]}
                last[a] = {sign:set(chosen[j]),-sign:set()}
                record.update(logit=logit,value=estimate,side=sign)
                forecasts_log.append(record)
                for leg,selected in zip(("long","short"),chosen):
                    choices.extend(dict(date=d,arm=a,leg=leg,symbol=names[k]) for k in selected)
        logs = pd.DataFrame(forecasts_log)
        save(OUT/f"{phase}_signals.csv",lambda p:logs.to_csv(p,index=False))
        save(OUT/f"{phase}_members.parquet",lambda p:pd.DataFrame(choices).to_parquet(p,index=False))
    pairs = [study.ledger(OUT,phase,a,frame,schedule,plans[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,lambda t,a:a in CANDIDATES and account.prior.gate(t,a),account.prior.gate)


def publish(attempt):
    src = ACCT/"source"
    deps = [p for p in src.glob("*.py") if p.name!="weekly_policy_study.py"]
    deps.append(GAUSS/"source/run_gaussian_direction.py")
    files = [GAUSS/"fit.json",ACCT/"complete.json",*(account.model_path(s) for s in gaussian.SEEDS),
             *(account.native.cache(s) for s in gaussian.SEEDS),*(ROOT/"data/margin_eligibility").glob("*Q*.json")]
    study.publish("tracking_baskets",attempt,Path(__file__),ROOT/"docs/research_20261203_tracking_baskets_protocol.md",deps,files,
                  {"preflight":["fit.json"],"validation":["selection.json","validation_members.parquet","validation_signals.csv"],
                   "history":["complete.json","test_metrics.csv"]},prerequisite=["gaussian_direction_a001_history","self_priced_accounts_a001_history"])


if __name__=="__main__":
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            {"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
