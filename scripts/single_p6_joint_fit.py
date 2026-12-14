"""One P6 temporal encoder trained against the joint law of real simple returns."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

import single_p6_returns as p

OUT=Path(__file__).resolve().parents[1]
ARMS=("native","diag","joint")


def dataset(phase):
    raw=p.directory(phase)
    cfg=yaml.safe_load((p.RUN/"config.yaml").read_text(encoding="utf8"))
    cfg.update(cache_path=str(raw/"weekly.parquet"),market_path=str(raw/"market_features.csv"),
               universe_path=str(raw/"universe.csv"),scores_only=True,
               frozen_preprocessing=p.read(p.RUN/"preprocessing.json"))
    data=p.arrays(cfg)
    dates=pd.DatetimeIndex(data[6])
    start,end=p.phase_days(phase)
    indices=np.flatnonzero((dates>=start)&(dates<end)&data[4].any(axis=1))
    assert len(indices) and min(indices)>=cfg["lookback"]-1
    if phase!="train":
        return cfg,data,indices,None
    labels=pd.read_parquet(raw/"labels.parquet",columns=[*p.KEY,"ret","valid","exit_at","label_available_at"])
    mature=labels.valid & (labels.exit_at<=labels.label_available_at) & (labels.label_available_at<pd.Timestamp("2018",tz="Asia/Shanghai"))
    observed=labels.loc[mature].set_index(p.KEY,verify_integrity=True).ret
    keys=pd.MultiIndex.from_product([dates,data[7]],names=p.KEY)
    y=np.expm1(observed.reindex(keys).to_numpy().reshape(data[4].shape)).astype(np.float32)
    y[~data[4]]=np.nan
    return cfg,data,indices[np.isfinite(y[indices]).any(axis=1)],y


def model_for(cfg,data,arm,tau):
    model=p.build_model(cfg,data[8],data[9]).cuda().eval()
    model.load_state_dict(torch.load(p.RUN/"epoch_8.pt",weights_only=True,map_location="cpu"))
    model.encoder.requires_grad_(False)
    model.encoder.blocks[-1].requires_grad_(True)
    model.faithful=False
    if arm=="joint":
        model.register_parameter("log_market_vol",torch.nn.Parameter(torch.tensor(np.log(tau),device="cuda",dtype=torch.float32)))
    return model


def joint_score(y,mean,variance,tau2):
    inv=variance.reciprocal()
    precision=inv.sum()
    residual=y-mean
    center=(inv*residual).sum()/precision
    q=(inv*(residual-center).square()).sum()+center.square()*precision/(1+tau2*precision)
    det=variance.log().sum()+torch.log1p(tau2*precision)
    return .5*((q+det)/len(y)+np.log(2*np.pi))


def update(model,opt,arm,cfg,data,y,indices):
    opt.zero_grad(set_to_none=True)
    values=[]
    for index in indices:
        batch=p.make_batch(data,[index],cfg,torch.device("cuda"))
        output=model(*batch)
        valid=np.isfinite(y[index])
        keep=torch.as_tensor(valid,device="cuda")
        mu=output["mu_log"][0,keep]
        s2=output["scale_log"][0,keep].square()
        mean=torch.expm1(mu+.5*s2)
        variance=torch.exp(2*mu+s2)*torch.expm1(s2)
        tau2=torch.exp(2*model.log_market_vol) if arm=="joint" else mu.new_zeros(())
        actual=torch.from_numpy(y[index,valid]).cuda()
        loss=joint_score(actual,mean,variance,tau2)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite weekly financial likelihood")
        (loss/len(indices)).backward()
        values.append(float(loss.detach()))
    block=list(model.encoder.blocks[-1].parameters())
    if not any(param.grad is not None and torch.count_nonzero(param.grad).item() for param in block):
        raise ValueError("zero gradient in the trainable temporal block")
    if not all(torch.isfinite(param.grad).all() for param in model.parameters() if param.grad is not None):
        raise ValueError("nonfinite gradient")
    opt.step()
    return float(np.mean(values))


def state_dict(model,opt,cursor,losses):
    return dict(model=model.state_dict(),optimizer=opt.state_dict(),cursor=cursor,losses=losses,
                cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())


def resume(path,model,opt):
    state=torch.load(path,map_location="cpu",weights_only=True)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    return state["cursor"],state["losses"]


def optimizer(model):
    return torch.optim.Adam((param for param in model.parameters() if param.requires_grad),lr=1e-4)


def estimate_tau(y,indices):
    value=float(np.nanmean(y[indices],axis=1).std(ddof=1))
    assert np.isfinite(value) and value>0
    return value


def fit(arm):
    cfg,data,indices,y=dataset("train")
    model=model_for(cfg,data,arm,estimate_tau(y,indices))
    original={k:v.detach().cpu().clone() for k,v in model.encoder.blocks[-1].state_dict().items()}
    opt=optimizer(model)
    batches=[]
    for epoch in range(2):
        shuffled=np.random.default_rng(42+epoch).permutation(indices)
        batches.extend(shuffled[i:i+4] for i in range(0,len(shuffled),4))
    path=OUT/(arm+"_training.pt")
    cursor,losses=resume(path,model,opt) if path.exists() else (0,[])
    assert cursor==len(losses) and cursor<=len(batches)
    for j in range(cursor,len(batches)):
        losses.append(update(model,opt,arm,cfg,data,y,batches[j]))
        if (j+1)%16==0 or j+1==len(batches):
            p.save(path,lambda tmp:torch.save(state_dict(model,opt,j+1,losses),tmp))
            print(arm,j+1,len(batches),losses[-1],flush=True)
    delta=sum(float((v.detach().cpu().double()-original[k].double()).square().sum())
              for k,v in model.encoder.blocks[-1].state_dict().items())**.5
    assert delta>0 and np.isfinite(delta)
    p.note(OUT/(arm+"_fit.json"),dict(steps=len(batches),epochs=2,dates=len(indices),
              stock_outcomes=int(np.isfinite(y[indices]).sum()),last_block_change_l2=delta,
              last_nll=losses[-1],state_sha=p.sha(path),market_vol=float(model.log_market_vol.exp().detach()) if arm=="joint" else 0.))


def preflight_cpu():
    y=torch.tensor([.1,-.02,.05],dtype=torch.float64)
    mean=torch.tensor([.03,.01,.02],dtype=torch.float64,requires_grad=True)
    var=torch.tensor([.006,.01,.003],dtype=torch.float64,requires_grad=True)
    for t in (0.,.0016):
        tau=torch.tensor(t,dtype=torch.float64,requires_grad=True)
        covariance=torch.diag(var)+tau*torch.ones((3,3),dtype=torch.float64)
        reference=-torch.distributions.MultivariateNormal(mean,covariance).log_prob(y)/len(y)
        loss=joint_score(y,mean,var,tau)
        torch.testing.assert_close(loss,reference,rtol=1e-12,atol=1e-12)
        for v,w in zip(torch.autograd.grad(loss,(mean,var,tau)),torch.autograd.grad(reference,(mean,var,tau))):
            torch.testing.assert_close(v,w,atol=1e-10,rtol=1e-10)
    p.note(OUT/"cpu.json",{"dense_value_and_gradients":True})


def preflight_gpu():
    cfg,data,indices,y=dataset("train")
    tau=estimate_tau(y,indices)
    for arm in ("diag","joint"):
        m=model_for(cfg,data,arm,tau)
        opt=optimizer(m)
        update(m,opt,arm,cfg,data,y,indices[-2:-1])
        checkpoint=OUT/(arm+"_probe.pt")
        p.save(checkpoint,lambda tmp:torch.save(state_dict(m,opt,1,[]),tmp))
        update(m,opt,arm,cfg,data,y,indices[-1:])
        expected={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
        resume(checkpoint,m,opt)
        update(m,opt,arm,cfg,data,y,indices[-1:])
        for k,v in m.state_dict().items():
            torch.testing.assert_close(v.cpu(),expected[k],rtol=1e-5,atol=2e-7)
        del m,opt
    p.note(OUT/"gpu.json",{"real_temporal_update_and_resume":True})


@torch.inference_mode()
def score(arm,phase):
    p.OUT=OUT
    dest=OUT/(phase+"_"+arm)
    dest.mkdir(exist_ok=True)
    if phase=="history" and arm not in p.history_gate():
        p.note(dest/"index.json",{"skipped":"validation gate"})
        return
    cfg,data,indices,_=dataset(phase)
    m=model_for(cfg,data,arm,.03)
    if arm!="native":
        path=OUT/(arm+"_training.pt")
        assert p.sha(path)==p.read(OUT/(arm+"_fit.json"))["state_sha"]
        m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
    dates=pd.DatetimeIndex(data[6]);names=np.asarray(data[7]);parts=[]
    for pos in range(0,len(indices),24):
        path=dest/f"part_{pos:04d}.parquet"
        parts.append(path.name)
        if p.checked_part(path):
            continue
        values=[]
        for i in range(pos,min(len(indices),pos+24),3):
            idx=indices[i:i+3]
            output=m(*p.make_batch(data,idx,cfg,torch.device("cuda")))
            pred=torch.expm1(output["mu_log"]+.5*output["scale_log"].square()).cpu().numpy()
            for j,t in enumerate(idx):
                mask=data[4][t]
                assert np.isfinite(pred[j,mask]).all()
                values.append(pd.DataFrame(dict(date=dates[t],symbol=names[mask],score=pred[j,mask])))
        p.save(path,lambda tmp:pd.concat(values,ignore_index=True).to_parquet(tmp,index=False))
        p.note(path.with_suffix(".json"),{"sha256":p.sha(path)})
    p.note(dest/"index.json",dict(parts=parts,weeks=len(indices)))


def evaluate(phase):
    p.OUT=OUT
    arms=list(ARMS) if phase=="validation" else p.history_gate()
    if not arms:
        p.note(OUT/"complete.json",dict(history="withheld",passed=[]))
        return
    raw=p.directory(phase);tape=p.DATA/"replay_inputs_full"
    frame,calendar,_=p.phase_proxy(raw,p.read(raw/"manifest.json"),tape/"raw_open.parquet",tape/"eligibility.parquet",phase=phase)
    start,end=p.phase_days(phase)
    calendar=calendar.loc[(calendar.date>=start)&(calendar.date<end)]
    assert len(calendar)==(153 if phase=="validation" else 295)
    frame=frame.loc[frame.date.isin(calendar.date)]
    refs=p.read(OUT/"reference.json")[phase]
    rows,weeks,events,passed=[],[],[],[]
    for arm in arms:
        dest=OUT/(phase+"_"+arm)
        paths=[dest/n for n in p.read(dest/"index.json")["parts"]]
        assert all(p.checked_part(path) for path in paths)
        scores=pd.concat([pd.read_parquet(path) for path in paths])
        f=frame.merge(scores,on=p.KEY,how="left",validate="one_to_one")
        assert set(f.loc[f.score.notna(),"date"])==set(calendar.date)
        decision={d:p.orders(g,"score") for d,g in f.groupby("date")}
        ok=True
        for fee,borrow in p.FEES:
            w,e=p.replay(f,calendar.date,(20,10,0.,0.),fee,borrow,target_picker=lambda g,*_:decision[g.date.iloc[0]])
            w=w.merge(calendar[["date","entry_at","exit_at"]],on="date",validate="one_to_one")
            m=p.independently_calculated(w)
            v=[float(m["cagr"]),float(w.net.mean()*10000),float(m["max_drawdown"])]
            ref=refs[str(fee)]
            good=v[0]>=ref[0] and v[1]>=ref[1] and v[2]<=ref[2]
            rows.append(dict(arm=arm,fee=fee,cagr=v[0],mean_bps=v[1],max_drawdown=v[2],weeks=len(w),passed=good))
            ok &= good
            weeks.append(w.assign(arm=arm,fee=fee))
            if fee==10 and len(e): events.append(e.assign(arm=arm))
        if ok: passed.append(arm)
    file=OUT/(phase+"_metrics.csv")
    p.save(file,lambda tmp:pd.DataFrame(rows).to_csv(tmp,index=False))
    p.save(OUT/(phase+"_weeks.parquet"),lambda tmp:pd.concat(weeks).to_parquet(tmp,index=False))
    p.save(OUT/(phase+"_orders.parquet"),lambda tmp:(pd.concat(events) if events else pd.DataFrame()).to_parquet(tmp,index=False))
    p.note(OUT/("validation_lock.json" if phase=="validation" else "complete.json"),dict(passed=passed,metrics_sha=p.sha(file)))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=="__main__":
    torch.manual_seed(42)
    torch.set_num_threads(2)
    action=sys.argv[1]
    if action=="cpu": preflight_cpu()
    elif action=="gpu": preflight_gpu()
    elif action=="fit": fit(sys.argv[2])
    elif action=="score": score(*sys.argv[2:])
    elif action=="evaluate": evaluate(sys.argv[2])
    else: raise ValueError(action)
