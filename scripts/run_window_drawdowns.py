"""Train an interpretable allocation head on compounded paths and their drawdowns."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import run_net_wealth_books as wealth
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
PARENT = ROOT/"outputs/net_wealth_books_v1/a001"
ARMS = ("LOG","CDAR","CASH")
WIDTH = 26


def dump(name, obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,allow_nan=False,indent=2),encoding="utf8"))


def stocks(x,mask):
    state = json.loads((PARENT/"stocks.json").read_text())["files"]
    legs = []
    with torch.no_grad():
        for j,cap in enumerate(wealth.CAPS):
            path = PARENT/f"GROWTH_{j}.pt"
            assert sha(path)==state[path.name]
            net = wealth.stock_net()
            net.load_state_dict(torch.load(path,weights_only=True)["model"])
            leg = [wealth.hard_top(net(x[i:i+32]).squeeze(-1),mask[i:i+32,j],cap) for i in range(0,len(x),32)]
            legs.append(torch.cat(leg))
    return torch.stack(legs,dim=1)


def path_returns(weights,returns,days):
    previous = torch.zeros_like(weights[:,0])
    net_path = []
    for j in range(weights.shape[1]):
        w,r = weights[:,j],returns[:,j]
        turnover = (w-previous).abs().sum((1,2))
        pnl = ((w[:,0]-w[:,1])*r).sum(1)
        net = pnl - .001*turnover - w[:,1].sum(1)*.0835*days[:,j]/365
        net_path.append(net)
        previous = w*(1+r[:,None])/(1+net[:,None,None])
    result = torch.stack(net_path,dim=1)
    assert torch.isfinite(result).all() and result.min()>-1
    return result


def objective(net,kind):
    log_path = torch.log1p(net).cumsum(1)
    high = torch.cat((torch.zeros_like(log_path[:,:1]),log_path),dim=1).cummax(1).values[:,1:]
    dd = -(log_path-high).expm1()
    worst = dd.topk(3,dim=1).values.mean(1)
    loss = -log_path[:,-1] if kind=="LOG" else worst-log_path[:,-1]
    return loss.mean()*100/net.shape[1]


def fit(kind,x,book,r,days,starts,path,steps=200):
    torch.manual_seed(42)
    head = nn.Linear(x.shape[-1],3 if kind=="CASH" else 2)
    opt = torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.01)
    step = 0
    if path.exists():
        cp = torch.load(path,weights_only=True)
        head.load_state_dict(cp["model"])
        opt.load_state_dict(cp["opt"])
        step = cp["step"]
    schedule = np.random.default_rng(42).choice(starts,(steps,4))
    for i in range(step,steps):
        ix = schedule[i,:,None]+np.arange(WIDTH)
        shares = head(x[ix]).softmax(-1)[...,:2,None]
        loss = objective(path_returns(book[ix]*shares,r[ix],days[ix]),kind)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (i+1)%50==0 or i+1==steps:
            save(path,lambda p:torch.save(dict(model=head.state_dict(),opt=opt.state_dict(),step=i+1),p))
    return head


def preflight():
    a = torch.tensor([[-.1,.1,-.1,.1]],dtype=torch.float64)
    b = a[:,[0,2,1,3]]
    torch.testing.assert_close(objective(a,"LOG"),objective(b,"LOG"))
    assert objective(a,"CDAR")<objective(b,"CDAR")
    a = torch.tensor([[.043,-.033,-.054,.015,-.016,.005]],dtype=torch.float64,requires_grad=True)
    grad, = torch.autograd.grad(objective(a,"CDAR"),a)
    for j in range(a.shape[1]):
        eps = torch.zeros_like(a)
        eps[:,j] = 1e-6
        diff = (objective(a+eps,"CDAR")-objective(a-eps,"CDAR"))/2e-6
        torch.testing.assert_close(diff,grad[0,j])
    w = torch.tensor([[[[1.],[0.]],[[0.],[1.]]]],dtype=torch.float64)
    asset = torch.tensor([[[.1],[-.05]]],dtype=torch.float64)
    borrow = .0835*7/365
    result = path_returns(w,asset,torch.full((1,2),7.,dtype=w.dtype))
    np.testing.assert_allclose(result,[[.099,.05-.001*(1+1.1/1.099)-borrow]],rtol=0,atol=1e-12)
    torch.manual_seed(9)
    x = torch.randn(30,2)
    book = torch.ones(30,2,1)
    r = torch.randn(30,1)*.01
    days = torch.full((30,),7.)
    for k in ARMS:
        first = fit(k,x,book,r,days,[0,1,2,3],OUT/f"smoke_{k}.pt",4)
        file = OUT/f"restart_{k}.pt"
        fit(k,x,book,r,days,[0,1,2,3],file,2)
        second = fit(k,x,book,r,days,[0,1,2,3],file,4)
        assert all(torch.equal(a,b) for a,b in zip(first.parameters(),second.parameters()))
    dump("ready.json",dict(path_order=True,drift=True,numerical_gradient=True,resume=True))


def train():
    dates,x,mask,market,r,days,_,missing = wealth.training("router")
    cal = pd.read_parquet(wealth.prior.TRAIN/"sessions.parquet").set_index("date").loc[dates]
    prev_exit = cal.exit_at.to_numpy()[:-1]
    next_entry = cal.entry_at.to_numpy()[1:]
    starts = [i for i in range(len(dates)-WIDTH+1) if (prev_exit[i:i+WIDTH-1]==next_entry[i:i+WIDTH-1]).all()]
    assert len(starts)>100 and cal.exit_at.max()<pd.Timestamp("2018",tz="Asia/Shanghai")
    b = stocks(x,mask)
    old = json.loads((PARENT/"fit.json").read_text())
    assert list(market)==old["market"]
    matrix = wealth.market_matrix(market,old["scaling"])
    result = {}
    for k in ARMS:
        file = OUT/f"{k}.pt"
        model = fit(k,matrix,b,r,days,starts,file)
        result[k] = dict(sha=sha(file),weights=model.weight.detach().tolist(),bias=model.bias.detach().tolist())
        print(k,"200 updates",flush=True)
    dump("fit.json",dict(heads=result,features=list(market),scale=old["scaling"],weeks=len(dates),windows=len(starts),
                         first=str(dates[0].date()),last_exit=str(cal.exit_at.max()),missing=missing))


def evaluate(phase):
    signal = study.calendar(phase)
    arms = ["BASE",*ARMS,"PREVIOUS"] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,original = study.phase_inputs(phase,signal)
    orders = {a:{} for a in arms}
    for d,z in signal.items():
        key,sign,cap = ("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][d] = {} if pd.isna(z) else {(sign,n):1/cap for n in original.get((d,key),[])[:cap]}
    if len(arms)>1:
        directory = wealth.prior.STANDARD/("validation" if phase=="validation" else "history")
        x,mask,syms,market = wealth.arrays(directory,signal.index,frame=frame)
        b = stocks(x,mask).numpy()
        state = json.loads((OUT/"fit.json").read_text())
        assert list(market)==state["features"]
        m = wealth.market_matrix(market,state["scale"])
        trace = []
        for a in arms[1:]:
            if a=="PREVIOUS":
                old = json.loads((PARENT/"fit.json").read_text())["router"]["GROWTH"]
                long = 1/(1+np.exp(-(m.numpy()@old["coef"]+old["bias"])))
                shares = np.column_stack([long,1-long])
            else:
                file = OUT/f"{a}.pt"
                assert state["heads"][a]["sha"]==sha(file)
                head = nn.Linear(m.shape[1],3 if a=="CASH" else 2)
                head.load_state_dict(torch.load(file,weights_only=True)["model"])
                with torch.no_grad():
                    shares = head(m).softmax(-1).numpy().astype(float)
                shares /= shares.sum(1,keepdims=True)
            for i,d in enumerate(signal.index):
                pos = {}
                for j,(sign,cap) in enumerate(((1,20),(-1,10))):
                    pos.update({(sign,n):shares[i,j]/cap for n in syms[b[i,j]>0]})
                orders[a][d]=pos
                trace.append(dict(date=d,arm=a,long=shares[i,0],short=shares[i,1],cash=1-sum(pos.values())))
        save(OUT/f"{phase}_shares.csv",lambda p:pd.DataFrame(trace).to_csv(p,index=False))
    pairs = [study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    if "PREVIOUS" in arms:
        ref = pd.read_parquet(PARENT/"validation_weeks.parquet",filters=[("arm","=","GROWTH_SOFT")]).set_index(["date","fee"])
        fields = ["net","gross_ret","long_w","short_w","turnover","trading_cost","borrow_cost"]
        got = pairs[-1][0].set_index(["date","fee"])[fields]
        np.testing.assert_allclose(got,ref.loc[got.index,fields],rtol=0,atol=1e-12)
    study.finish(OUT,phase,arms,pairs,lambda t,a:a in ARMS and wealth.prior.gate(t,a),wealth.prior.gate)
    risk = []
    for (a,fee),w in pd.concat([p[0] for p in pairs]).groupby(["arm","fee"]):
        values = np.r_[1.,(1+w.net).cumprod()]
        dd = (1-values/np.maximum.accumulate(values))[1:]
        risk.append(dict(arm=a,fee=fee,max_dd=dd.max(),tail_dd=np.sort(dd)[-int(np.ceil(len(dd)*.1)):].mean(),
                         mean_cash=(1-w.long_w-w.short_w).mean()))
    save(OUT/f"{phase}_drawdowns.csv",lambda p:pd.DataFrame(risk).to_csv(p,index=False))


def publish(attempt):
    src = PARENT/"source"
    deps = [p for p in src.glob("*.py") if p.name!="weekly_policy_study.py"]
    files = [Path(k) for k in json.loads((PARENT/"manifest.json").read_text())["files"] if not Path(k).is_relative_to(src)]
    files.extend([PARENT/f for f in ("fit.json","stocks.json","GROWTH_0.pt","GROWTH_1.pt","validation_weeks.parquet")])
    study.publish("window_drawdowns",attempt,Path(__file__),ROOT/"docs/research_20261203_window_drawdowns_protocol.md",deps,files,
                  {"preflight":["ready.json"],"train":["fit.json",*[k+".pt" for k in ARMS]],
                   "validation":["selection.json","validation_drawdowns.csv"],"history":["complete.json","test_drawdowns.csv"]},
                  prerequisite="net_wealth_books_a001_history")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        {"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
