"""Vector-only antisymmetric comparator with exhaustive pair training and inference."""
import argparse,copy,json,time,os
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits
from prepare_pair_vectors import OUT,export
from replay_tail_rerank import ROOT,STANDARD,TAPE,BOOKS,snapshot,phase_proxy,run_book,yearly_stats,paired
from r1111_common import sha256
Z=[f'z{i}' for i in range(128)]

class Judge(nn.Module):
    def __init__(self):
        super().__init__();self.project=nn.Sequential(nn.Linear(128,32),nn.GELU());self.pair=nn.Sequential(nn.Linear(64,16),nn.GELU(),nn.Linear(16,1))
        nn.init.zeros_(self.pair[-1].weight);nn.init.zeros_(self.pair[-1].bias)
    def forward(self,x,i,j):
        h=self.project(x);return ((self.pair(torch.cat([h[i],h[j]],1))-self.pair(torch.cat([h[j],h[i]],1)))/2).flatten()

def pool(frame,side,excluded=()):
    f=frame.loc[np.isfinite(frame.encoder_score)].copy()
    if side=='short':
        f=f.loc[np.isfinite(f.amount)&f.amount.gt(0)];f=f.loc[f.amount.rank(pct=True).gt(.6)&f.short_ok&~f.symbol.isin(excluded)]
    return f.sort_values('symbol')

@torch.no_grad()
def priority(model,f):
    n=len(f)
    if n<2:return np.zeros(n)
    device=next(model.parameters()).device
    x=torch.tensor(f[Z].to_numpy(),dtype=torch.float32,device=device);i,j=torch.triu_indices(n,n,offset=1,device=device);u=torch.zeros(n,device=device)
    for a in range(0,len(i),8192):
        ii,jj=i[a:a+8192],j[a:a+8192];v=model(x,ii,jj);u.index_add_(0,ii,v);u.index_add_(0,jj,-v)
    return (u/n).cpu().numpy()

def scored(source,models,book):
    frames=[]
    for day,f in source.groupby('date',sort=True):
        f=f.copy();long=pool(f,'long');long=long.assign(q=priority(models['long'],long)).sort_values(['q','symbol'],ascending=[False,True])
        short=pool(f,'short',long.symbol.head(BOOKS[book][0]));short=short.assign(q=priority(models['short'],short)).sort_values(['q','symbol'],ascending=[False,True])
        for side,part in [('long',long),('short',short)]:
            names=list(part.symbol)+list(f.loc[np.isfinite(f.encoder_score)&~f.symbol.isin(part.symbol)].sort_values('symbol').symbol)
            rank=pd.Series(np.arange(len(names),dtype=float),index=names)
            f['score_'+side]=f.symbol.map(rank)*(1 if side=='short' else -1)
        frames.append(f)
    return pd.concat(frames,ignore_index=True)

def train_step(model,opt,x,r,chunk=8192):
    device=next(model.parameters()).device;x=x.to(device);r=r.to(device)
    valid=torch.isfinite(r);ix=torch.where(valid)[0];i,j=torch.triu_indices(len(ix),len(ix),offset=1,device=device);i,j=ix[i],ix[j];delta=r[i]-r[j];keep=delta.ne(0);i,j,delta=i[keep],j[keep],delta[keep]
    if not len(i):return None
    opt.zero_grad();value=0.
    for a in range(0,len(i),chunk):
        v=model(x,i[a:a+chunk],j[a:a+chunk]);d=delta[a:a+chunk]
        loss=(torch.clamp(d.abs()/.03,max=3)*F.softplus(-d.sign()*v)).sum()/len(i)
        assert torch.isfinite(loss);loss.backward();value+=float(loss.detach())
    opt.step();return value

def self_check(device):
    torch.manual_seed(42);m=Judge().to(device);x=torch.randn(580,128);r=torch.randn(580)*.05;o=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    start=time.perf_counter();train_step(m,o,x,r);x=x.to(device);i=torch.tensor([0,3],device=device);j=torch.tensor([1,5],device=device);assert torch.allclose(m(x,i,j),-m(x,j,i));assert m.pair[-1].weight.grad.abs().sum()>0
    small=x[:7]; target=r[:7];a=copy.deepcopy(m);b=copy.deepcopy(m)
    train_step(a,torch.optim.SGD(a.parameters(),lr=0),small,target,chunk=3);train_step(b,torch.optim.SGD(b.parameters(),lr=0),small,target,chunk=999)
    for pa,pb in zip(a.parameters(),b.parameters()):torch.testing.assert_close(pa.grad,pb.grad,atol=1e-6,rtol=1e-5)
    print('580-stock exact pair training seconds',time.perf_counter()-start,flush=True)

def sources(phase):
    directory=STANDARD/'snapshots'/('validation' if phase=='validation' else 'history')
    f,s,_=phase_proxy(directory,snapshot(directory),TAPE,TAPE.with_name('eligibility.parquet'),phase=phase)
    v=pd.read_parquet(OUT/(phase+'_vectors.parquet'));f=f.merge(v,on=['date','symbol'],how='left',validate='one_to_one');f['score_long']=f.encoder_score;f['score_short']=f.encoder_score
    return f,s

def main(device):
    report=OUT/'report';report.mkdir(exist_ok=True)
    if (report/'complete.json').exists():raise FileExistsError(report/'complete.json')
    early_inputs={str(p):sha256(p) for p in [Path(__file__),OUT/'train_vectors.parquet',OUT/'validation_vectors.parquet',ROOT/'outputs/tail_rerank_v1/oof_source.parquet']}
    manifest_path=report/'input_manifest.json'
    if manifest_path.exists():assert json.loads(manifest_path.read_text())==early_inputs
    else:manifest_path.write_text(json.dumps(early_inputs,indent=2))
    train=pd.read_parquet(ROOT/'outputs/tail_rerank_v1/oof_source.parquet').merge(pd.read_parquet(OUT/'train_vectors.parquet'),on=['date','symbol'],how='inner',validate='one_to_one')
    assert train.date.lt(pd.Timestamp('2018-01-01')).all()
    val,schedule=sources('validation');selected={};trace=[];locks=[]
    if not (report/'validation_lock.json').exists():
        for side,sign in [('long',1),('short',-1)]:
            rows=[]
            for day,f in train.groupby('date',sort=True):
                f=pool(f,side);r=sign*f[side+'_r'].to_numpy();mature=pd.to_datetime(f.label_available_at,utc=True)<pd.Timestamp('2018-01-01',tz='Asia/Shanghai');r[~mature]=np.nan
                if np.isfinite(r).sum()<2:continue
                rows.append((torch.tensor(f[Z].to_numpy(),dtype=torch.float32),torch.tensor(r,dtype=torch.float32)))
            assert len(rows)==408
            torch.manual_seed(42);model=Judge().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01);best=-np.inf
            other=Judge().to(device);book='L20' if side=='long' else 'S10'
            for epoch in range(1,13):
                start=time.perf_counter();loss=[]
                for ix in torch.randperm(len(rows)).tolist():
                    v=train_step(model,opt,*rows[ix])
                    if v is not None:loss.append(v)
                heads={'long':model if side=='long' else other,'short':model if side=='short' else other}
                ledger,_=run_book(scored(val,heads,book),schedule,BOOKS[book],10,.0835);stat=yearly_stats(ledger)
                trace.append(dict(side=side,epoch=epoch,train_weeks=len(rows),loss=float(np.mean(loss)),validation_sharpe=stat['sharpe']))
                torch.save(model.state_dict(),report/f'{side}_epoch_{epoch}.pt')
                torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),epoch=epoch),report/f'{side}_training_state.pt')
                pd.DataFrame(trace).to_csv(report/'training.csv',index=False)
                if stat['sharpe']>best:best=stat['sharpe'];state=copy.deepcopy(model.state_dict());best_epoch=epoch
                print(side,epoch,'loss',np.mean(loss),'val_sharpe',stat['sharpe'],'seconds',time.perf_counter()-start,flush=True)
            model.load_state_dict(state);selected[side]=model;locks.append(dict(side=side,epoch=best_epoch,sharpe=best))
        torch.save({s:m.state_dict() for s,m in selected.items()},report/'heads.pt');pd.DataFrame(trace).to_csv(report/'training.csv',index=False)
        manifest={str(p):sha256(p) for p in [Path(__file__),OUT/'train_vectors.parquet',OUT/'validation_vectors.parquet',ROOT/'outputs/tail_rerank_v1/oof_source.parquet']}
        (report/'validation_lock.json').write_text(json.dumps(dict(selections=locks,input_hashes=manifest,heads_sha256=sha256(report/'heads.pt')),indent=2))
    else:
        lock=json.loads((report/'validation_lock.json').read_text());assert lock['heads_sha256']==sha256(report/'heads.pt')
        states=torch.load(report/'heads.pt',map_location=device,weights_only=True)
        for side,state in states.items():
            selected[side]=Judge().to(device);selected[side].load_state_dict(state)
    export('test',device)
    stats=[];years=[];weeks=[];pairs=[];old=pd.read_parquet(ROOT/'outputs/tail_rerank_v1/report/weekly.parquet')
    for phase in ['validation','test']:
        source,schedule=sources(phase)
        for book,spec in BOOKS.items():
            frames={'encoder2010':source,'vector_full':scored(source,selected,book)}
            for fee,borrow in [(10,.0835),(30,.12)]:
                ledgers={}
                for arm in ['b0','linear']:
                    ledgers[arm]=old.query('phase==@phase and book==@book and arm==@arm and trade_bps==@fee').copy()
                    np.testing.assert_array_equal(ledgers[arm].date,schedule.date)
                    assert ledgers[arm].borrow_annual.eq(borrow).all()
                for arm,frame in frames.items():ledgers[arm]=run_book(frame,schedule,spec,fee,borrow)[0]
                for arm,ledger in ledgers.items():
                    assert len(ledger)==len(schedule);case=dict(phase=phase,book=book,arm=arm,trade_bps=fee,borrow_annual=borrow);stats.append(dict(**case,**yearly_stats(ledger)));weeks.append(ledger.assign(**case))
                    for year,g in ledger.groupby(ledger.date.dt.year):years.append(dict(**case,year=year,partial_year=year==2026,**yearly_stats(g)))
                for control in ['b0','linear','encoder2010']:pairs.append(dict(phase=phase,book=book,trade_bps=fee,control=control,**paired(ledgers['vector_full'].net.to_numpy(),ledgers[control].net.to_numpy())))
    for name,rows in [('metrics',stats),('yearly',years),('paired',pairs)]:pd.DataFrame(rows).to_csv(report/(name+'.csv'),index=False)
    pd.concat(weeks,ignore_index=True).to_parquet(report/'weekly.parquet',index=False)
    (report/'complete.json').write_text(json.dumps(dict(status='complete',lock_sha256=sha256(report/'validation_lock.json'))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-check',action='store_true');p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args();torch.set_num_threads(4)
    lock=None
    if a.device=='cuda':
        lock=ROOT/'outputs/dataset_v2/gpu.lock';fd=lock.open('x');fd.write(json.dumps(dict(pid=os.getpid(),task='vector_pair_full')));fd.close()
    try:
        with threadpool_limits(limits=4):
            if a.self_check:self_check(torch.device(a.device))
            else:main(torch.device(a.device))
    finally:
        if lock is not None:lock.unlink()
