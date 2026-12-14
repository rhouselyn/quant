import os,sys,json,time
from pathlib import Path
st=time.time()
os.environ['QUANT_PROJECT_ROOT']=str(Path.cwd())
os.environ['P6_DEC_ARM']='T2'
root=Path('outputs/p6_transfer_v1/a001')
book=root/'book_inputs'
path=Path('outputs/p6_dec_design_v1/market/a001')
sdir=path/'T2/s42'
run=next((sdir/'runs').glob('research*'))
sys.path[:0]=[str(book.resolve()),str(path.resolve()/'source/src'),str(Path('scripts').resolve())]
import torch, pandas as pd,numpy as np
import quant_mvp.financial_return
import run_p6_linear_native_bce443 as b
import p6_transfer_book as a,rank_risk_parent as par
torch.set_num_threads(3)
n=b.n
p=n.p
n.phases=b.phases
days=b.phases()
lock=b.read(sdir/'selection/lock.json')
head=torch.load(book/'head-42.pt',weights_only=True,map_location='cpu')
features=b.read(book/'rules.json')['features']
dev=torch.device('cuda')

import copy
import torch.nn.functional as F
legacy=np.load(n.cache_path(42))
ds=pd.DatetimeIndex(legacy['dates'])
ls=pd.Index(legacy['symbols'])
y=legacy['y']; valid=legacy['valid']
elig=par.load_eligibility()
ht=pd.read_csv(b.OUT/'member_logits.csv',parse_dates=['date'])
receipts={Path(k).name:v for k,v in b.read(sdir/'train_receipt.json')['files'].items()}
for e in [2,3,4,5,6,8]:
 f=run/f'epoch_{e}.pt'
 assert a.sha(f)==receipts[f.name]
assert a.sha(run/'preprocessing.json')==lock['preprocessing_sha256']
histpath=Path('outputs/p6_dec_history_v1/local/a001/members/T2_s42/scores.parquet')
def other(phase):
 ph='history' if phase=='test' else phase
 dt=days[phase]
 frame=pd.read_parquet(book/f'{ph}-frame.parquet')
 frame=frame[frame.date.isin(dt)].sort_values(a.KEY).reset_index(drop=True)
 idx=frame.set_index(a.KEY).index
 vals=a.member_score(histpath if phase=='test' else sdir/'validation.parquet',sdir/'selection/lock.json',ph,42,idx)
 return frame,vals

@torch.no_grad()
def prep(phase):
 dt=days[phase];ts=ds.get_indexer(dt);assert (ts>=0).all()
 cfg,data,ids=n.dataset({'run':str(run)},phase)
 syms=pd.Index(data[7]);assert syms.is_monotonic_increasing
 model=p.build_model(cfg,data[8],data[9]).to(dev).eval()
 if phase=='train':
  frame=pd.read_parquet(Path(cfg['cache_path']),columns=a.KEY+['amount']+features)
  frame.date=pd.to_datetime(frame.date)
  frame=frame[frame.date.isin(dt)].sort_values(a.KEY).reset_index(drop=True)
  frame['short_ok']=True
  mu={}
  for ep in lock['epochs']:
   model.load_state_dict(torch.load(run/f'epoch_{ep}.pt',weights_only=True,map_location=dev))
   mu[ep]=np.concatenate([model(*p.make_batch(data,ids[i:i+4],cfg,dev))['mu_log'].cpu().numpy() for i in range(0,len(ids),4)])
   assert np.array_equal(np.isfinite(mu[ep]),data[4][ids])
   print('training roster epoch',ep,round(time.time()-st))
  vals=pd.DataFrame()
  for side in ['long','short']:
   raw=np.mean([mu[ep] for ep in lock[side+'_epochs']],axis=0).astype(float)
   vals[side]=((raw-np.nanmean(raw,axis=1,keepdims=True))/(np.nanstd(raw,axis=1,keepdims=True)+1e-12)).ravel()
 else:
  frame,vals=other(phase)
 assert pd.MultiIndex.from_product([dt,syms]).equals(frame.set_index(a.KEY).index)
 long=vals.long.to_numpy().reshape(len(dt),-1)
 short=-vals.short.to_numpy().reshape(len(dt),-1)
 known=np.isfinite(long)
 np.testing.assert_array_equal(known,data[4][ids])
 feat=frame[features].to_numpy(float).reshape(len(dt),580,-1)
 am=frame.amount.to_numpy().reshape(len(dt),-1)
 liquid=(pd.DataFrame(np.where(known & (am>0) & np.isfinite(am),am,np.nan)).rank(pct=True,axis=1).to_numpy()>.6)
 tradeok=frame.short_ok.to_numpy(bool).reshape(len(dt),-1)&liquid
 pools=[]; trade={}
 for i,day in enumerate(dt):
  l=a.rank_one(long[i],feat[i],known[i],head['long'],'long')[1][:50]
  if phase!='train':
   s0=a.rank_one(short[i],feat[i],tradeok[i],head['short'],'short')[1][:10]
   trade[day]=(syms[l[:20]].tolist(),syms[s0].tolist())
   allowed=elig.get(str((day-pd.offsets.QuarterEnd(1)).to_period('Q')),set())
   ok=liquid[i]&np.array([s.split('.')[0] in allowed for s in syms])
  else:ok=liquid[i].copy()
  ok[l]=False
  s=a.rank_one(short[i],feat[i],ok,head['short'],'short')[1][:20]
  assert (len(l),len(s))==(50,20),(day,len(l),len(s))
  pools.append((l,s))
 if phase=='train':draws,w=b.variants_for(pools,ts)
 else:draws=[[] for _ in dt];w=None
 model.load_state_dict(torch.load(run/'epoch_8.pt',weights_only=True,map_location=dev))
 idx=np.stack([np.r_[l,s] for l,s in pools])
 zs=[]
 for j in range(0,len(dt),24):
  windows=np.stack([data[0][t-39:t+1,ix,:].transpose(1,0,2) for t,ix in zip(ids[j:j+24],idx[j:j+24])])
  z=torch.from_numpy(windows).to(dev).flatten(0,1)
  z=F.normalize(model.final_norm(model.encoder(z,normalize=False)),dim=-1)
  zs.append(z.reshape(-1,70,128).cpu().numpy())
  if j==0:
   capture=[]
   hook=model.final_norm.register_forward_hook(lambda m,x,o:capture.append(o))
   model(*p.make_batch(data,ids[:1],cfg,dev));hook.remove()
   np.testing.assert_allclose(zs[0][0],F.normalize(capture[0],dim=-1).reshape(580,128)[idx[0]].cpu().numpy(),atol=5e-6)
 zz=np.concatenate(zs)
 sidx=ls.get_indexer(syms);assert (sidx>=0).all()
 def xy(i,pair):
  sel=np.r_[pair[0][:40],pair[1][:10]]
  x=np.column_stack([zz[i,pd.Index(idx[i]).get_indexer(sel)],np.repeat([1.,-1.],[40,10])]).astype('f')
  t=ts[i];u=sidx[sel]
  r=np.expm1(np.where(valid[t,u]&np.isfinite(y[t,u]),y[t,u],0.))
  return x,np.float32(r[:40].mean()+r[40:].mean()+.08/52)
 base=[xy(i,pair) for i,pair in enumerate(pools)]
 extra=[xy(i,pair) for i,items in enumerate(draws) for pair in items]
 x,gap=map(np.stack,zip(*(base+extra)))
 assert np.isfinite(x).all()
 print(phase,x.shape,round(time.time()-st))
 return x,gap,w,trade,frame

def fit(x,gap,w,vx,vy):
 flat=x[:443].reshape(-1,129)
 mu,sd=flat.mean(0),flat.std(0)+1e-6
 xx=torch.from_numpy((x-mu)/sd);vv=torch.from_numpy((vx-mu)/sd)
 yy=torch.tensor(gap>0,dtype=torch.float32);vt=torch.tensor(vy>0,dtype=torch.float32);wt=torch.tensor(w,dtype=torch.float32)
 torch.manual_seed(42)
 h=n.LegPool(False)
 opt=torch.optim.Adam(h.parameters(),lr=.001,weight_decay=.01);best=np.inf
 for step in range(1,101):
  if step==11:h.proj.requires_grad_(False)
  opt.zero_grad();loss=(F.binary_cross_entropy_with_logits(h(xx).flatten(),yy,reduction='none')*wt).sum()/443
  loss.backward();opt.step()
  with torch.no_grad():value=F.binary_cross_entropy_with_logits(h(vv).flatten(),vt).item()
  if value<best:best=value;selected=step;state=copy.deepcopy(h.state_dict())
 h.load_state_dict(state);h.eval()
 print('locked',selected,best,round(time.time()-st))
 return lambda hx:h(torch.from_numpy((hx-mu)/sd)).flatten().detach().numpy()
def main():
 vx,vy,_,_,_=prep('validation')
 x,gap,w,_,_=prep('train')
 predict=fit(x,gap,w,vx,vy)
 hx,hy,_,trade,frame=prep('test')
 z=predict(hx)
 compare(z,hy,trade,frame)

def compare(z,hy,trade,frame):
 dt=days['test']
 signal=pd.read_parquet(book/'history-signal.parquet').logit.loc[dt].to_numpy()
 assert np.isfinite(signal).all() and np.isfinite(z).all()
 matched=ht[(ht.arm=='old443_fixed5')&(ht.seed==42)].set_index('date').loc[dt].logit.to_numpy()
 ref=pd.read_parquet(book/'history-reference.parquet')
 sch=frame[['date','entry_at','exit_at']].drop_duplicates()
 ro=pd.read_parquet(root/'book_results/T2/history-rosters.parquet')
 ro=ro[ro.control=='P6_LINEAR'].sort_values('rank')
 def baskets(l,s):
  x=ro[(ro.leg==l)&(ro.side==1)].groupby('date').symbol.agg(list)
  y=ro[(ro.leg==s)&(ro.side==-1)].groupby('date').symbol.agg(list)
  return {d:(x[d],y[d]) for d in dt}
 five=baskets('LONG','SHORT')
 orig=baskets('BASE','BASE')
 for name,sg in [('old',signal),('match',matched),('self',z)]:
  print(name,'long,diff,correct,bce',sum(sg>0),sum((sg>0)!=(signal>0)),sum((sg>0)==(hy>0)),np.logaddexp(0,-sg*np.where(hy>0,1,-1)).mean())
 for fee,bor in a.FEES:
  ret={}
  for name,orders,sg in [('P6',orig,signal),('T2x5_old',five,signal),('T2_old',trade,signal),('T2_match',trade,matched),('T2_self',trade,z),('T2x5_self42',five,z)]:
   plans={}
   for d,logit in zip(dt,sg):
    side,basket,k=(1,orders[d][0],20) if logit>0 else (-1,orders[d][1],10)
    plans[d]={(side,s):1/k for s in basket}
   ww,_=par.replay(frame,dt,(20,10,0.,0.),fee,bor,target_picker=lambda g,*_:plans[g.date.iloc[0]])
   ww=ww.merge(sch,on='date',validate='one_to_one')
   if name=='P6':
    ref2=ref[(ref.control=='P6_LINEAR')&(ref.fee==fee)].set_index('date').loc[dt]
    np.testing.assert_allclose(ww[a.FIELDS],ref2[a.FIELDS],atol=1e-12,rtol=0)
   met=par.independently_calculated(ww)
   print(fee,name,'cum/cagr/sr/mdd/turn',*(round(met[k],7) for k in ['cumulative','cagr','sharpe','max_drawdown','mean_turnover']))
   ret[name]=ww.net.to_numpy()
  for cand,ctrl in [('T2_self','T2_old'),('T2_self','T2_match'),('T2x5_self42','T2x5_old')]:
   print(cand,ctrl,[round(v,3) for v in list(par.paired(ret[cand],ret[ctrl]).values())[:3]])
  for idx in [(signal>0)&(z<=0),(signal<=0)&(z>0)]:
   delta=(ret['T2_self']-ret['T2_old'])[idx]
   print('flips',len(delta),sum(delta>0),delta.sum(),delta.mean())
  print('annual',[(yr,round(np.prod(1+ret['T2_self'][dt.year==yr])-1,4),round(np.prod(1+ret['T2_old'][dt.year==yr])-1,4)) for yr in dt.year.unique()])
print('ready')
main()
