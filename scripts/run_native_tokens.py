"""Fit six versions of a shared model on its own eligible names, then seal actions."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import native_core as core
import native_tokens as m
import native_jobs as run
from native_jobs import ROOT,OUT,save,sha,read

PANEL = run.stage_root('native_panel')
WARM = run.stage_root('native_rank')
PROTOCOL = ROOT/'docs/research_20261214_native_tokens_protocol.md'
PERIODS = dict(validation=('2020-01-03',88,51),test=('2021-01-08',140,295))
DEVICE = 'cuda'
FIELDS = ('asset','fill','days')


def schedule(period):
    start,training,weeks = PERIODS[period]
    cal = pd.read_parquet(PANEL/'calendar.parquet')
    frame = cal[cal.phase.eq(period)&cal.active&cal.date.ge(start)].reset_index(drop=True)
    assert len(frame)==weeks and frame.date.iloc[0]==pd.Timestamp(start)
    cut = (pd.Timestamp(start,tz='Asia/Shanghai')+pd.Timedelta(hours=18)).value
    return frame,cut,training


def data(period,device):
    frame,cut,count = schedule(period)
    # Only realized 2018-2020 observations can enter, even in the final historical fit.
    with np.load(PANEL/'validation.npz',allow_pickle=False) as v:
        ok = m.mature(v['ready'],v['decision'],v['active'],cut)
        assert int(ok.sum())==count and np.diff(np.flatnonzero(ok)).min()==1
        assert (np.diff(np.flatnonzero(ok))==1).all() and (v['ready'][ok]<cut).all()
        idx = v['rows'][ok]
        assert (np.diff(idx)>0).all() and idx.max()<frame.row.iloc[0]
        train = {k:torch.tensor(v[k][ok],device=device) for k in FIELDS}
        audit = dict(n=len(idx),start=str(v['dates'][ok][0])[:10],end=str(v['dates'][ok][-1])[:10],
                    latest=pd.Timestamp(int(v['ready'][ok].max()),tz='UTC').tz_convert('Asia/Shanghai').isoformat(),
                    cut=pd.Timestamp(cut,tz='UTC').tz_convert('Asia/Shanghai').isoformat())
    return torch.as_tensor(idx,device=device),train,audit


def engine(arm,seed,device=DEVICE):
    return m.create(arm,seed,device,WARM/f's{seed}.pt')


def verify_names(pred,inputs):
    ids = pred['ids']
    assert all(torch.isfinite(x).all() for x in pred.values())
    assert ids.shape==(len(inputs[0]),m.K)
    assert inputs[2].gather(1,ids[:,:m.BUY]).all() and inputs[3].gather(1,ids[:,m.BUY:]).all()
    assert (ids.sort(dim=1).values.diff(dim=1)>0).all()
    for group in (pred['unit'][:,:m.BUY],pred['unit'][:,m.BUY:]):
        assert torch.allclose(group.sum(1),torch.ones_like(pred['share']),atol=1.e-6,rtol=0.)
        assert (group>=.5/group.size(1)-1.e-7).all() and (group<=1.5/group.size(1)+1.e-7).all()


def gradients(net,pred,terms):
    values = []
    for term,readout in zip(terms,(net.d,net.u,net.risk,net.p),strict=True):
        watch = [readout.weight]
        if not net.arm.startswith('L'):
            watch += [net.stocks.patch[0].weight]
        norms = [float(g.norm()) for g in torch.autograd.grad(term,watch,retain_graph=True)]
        assert np.isfinite(norms).all() and min(norms)>0
        values.append(norms)
    return values


def cpu_proof(ids,actual,settled):
    a = {k:v.detach().cpu().numpy() for k,v in actual.items()}
    x = {k:v.detach().cpu().numpy() for k,v in settled.items()}
    idx = ids.detach().cpu().numpy()
    for i,row in enumerate(idx):
        chosen = (i,np.r_[np.zeros(m.BUY,int),np.ones(m.SELL,int)],row)
        fill = x['fill'][chosen]
        asset = x['asset'][chosen]
        np.testing.assert_array_equal(fill,a['fill'][i])
        np.testing.assert_array_equal(np.where(fill&np.isfinite(asset),asset,0.),a['asset'][i])
        long = np.mean(np.where(fill[:m.BUY],a['asset'][i,:m.BUY]-.001,0.))
        short = np.mean(np.where(fill[m.BUY:],-a['asset'][i,m.BUY:]-.001-.0835*x['days'][i]/365.,0.))
        np.testing.assert_allclose(a['legs'][i],[long,short],rtol=0.,atol=1.e-13)
        assert a['direction'][i]==.5+.5*np.sign(long-short)


def preflight():
    pool = core.Pool(PANEL/'inputs.npz',DEVICE)
    clocks,checks = {},{}
    for period in PERIODS:
        ids,labels,clocks[period] = data(period,DEVICE)
        frame,_,_ = schedule(period)
        np.testing.assert_array_equal(pool.dates[frame.row],frame.date)
    # All arms see exactly the same mature weeks and initial states within a seed.
    batch = pool.decision(ids)
    seen = {}
    for arm in m.ARMS:
        norms = []
        def one(net,opt):
            pred = net(*batch)
            verify_names(pred,batch)
            actual = m.outcomes(pred['ids'],labels)
            terms,net_path,_ = m.objective(pred,actual)
            if not norms:
                cpu_proof(pred['ids'],actual,labels)
                norms.extend(gradients(net,pred,terms))
                seen[arm] = {k:pred[k].detach().cpu() for k in ('ids','share')}
                mask = torch.ones_like(labels['fill'])
                mask[:,0].scatter_(1,pred['ids'][:,:m.BUY],False)
                mask[:,1].scatter_(1,pred['ids'][:,m.BUY:],False)
                changed = dict(labels,asset=labels['asset'].masked_fill(mask,800.),fill=labels['fill']^mask)
                alt = m.outcomes(pred['ids'],changed)
                assert all(torch.equal(a,alt[k]) for k,a in actual.items())
            loss = terms.sum()
            core.train_step(net,opt,loss)
            return float(loss.detach())
        smoke = core.restored_pair(lambda:engine(arm,42),one,DEVICE,42,dict(arm=arm))
        checks[arm] = dict(norms=norms,restart=smoke)
        assert torch.equal(seen[arm]['ids'],seen['ALT']['ids'])
        assert torch.equal(seen[arm]['share'],seen[arm.removeprefix('L')]['share'])
        print('preflight',arm,smoke,flush=True)
    for i,j in (('ALT','PAR'),('PAR','SEP'),('SEP','ALT')):
        assert not torch.equal(seen[i]['share'],seen[j]['share'])
    save(OUT/'ready.json',dict(arms=checks,training=clocks,gpu=torch.cuda.get_device_name(),
        memory=int(torch.cuda.max_memory_allocated()),steps=m.STEPS,seeds=list(core.SEEDS)))


def files_for(period,arm,seed):
    tag = f'{period}_{arm}_{seed}'
    return [tag+'/training_state.pt',tag+'.pt',tag+'.json',tag+'_fit.parquet']


def train_seed(arm,seed,period,inputs,labels,times,audit):
    net,opt = engine(arm,seed)
    files = files_for(period,arm,seed)
    path,final,meta,ledger = [OUT/f for f in files]
    tag = dict(arm=arm,seed=seed,period=period,training=audit,manifest=sha(OUT/'manifest.json'))
    history = core.resume(path,net,opt,tag)
    for i in range(len(history),m.STEPS):
        pred = net(*inputs)
        verify_names(pred,inputs)
        actual = m.outcomes(pred['ids'],labels)
        terms,real,turn = m.objective(pred,actual)
        loss = terms.sum()
        if i==0 or i+1==m.STEPS:
            cpu_proof(pred['ids'],actual,labels)
        grad = core.train_step(net,opt,loss)
        row = dict(step=i+1,loss=terms.detach().tolist(),total=float(loss.detach()),norm=float(grad),
                   ids=pred['ids'].detach().cpu(),direction=actual['direction'].cpu(),
                   legs=actual['legs'].cpu(),fill=actual['fill'].cpu(),asset=actual['asset'].cpu(),
                   turnover=turn.detach().cpu(),net=real.detach().cpu())
        assert np.isfinite(row['loss']).all() and np.isfinite(row['norm'])
        history.append(row)
        core.checkpoint(path,net,opt,tag,history)
        if (i+1)%5==0 or i==0:
            print('train',period,arm,seed,i+1,round(row['total'],6),flush=True)
    core.atomic_save({k:v.cpu() for k,v in net.state_dict().items()},final)
    # Reconstruct every step's selected training labels from full-pool side arrays.
    records,trace = [],[]
    first = history[0]
    cpu = {k:v.cpu() for k,v in labels.items()}
    for h in history:
        a = m.outcomes(h['ids'],cpu)
        for key in ('asset','fill','legs','direction'):
            torch.testing.assert_close(h[key],a[key],rtol=0.,atol=1.e-12)
        flipped = int((first['direction']!=h['direction']).sum())
        moved = 0
        for ids,base in zip(h['ids'].numpy(),first['ids'].numpy(),strict=True):
            moved += m.K-len(set(ids[:m.BUY])&set(base[:m.BUY]))-len(set(ids[m.BUY:])&set(base[m.BUY:]))
        if arm.startswith('L'):
            assert not moved and not flipped and torch.equal(h['ids'],first['ids'])
        trace.append(dict(step=h['step'],loss=h['loss'],total=h['total'],norm=h['norm'],
                      memberships=moved,flips=flipped,positive=int(h['direction'].sum())))
        ids = h['ids'].numpy().astype(np.int16)
        records.append(pd.DataFrame(dict(date=times,step=h['step'],long=h['legs'][:,0].numpy(),
             short=h['legs'][:,1].numpy(),positive=h['direction'].numpy(),filled=h['fill'].sum(1).numpy(),
             ids=list(ids),net=h['net'].numpy(),turnover=h['turnover'].numpy())))
    save(ledger,pd.concat(records,ignore_index=True))
    save(meta,dict(**tag,trace=trace,state=sha(path),model=sha(final),training_ids=sha(ledger)))


def train(period,arm):
    pool = core.Pool(PANEL/'inputs.npz',DEVICE)
    idx,labels,audit = data(period,DEVICE)
    assert audit==read(OUT/'ready.json')['training'][period]
    inputs = pool.decision(idx)
    dates = pool.dates[idx.cpu().numpy()]
    for seed in core.SEEDS:
        train_seed(arm,seed,period,inputs,labels,dates,audit)


@torch.no_grad()
def predict_one(period,arm,seed,pool,frame,device=DEVICE):
    state,model,meta,fit = [OUT/f for f in files_for(period,arm,seed)]
    q = read(meta)
    assert q['model']==sha(model) and q['state']==sha(state) and q['training_ids']==sha(fit)
    assert q['period']==period and q['arm']==arm and q['seed']==seed
    net,_ = engine(arm,seed,device)
    net.load_state_dict(torch.load(model,weights_only=True,map_location='cpu'))
    net.eval()
    index = torch.tensor(frame.row.to_numpy(),device=device)
    packets = []
    for u,items in enumerate(index.split(16)):
        padded = torch.cat((items,items[-1:].expand(16-len(items))))
        inputs = pool.decision(padded)
        z = net(*inputs)
        verify_names(z,inputs)
        if u==0 or u==len(index)//16:
            alone = net(*pool.decision(padded[0].repeat(16)))
            assert torch.equal(alone['ids'][0],z['ids'][0])
            torch.testing.assert_close(alone['target'][0],z['target'][0],atol=1.e-7,rtol=0.)
        packets.append({k:v[:len(items)].cpu().numpy() for k,v in z.items()})
    out = {k:np.concatenate([g[k] for g in packets]) for k in packets[0]}
    n = len(frame)
    ids = out['ids']
    assert ids.shape==(n,m.K)
    scaled = [out['d'].astype('d')*2,out['adjust'].astype('d'),out['shift'].astype('d')]
    share = 1./(1.+np.exp(-sum(scaled)))
    np.testing.assert_allclose(share,out['share'],atol=2.e-7,rtol=0.)
    # Normalize from the same bounded activations in double precision before settlement.
    tilt = out['tilt'].astype('d')
    unit = np.hstack([(1.+.25*(v-v.mean(1,keepdims=True)))/v.shape[1] for v in np.split(tilt,[m.BUY],axis=1)])
    target = unit*np.where(np.arange(m.K)<m.BUY,share[:,None],1.-share[:,None])
    np.testing.assert_allclose(unit,out['unit'],atol=3.e-8,rtol=0.)
    np.testing.assert_allclose(target,out['target'],atol=4.e-8,rtol=0.)
    week = pd.DataFrame(dict(date=frame.date,arm=arm,seed=seed,d=out['d'],adjust=out['adjust'],
                  buy_risk=out['risk'][:,0],sell_risk=out['risk'][:,1],shift=out['shift'],share=share,
                  exchange=1.-out['tasks'].diagonal(axis1=1,axis2=2).mean(1)))
    names = pd.DataFrame(dict(date=np.repeat(frame.date.to_numpy(),m.K),arm=arm,seed=seed,
               symbol=pool.names[ids].ravel(),slot=np.tile(np.arange(m.K),n),index=ids.ravel(),
               side=np.tile(np.r_[np.ones(m.BUY,int),-np.ones(m.SELL,int)],n),
               score=out['score'].ravel(),stock_up=out['stock_up'].ravel(),up=out['up'].ravel(),
               p=out['p'].ravel(),price=out['price'].ravel(),tilt=out['tilt'].ravel(),
               unit=unit.ravel(),target=target.ravel(),
               **{f'cross_{k}':out['cross'][:,j,:].ravel() for j,k in enumerate('DUPR')}))
    assert not names.duplicated(['date','symbol']).any()
    return week,names


def predict(period):
    pool = core.Pool(PANEL/'inputs.npz',DEVICE)
    frame,_,_ = schedule(period)
    weekly,orders = [],[]
    for arm in m.ARMS:
        for seed in core.SEEDS:
            w,f = predict_one(period,arm,seed,pool,frame)
            weekly.append(w)
            orders.append(f)
        print('sealed predictions',period,arm,flush=True)
    files = {}
    for fields,blocks in [('predictions',weekly),('orders',orders)]:
        path = OUT/f'{period}_{fields}.parquet'
        save(path,pd.concat(blocks,ignore_index=True))
        files[path.name] = sha(path)
    save(OUT/f'{period}_lock.json',dict(files=files,arms=list(m.ARMS),seeds=list(core.SEEDS),
             weeks=len(frame),start=str(frame.date.min().date()),end=str(frame.date.max().date())))


def report():
    summaries = {}
    for period in PERIODS:
        lock = read(OUT/f'{period}_lock.json')
        assert all(sha(OUT/f)==h for f,h in lock['files'].items())
        frame,_,_ = schedule(period)
        f = pd.read_parquet(OUT/f'{period}_orders.parquet')
        w = pd.read_parquet(OUT/f'{period}_predictions.parquet')
        assert len(w)==len(frame)*len(m.ARMS)*len(core.SEEDS) and len(f)==len(w)*m.K
        assert not w.duplicated(['date','arm','seed']).any()
        np.testing.assert_allclose(f.groupby(['date','arm','seed']).target.sum(),1.,atol=1.e-12,rtol=0.)
        records = {}
        for arm in m.ARMS:
            for seed in core.SEEDS:
                path,model,meta,ledger = [OUT/f for f in files_for(period,arm,seed)]
                x = read(meta)
                state = torch.load(path,weights_only=True,map_location='cpu')
                final = torch.load(model,weights_only=True,map_location='cpu')
                assert state['epoch']==m.STEPS and len(x['trace'])==m.STEPS
                assert sha(path)==x['state'] and sha(model)==x['model'] and sha(ledger)==x['training_ids']
                assert all(torch.isfinite(t).all() and torch.equal(t,state['model'][k]) for k,t in final.items())
                init = torch.load(WARM/f's{seed}.pt',weights_only=True,map_location='cpu')
                change = sum(float((v-final['stocks.'+k]).double().square().sum()) for k,v in init.items())**.5
                assert (change==0)==arm.startswith('L')
                group = w[w.arm.eq(arm)&w.seed.eq(seed)]
                assert list(group.date)==list(frame.date)
                trace = x['trace']
                records[f'{arm}_{seed}'] = dict(first=trace[0]['total'],last=trace[-1]['total'],
                            changed=trace[-1]['memberships'],flips=trace[-1]['flips'],stock_update=change,
                            mean_share=float(group.share.mean()),n_buy=int(group.d.gt(0).sum()),
                            mean_task_exchange=float(group.exchange.mean()))
        summaries[period] = dict(lock=lock,records=records)
    save(OUT/'summary.json',dict(preflight=read(OUT/'ready.json'),periods=summaries,files=run.hashes(OUT)))
    print('verified',sum(len(x['records']) for x in summaries.values()),'endogenous models',flush=True)


def publish(attempt):
    files,need1 = run.upstream('native_panel',['inputs.npz','calendar.parquet','validation.npz'])
    other,need2 = run.upstream('native_rank',[f's{s}.pt' for s in core.SEEDS])
    stages = dict(preflight=['ready.json'])
    for period in PERIODS:
        for arm in m.ARMS:
            stages[f'train_{period}_{arm}'] = [f for s in core.SEEDS for f in files_for(period,arm,s)]
        stages['predict_'+period] = [f'{period}_{k}.parquet' for k in ('predictions','orders')]+[f'{period}_lock.json']
    gpu = list(stages)
    stages['report'] = ['summary.json']
    assert sha(Path(core.__file__))==sha(WARM/'source/native_core.py')
    run.launch(Path(__file__),attempt,PROTOCOL,files+other+[ROOT/'tests/test_native_tokens.py'],
               [Path(core.__file__),Path(m.__file__)],stages,[need1,need2],gpu)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        publish(sys.argv[2])
    elif cmd=='preflight':
        preflight()
    elif cmd.startswith('train_'):
        train(*cmd.split('_')[1:])
    elif cmd.startswith('predict_'):
        predict(cmd.split('_')[1])
    elif cmd=='report':
        report()
    else:
        raise ValueError(cmd)
