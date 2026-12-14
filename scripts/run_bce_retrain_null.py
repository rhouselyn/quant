"""Historical diagnostic only: retrain with within-year label bundle swaps and paired restarts."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import legacy_training_check as check
import canonical_training as canonical
import legacy_direction as prior
import timing_placebos as null
import hybrid_portfolio as book
import hybrid_scenarios as fixed
from hybrid_persistent import ROOT,OUT,O,publish,read,sha,save

PROTOCOL = ROOT/'docs/research_20261214_bce_retrain_null_protocol.md'
ARCHIVE = ROOT/'docs/evidence/20261214_bce_timing'
SOURCE = O/'bce_timing_v1/a001'
BASKETS = prior.STOCK/'common_baskets.csv'
GROUPS = ('actual','shuffled','fresh','paired')
SLOTS = ('selected','initial','early','last')
SEEDS = prior.MEMBERS
SPECS = check.specs()
SHARDS = dict(original=range(1),**{f'permutation_{i}':range(i*40+1,min((i+1)*40+1,200)) for i in range(5)},
              restarts=range(200,239),matched=range(239,278))
assert [i for items in SHARDS.values() for i in items]==list(range(len(SPECS)))
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)


def inputs():
    hashes = read(ARCHIVE/'archive.json')
    assert sha(ARCHIVE/'summary.json')==hashes['summary.json']==sha(SOURCE/'summary.json')
    assert sha(ARCHIVE/'receipts.json')==hashes['receipts.json']
    assert sha(BASKETS)=='70f725f01ba2862f4ad4b6cbc3aa32580fcde42c0196b7a57ec9b60d419c0226'
    revision = ROOT/'docs/research_20261214_bce_retrain_null_recovery.md'
    failure = ROOT/'docs/evidence/20261214_bce_retrain_null_recovery/a001.json'
    assert sha(failure)=='035646a4b0f9aeda3870250b5ba3a99c166c90f45546f409271a894c6216c018'
    return prior.inputs()+canonical.inputs()+[revision,failure,BASKETS,ARCHIVE/'archive.json',ARCHIVE/'receipts.json',ARCHIVE/'summary.json']+book.locked(
        SOURCE/'summary.json',*(SOURCE/f'{p}_{k}.parquet' for p in fixed.PHASES for k in ('weekly','signals')))


def base_data(seed):
    days = pd.read_parquet(SOURCE/'validation_signals.parquet',columns=['date']).date
    data,mu,sd,mask = canonical.tensors(seed,days)
    old = torch.load(prior.checkpoint(seed),weights_only=True,map_location='cpu')
    assert torch.equal(mu,old['mu']) and torch.equal(sd,old['sd'])
    return data,mu,sd,mask


def identity(cp,seed):
    actual = torch.load(prior.checkpoint(seed),weights_only=True,map_location='cpu')['state']
    err = max((cp['selected'][k]-v).abs().max().item() for k,v in actual.items())
    ref = pd.read_csv(canonical.TRACE,float_precision='round_trip')
    ref = ref[(ref.arm=='fixed_5')&(ref.seed==seed)].sort_values('step')
    diff = float(np.max(abs(ref[['train_bce','val_bce']].to_numpy()-np.asarray(cp['trace']))))
    print('seed',seed,'max parameter delta',err,'max trace delta',diff,flush=True)
    assert cp['step']=={42:100,43:14,44:81}[seed] and err==0. and diff<2.e-6
    return dict(parameter=err,trace=diff)


def verify_original():
    errors = {}
    for phase in fixed.PHASES:
        ref = pd.read_parquet(SOURCE/f'{phase}_signals.parquet').set_index('date')
        by_head = []
        for seed in SEEDS:
            _,mu,sd,_ = base_data(seed)
            state = torch.load(state_path(0,seed),weights_only=True,map_location='cpu')
            x = (prior.vectors(phase,ref.index,seed)-mu)/sd
            by_head.append(check.predict(state,x)[0])
        scores = np.stack(by_head).mean(0)
        error = float(np.max(abs(scores-ref.reference.to_numpy())))
        assert error<2.e-5 and np.array_equal(scores>0,ref.long.to_numpy())
        errors[phase] = dict(n=len(ref),max_error=error,disagree=0)
    assert sum(v['n'] for v in errors.values())==435
    save(OUT/'identity.json',errors)


def preflight():
    inputs()
    assert check.resume_check(OUT)
    labels = []
    for seed in SEEDS:
        (_,y,w,_,vy),mu,sd,mask = base_data(seed)
        labels.append([check.signature(i) for i in (y,w,vy)])
    for p in fixed.PHASES:
        active = book.roster(p)[1]
        days = active.index[active]
        z = prior.signals(p,active)
        assert z.index.equals(days)
    assert labels[0]==labels[1]==labels[2]
    _,_,g,rows = canonical.population()
    permutations = np.stack([canonical.mapping(i,g,rows) for i in range(200)])
    for order in permutations:
        assert torch.equal(w[order],w)
        for value in torch.unique(w):
            use = w==value
            assert y[order][use].sum()==y[use].sum()
    assert len(np.unique(permutations,axis=0))==200
    assert len(SPECS)==len(set(SPECS))==278
    save(OUT/'ready.json',dict(labels=labels[0],samples=len(w),strata=len(g),augmented=634,sizes=[len(x) for x in g],
         trials=len(SPECS),sha=check.signature(torch.from_numpy(permutations)),resume=True,
         flips=[int((y[i]!=y).sum()) for i in permutations]))
    print('resume, original logits, label bundles and mappings verified',flush=True)


def state_path(i,seed):
    return OUT/'checkpoints'/f'draw_{i:03d}_{seed}.pt'


def input_order(tensors,i,g):
    x,y,w,vx,vy = tensors
    group,permutation,init = SPECS[i]
    return x,y[canonical.mapping(permutation,*g)],w,vx,vy


def train_shard(name):
    (OUT/'checkpoints').mkdir(exist_ok=True)
    lock = read(OUT/'ready.json')
    rows = []
    for seed in SEEDS:
        tensors,mu,sd,mask = base_data(seed)
        _,y,w,_,vy = tensors
        assert [check.signature(t) for t in (y,w,vy)]==lock['labels']
        g = canonical.population()[2:]
        for i in SHARDS[name]:
            family,permutation,init = SPECS[i]
            actual_seed = check.seed_for(init,seed)
            current = input_order(tensors,i,g)
            file = state_path(i,seed)
            cp = check.train(current,actual_seed,file,divisor=473,mask=mask)
            assert cp['epoch']==len(cp['trace'])==100
            best = np.argmin(np.asarray(cp['trace'])[:,1])
            assert int(best+1)==cp['step'] and cp['best']==cp['trace'][best][1]
            errors = identity(cp,seed) if i==0 else None
            assert all(torch.equal(cp['early'][k],cp['model'][k]) for k in ('proj.weight','proj.bias'))
            rows.append(dict(draw=i,group=family,shuffle=permutation,init=init,encoder=seed,
                        seed=actual_seed,errors=errors,step=int(cp['step']),bce=cp['best'],file=sha(file)))
            print('frozen',i,seed,'seed',actual_seed,'step',cp['step'],'bce',round(cp['best'],6),flush=True)
    if name=='original':
        verify_original()
    save(OUT/f'{name}.json',rows)


def load_heads():
    frozen = [r for part in SHARDS for r in read(OUT/f'{part}.json')]
    heads = {(r['draw'],r['encoder']):r for r in frozen}
    assert len(heads)==len(frozen)==834
    for (i,seed),r in heads.items():
        assert (r['group'],r['shuffle'],r['init'])==SPECS[i]
        assert r['seed']==check.seed_for(r['init'],seed) and sha(state_path(i,seed))==r['file']
    return heads


def signals():
    heads = load_heads()
    rows = []
    save(OUT/'selection.json',dict(frozen=[r for r in heads.values()],ordered=[list(k) for k in SPECS]))
    for phase in fixed.PHASES:
        active = book.roster(phase)[1]
        current = active.index[active]
        vectors = {}
        for seed in SEEDS:
            train_data,mu,sd,_ = base_data(seed)
            vy = train_data[4]
            del train_data
            vectors[seed] = (prior.vectors(phase,current,seed)-mu)/sd
        labeled = current.get_indexer(pd.DatetimeIndex(read(prior.STOCK/'dates.json')['validation']))
        ref = pd.read_parquet(SOURCE/f'{phase}_signals.parquet').set_index('date')
        assert current.equals(ref.index)
        scores,stats = [],[]
        for i,(family,permutation,init) in enumerate(SPECS):
            by_head = []
            for seed in SEEDS:
                state = torch.load(state_path(i,seed),weights_only=True,map_location='cpu')
                preds = check.predict(state,vectors[seed])
                if phase=='validation':
                    assert len(labeled)==123 and labeled.min()>=0
                    value = float(F.binary_cross_entropy_with_logits(torch.from_numpy(preds[0,labeled]),vy))
                    assert abs(value-state['best'])<2.e-6
                by_head.append(preds)
            z = np.stack(by_head).mean(0)
            assert z.shape==(4,len(current)) and np.isfinite(z).all()
            if i==0:
                assert np.array_equal(z[0]>0,ref.long.to_numpy())
                diff = float(np.max(abs(z[0]-ref.reference.to_numpy())))
                print(phase,'original maximum logit error',diff,flush=True)
                assert diff<2.e-5
            if i in range(1,200):
                np.testing.assert_array_equal(z[1],scores[0][1])
            if i>=239:
                np.testing.assert_array_equal(z[1],scores[i-39][1])
            scores.append(z)
            for j,slot in enumerate(SLOTS):
                v = z[j]
                bce = None
                if phase=='validation':
                    bce = float(F.binary_cross_entropy_with_logits(torch.from_numpy(v[labeled]),vy))
                stats.append(dict(draw=i,slot=slot,group=family,init=init,shuffle=permutation,validation_bce=bce,
                     short=int((v<=0.).sum()),changes=int(np.diff((v>0.).astype(int)).astype(bool).sum()),
                     disagree=int(((v>0.)!=ref.long.to_numpy()).sum()),signs=np.packbits(v>0.).tobytes().hex(),
                     logits=','.join(map(str,v.tolist()))))
        file = OUT/f'{phase}_signals.parquet'
        save(file,pd.DataFrame(stats))
        rows.append(dict(phase=phase,active=len(current),dates=current.strftime('%Y-%m-%d').tolist(),
                         signal=sha(file),error=diff))
    save(OUT/'signals.json',dict(locked=sha(OUT/'selection.json'),phases=rows))

def price(phase):
    sealed = read(OUT/'signals.json')
    assert sealed['locked']==sha(OUT/'selection.json')
    meta, = [r for r in sealed['phases'] if r['phase']==phase]
    file = OUT/f'{phase}_signals.parquet'
    assert sha(file)==meta['signal']
    sig = pd.read_parquet(file)
    r,active = book.roster(phase)
    t = book.Tape(pd.read_parquet(book.frame_path(phase)),active.index)
    assert meta['dates']==active.index[active].strftime('%Y-%m-%d').tolist()
    assert len(sig)==1112
    signals = np.zeros((len(sig),len(active)),bool)
    for j,line in enumerate(sig.itertuples(index=False)):
        s = np.unpackbits(np.frombuffer(bytes.fromhex(line.signs),np.uint8))[:meta['active']].astype(bool)
        np.testing.assert_array_equal(s,np.fromstring(line.logits,sep=',')>0.)
        signals[j,active.to_numpy()] = s
    def holdings(share):
        return t.dense(book.orders(r,book.decision('ACTUAL',active,share)))
    raw = holdings(1.)+holdings(0.)
    w = pd.read_parquet(SOURCE/f'{phase}_weekly.parquet')
    asset = np.where(t.miss,0.,t.asset)
    days = (t.schedule.exit_at-t.schedule.entry_at).dt.total_seconds().to_numpy()/86400.
    frames,checks = [],[]
    for fee,borrow in book.COSTS:
        panel = null.net_paths(raw*t.fill,asset,t.days,signals,fee,borrow)
        f = w[w.fee==fee]
        assert list(f[f.arm=='BASE'].date)==list(active.index)
        np.testing.assert_allclose(panel[0],f[f.arm=='BASE'].net,atol=1.e-12,rtol=0)
        check_rows = [0,1,2,3,200,201,202,239,240,241]
        for i in np.flatnonzero(sig.draw.isin(check_rows)):
            real = t.replay(holdings(signals[i]),fee,borrow)
            error = float(np.max(np.abs(real.net.to_numpy()-panel[i])))
            assert error<1.e-12
            checks.append(error)
        for n in ([153] if phase=='validation' else [295,255]):
            ref = f[f.arm=='BASE__LONG'].net.to_numpy()[:n]
            stats = fixed.review.pairs.statistics(panel[:,:n],days[None,:n])
            z = sig.drop(columns=['signs','logits','short','changes','disagree']).copy()
            a = signals[:,:n][:,active.to_numpy()[:n]]
            z['short'] = (~a).sum(1)
            z['changes'] = (a[:,1:]!=a[:,:-1]).sum(1)
            z['disagree'] = (a!=a[0]).sum(1)
            for j,k in enumerate(fixed.review.pairs.BASIC):
                z[k] = stats[:,j]
            z['vs_long'] = z.bp-ref.mean()*1.e4
            z['vs_old'] = z.bp-z.bp.iloc[0]
            frames.append(z.assign(fee=fee,weeks=n))
    dest = OUT/f'{phase}_audit.parquet'
    save(dest,pd.concat(frames,ignore_index=True))
    save(OUT/f'{phase}.json',dict(scalar=len(checks),maximum=max(checks),audit=sha(dest)))
    print(phase,'checked',len(checks),'scalar replays',flush=True)


def describe(x):
    x = np.asarray(x,dtype=float)
    assert np.isfinite(x).all()
    return dict(median=float(np.median(x)),q05=float(np.quantile(x,.05)),q95=float(np.quantile(x,.95)),
                minimum=float(x.min()),maximum=float(x.max()))


def report():
    output = []
    for phase in fixed.PHASES:
        p = OUT/f'{phase}_audit.parquet'
        assert read(OUT/f'{phase}.json')['audit']==sha(p)
        data = pd.read_parquet(p)
        for (n,fee,slot),g in data.groupby(['weeks','fee','slot']):
            original,shuffled,fresh,paired = [g[g.group.eq(k)].sort_values('init') for k in GROUPS]
            assert [len(v) for v in [original,shuffled,fresh,paired]]==[1,199,39,39]
            a = original.iloc[0]
            np.testing.assert_array_equal(fresh.init,paired.init)
            diff = fresh.bp.to_numpy()-paired.bp.to_numpy()
            if slot=='initial':
                assert (diff==0.).all() and (shuffled.bp==a.bp).all()
            cols = list(fixed.review.pairs.BASIC)+['short','changes','disagree','vs_long']
            if phase=='validation':
                cols.append('validation_bce')
            upper = int((shuffled.bp>=a.bp-1.e-10).sum())
            result = dict(phase=phase,weeks=int(n),fee=int(fee),slot=slot,exceed=upper,
                      actual={k:float(a[k]) for k in cols},upper=float((upper+1)/200),
                      randomized={k:describe(shuffled[k]) for k in cols},
                      restarts={k:describe(fresh[k]) for k in cols},paired=describe(diff),
                      paired_wins=int((diff>1.e-10).sum()),above_long=int((fresh.vs_long>1.e-10).sum()),
                      above_old=int((fresh.vs_old>1.e-10).sum()),paired_indices=fresh.init[diff>1.e-10].tolist())
            output.append(result)
    selected = [z for z in output if z['weeks'] in (153,295) and z['slot']=='selected']
    assert len(selected)==4
    both = {str(n):sorted(set.intersection(*(set(z['paired_indices']) for z in selected if z['weeks']==n)))
            for n in (153,295)}
    condition = all(z['actual']['bp']>z['randomized']['bp']['q95'] and z['paired']['median']>0.
                    for z in selected) and all(len(v)>=26 for v in both.values())
    save(OUT/'summary.json',dict(rows=output,same_pair_wins=both,stable=condition,
                                signals=read(OUT/'signals.json'),files=fixed.stamp()))
    print('results',len(output),'stable',condition,flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'])
        for name in SHARDS:
            steps[name] = [f'{name}.json']
        steps['original'].append('identity.json')
        steps.update(signals=['selection.json','signals.json','validation_signals.parquet','test_signals.parquet'],
                     validation=['validation.json','validation_audit.parquet'],
                     history=['test.json','test_audit.parquet'],report=['summary.json'])
        needs = list(dict.fromkeys(fixed.NEEDS+['direction_head_a001_history','bce_timing_a001_report']))
        publish(Path(__file__),sys.argv[2],lambda:fixed.inputs()+inputs(),steps,needs,protocol=PROTOCOL,
                deps=fixed.deps()+[Path(m.__file__) for m in (prior,null,check,canonical)])
    elif stage in SHARDS:
        train_shard(stage)
    else:
        dict(preflight=preflight,signals=signals,validation=lambda:price('validation'),
             history=lambda:price('test'),report=report)[stage]()
