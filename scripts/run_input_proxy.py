"""Counterfactual means of two encoded legs. The legacy audit runs only after new orders are locked."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch

import historical_inputs as h
import leg_trial as legs
import legacy_direction as old
from hybrid_persistent import OUT, ROOT, publish, read, save, sha

c,book,audit,fixed = legs.c,legs.book,legs.audit,legs.fixed
DAY,S = legs.DAY,c.slim.SEEDS
PARENTS = dict(LEGPAIR='SPLIT',LEGL='SPLIT',LEGS='SPLIT',UNITPAIR='SPLIT',BROADPAIR='SPLIT')
DUAL = ('LEGPAIR','UNITPAIR','BROADPAIR')
GRID = pd.date_range('2000-01-07','2026-10-09',freq='W-FRI')
PROTOCOL = ROOT/'docs/research_20261214_input_proxy_protocol.md'


def inputs():
    files = c.inputs()+fixed.inputs()+old.inputs()
    for p in fixed.PHASES:
        files += book.sources(p)
    files += audit.signed('bce_timing',[f'{p}_signals.parquet' for p in fixed.PHASES])
    files += audit.signed('day_root',['sessions.json',*(f's{s}.json' for s in S)])
    files += audit.signed('direct_legs')+audit.signed('bce_transfer')
    proof = read(DAY/'summary.json')['files']
    for k,v in read(DAY/'sessions.json').items():
        if k>'2026-10-09':
            continue
        p = DAY/'sessions'/f'{k}.npz'
        assert proof[str(p.relative_to(DAY))]==v==sha(p)
        files.append(p)
    for s in S:
        p = c.KIT/'weights'/f's{s}.json'
        assert sha(p)==c.slim.WEIGHTS[s]==read(c.KIT/'summary.json')['files'][str(p.relative_to(c.KIT))]
        files.append(p)
        for name,v in read(DAY/f's{s}.json').items():
            if int(name[1:4])<448:
                p = DAY/str(s)/name
                assert sha(p)==v==proof[str(p.relative_to(DAY))]
                files.append(p)
    for m,tag in ((c.slim,'day_root'),(h,'day_root'),(old,'bce_timing')):
        src = audit.run(tag)
        p = src/'source'/Path(m.__file__).name
        assert sha(p)==sha(Path(m.__file__))==read(src/'manifest.json')['files'][str(p)]
        files.append(p)
    files += [ROOT/'tests/test_input_proxy.py',ROOT/'docs/research_20261214_day_root_results.md',
              ROOT/'docs/research_20261214_bce_transfer_results.md',ROOT/'docs/research_20261214_direct_legs_results.md']
    return list(dict.fromkeys(files))


def codes(days):
    keys = pd.DatetimeIndex(list(read(DAY/'sessions.json')))
    t = keys.get_indexer(days)
    assert t.min()>=13 and t.max()<448 and np.all(np.diff(t)>0)
    for j in np.unique(t//12):
        k = f'b{12*j:03d}.npz'
        blocks = []
        chosen = t[t//12==j]
        for s in S:
            with np.load(DAY/str(s)/k,allow_pickle=False) as z:
                positions = chosen%12
                np.testing.assert_array_equal(z['i'][positions],GRID.get_indexer(keys[chosen]))
                blocks.append((z['z'][positions],z['score'][positions]))
        for i,n in enumerate(chosen):
            yield keys[n],np.stack([q[0][i] for q in blocks]),np.stack([q[1][i] for q in blocks])


def centers(z,left,right):
    """Per-encoder side means with optional weights and an explicit side indicator."""
    out = np.empty((len(z),2,129))
    for col,(ix,w) in enumerate((left,right)):
        if np.min(ix)<0 or len(set(ix))!=len(ix):
            raise ValueError('bad group indices')
        v = z[:,ix].astype(float)
        if not np.isfinite(v).all():
            raise ValueError('invalid stock representation')
        if w is None:
            mean = v.mean(1)
        else:
            if not (np.isfinite(w).all() and (w>0).all() and abs(w.sum()-1.)<1.e-12):
                raise ValueError('bad unit portfolio')
            mean = (v*w[None,:,None]).sum(1)
        out[:,col,:128] = mean
        out[:,col,-1] = 1-2*col
    return out


def values(x,models):
    k = []
    for j,s in enumerate(S):
        parts = c.slim.leg_values(x[:,j],models[s])
        bias = np.full(len(x),models[s]['output.bias'][0])
        k.append(np.column_stack([parts,bias]))
    return np.stack(k,axis=1)


def prepare(phase,panel,roster,arms):
    dates = panel.index[panel.active]
    actual = book.roster(phase)[0]
    names_by_date = {(d,s):list(v.sort_values('rank').symbol) for (d,s),v in actual.groupby(['date','side'])}
    units = {(d,s):v for (d,s),v in roster.groupby(['date','side'])}
    cases = {k:[] for k in ('ORIGINAL',*arms)}
    tokens,observed = [],[]
    for date,z,raw in codes(dates):
        with np.load(DAY/'sessions'/f'{date:%Y-%m-%d}.npz',allow_pickle=False) as src:
            mask = src['available']
            names = pd.Index(src['columns'])
            meta = json.loads(src['meta'].tobytes())
        assert date==pd.Timestamp(meta['date']) and pd.Timestamp(meta['latest'])<date and names.tolist()==meta['symbols']
        level = np.mean([h.ranks(a[None],mask[None])[0] for a in raw],axis=0)
        ids = h.choose(level,mask,names.to_numpy(),set(meta['rz']))
        assert len(ids)==50 and len(set(ids))==50
        a,b = (np.array(ids[:40]),None),(np.array(ids[40:]),None)
        l,r = [(names.get_indexer(names_by_date[date,s]),None) for s in (1,-1)]
        u,v = [(names.get_indexer(g.symbol),g.unit.to_numpy()) for g in (units[date,1],units[date,-1])]
        whole = np.flatnonzero(mask),None
        assert all(ix.min()>=0 and mask[ix].all() for ix,_ in (l,r,u,v))
        options = dict(ORIGINAL=(a,b),LEGPAIR=(l,r),LEGL=(l,b),LEGS=(a,r),UNITPAIR=(u,v),BROADPAIR=(whole,whole))
        for k in cases:
            cases[k].append(centers(z,*options[k]))
        marker = np.broadcast_to(np.r_[np.ones(40),-np.ones(10)][None,:,None],(3,50,1))
        tokens.append(np.concatenate([z[:,ids],marker],axis=2).astype(np.float32))
        observed.append(dict(date=date,market=len(whole[0]),common_long=len(set(a[0])&set(l[0])),
                         common_short=len(set(b[0])&set(r[0])),common_unit_short=len(set(b[0])&set(v[0])),
                         old_long='|'.join(names[a[0]]),old_short='|'.join(names[b[0]])))
    details = pd.DataFrame(observed).set_index('date')
    assert details.index.equals(dates)
    return {k:np.stack(v) for k,v in cases.items()},np.stack(tokens),details


def forward(cases,models):
    pred = {k:values(x,models) for k,x in cases.items()}
    error = None
    if {'LEGPAIR','LEGL','LEGS'}<=set(cases):
        v = pred['LEGPAIR']-pred['ORIGINAL']
        d = (pred['LEGL']-pred['ORIGINAL'])+(pred['LEGS']-pred['ORIGINAL'])
        np.testing.assert_allclose(v,d,rtol=0.,atol=1.e-12)
        error = float(np.max(np.abs(v-d)))
    return pred,error


def score(pred):
    return pred.sum(axis=2).mean(axis=1)


def design(phase,arms):
    panel,roster,_ = c.decode(phase)
    cases,_,observed = prepare(phase,panel,roster,arms)
    outputs,identity = forward(cases,c.slim.weights(c.KIT/'weights'))
    source = c.reference(phase,'scenarios').set_index('date',verify_integrity=True)
    assert source.index.equals(observed.index)
    base = score(outputs['ORIGINAL'])
    np.testing.assert_allclose(base,source.score,rtol=1.e-4,atol=2.e-5)
    np.testing.assert_array_equal(base>0.,source.main_long)
    observed['score'] = base
    observed['original_error'] = np.abs(base-source.score)
    observed['identity'] = identity if identity is not None else np.nan
    plans,records = [],[]
    for k in arms:
        a = outputs[k]
        comp = a.mean(1)
        delta = (a-outputs['ORIGINAL']).mean(1)
        frame = pd.DataFrame(dict(arm=k,score=score(a),original=base,long_value=comp[:,0],
                short_value=comp[:,1],bias=comp[:,2],long_change=delta[:,0],short_change=delta[:,1]),index=observed.index)
        frame['main_long'] = frame.score.gt(0.)
        frame['flip'] = frame.main_long!=source.main_long
        for i,s in enumerate(S):
            frame[f'seed{s}'] = a[:,i].sum(1)
        plan = c.choice(panel,k,frame.main_long)
        frame['long_target'] = plan.set_index('date').long_target.loc[frame.index]
        np.testing.assert_array_equal(frame.long_target.gt(.5),frame.main_long)
        plans.append(plan)
        records.append(frame.reset_index())
    return dict(**c.assemble(phase,panel,roster,plans,records),groups=observed.reset_index())



def prior_models():
    models = {}
    for s in S:
        q = torch.load(old.checkpoint(s),weights_only=True,map_location='cpu')
        w = {k:v.double().numpy() for k,v in q['state'].items()}
        models[s] = dict(**w,center=q['mu'].reshape(129).double().numpy(),scale=q['sd'].reshape(129).double().numpy())
    return models


def prior_check(phase):
    """This is run from report, after sealed order replay and selection of all permitted accounts."""
    lock = read(OUT/f'{phase}_lock.json')
    assert all(sha(OUT/k)==h for k,h in lock['files'].items())
    arms = lock['arms']
    panel,roster,_ = c.decode(phase)
    cases,tokens,groups = prepare(phase,panel,roster,arms)
    predicted,error = forward(cases,prior_models())
    ref = pd.read_parquet(audit.run('bce_timing')/f'{phase}_signals.parquet').set_index('date')
    assert groups.index.equals(ref.index)
    actual = np.column_stack([old.forward(torch.from_numpy(tokens[:,i].copy()),s) for i,s in enumerate(S)])
    proxy = predicted['ORIGINAL'].sum(axis=2)
    np.testing.assert_allclose(actual,proxy,rtol=1.e-4,atol=2.e-5)
    np.testing.assert_allclose(actual,ref[[f'z{s}' for s in S]],rtol=1.e-4,atol=2.e-5)
    base = score(predicted['ORIGINAL'])
    np.testing.assert_array_equal(base>0.,ref['long'])
    g = pd.read_parquet(OUT/f'{phase}_groups.parquet')
    data = pd.read_parquet(OUT/f'{phase}_scenarios.parquet')
    details = dict(weeks=len(g),common_long=float(g.common_long.mean()),common_short=float(g.common_short.mean()),
                root_error=float(g.original_error.max()),legacy_error=float(np.abs(actual-proxy).max()),
                legacy_ref=float(np.abs(base-ref.reference).max()),
                root_identity=float(g.identity.max()) if error is not None else None,legacy_identity=error,arms={})
    output = []
    for k in arms:
        frame = data[data.arm.eq(k)].copy().set_index('date')
        assert frame.index.equals(ref.index)
        v = score(predicted[k])
        gap = np.abs(v-frame.score.to_numpy())
        changed = (v>0.)!=frame.main_long.to_numpy()
        frame['legacy'] = v
        frame['legacy_base'] = base
        frame['legacy_diff'] = changed
        frame['legacy_flip'] = (v>0.)!=(base>0.)
        details['arms'][k] = dict(root_flips=int(frame.flip.sum()),legacy_flips=int(frame.legacy_flip.sum()),
                    long_move=float(frame.long_change.abs().mean()),short_move=float(frame.short_change.abs().mean()),
                    avg_abs_gap=float(gap.mean()),changed=int(changed.sum()),
                    dates=list(frame.index[changed].strftime('%Y-%m-%d')),root_long=int(frame.main_long.sum()),
                    legacy_long=int((v>0.).sum()))
        output.append(frame.reset_index())
    save(OUT/f'{phase}_legacy.parquet',pd.concat(output,ignore_index=True))
    return details


def summarize(q):
    phases = fixed.PHASES if q['selected'] else ('validation',)
    q['simpler'] = [k for k in q['selected'] if k in DUAL and all(q[p+'_verdict'][k]['gates']['simpler'] for p in phases)]
    q['observed'] = {p:prior_check(p) for p in phases}
    q['files'] = fixed.stamp()


def preflight():
    src = inputs()
    rng = np.random.default_rng(739)
    z = rng.normal(size=(3,580,128))
    a,b = (np.arange(40),None),(np.arange(40,50),None)
    u,v = (np.arange(60,80),None),(np.arange(90,100),None)
    cases = {k:centers(z,*pair)[None] for k,pair in dict(ORIGINAL=(a,b),LEGPAIR=(u,v),LEGL=(u,b),LEGS=(a,v)).items()}
    results,err = forward(cases,c.slim.weights(c.KIT/'weights'))
    assert err is not None and results['LEGPAIR'].shape==(1,3,3)
    save(OUT/'ready.json',dict(paths=len(src),arms=list(PARENTS),identity=err,primary='LEGPAIR'))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        stages = dict(preflight=['ready.json'],**legs.trial.stages())
        stages['plan_validation'].append('validation_groups.parquet')
        stages['report'].append('validation_legacy.parquet')
        needs = fixed.NEEDS+[read(audit.run(k)/'jobs.json')[-1]['id'] for k in
                 ('root_kit','plain_guard','day_root','direct_legs','bce_transfer','bce_timing')]
        publish(Path(__file__),sys.argv[2],inputs,stages,needs,protocol=PROTOCOL,
                deps=legs.trial.deps()+[Path(m.__file__) for m in (legs,h,old)])
    elif cmd=='preflight':
        preflight()
    else:
        legs.LegTrial(PARENTS,design,lock=('validation_groups.parquet',)).run(cmd,summarize)
