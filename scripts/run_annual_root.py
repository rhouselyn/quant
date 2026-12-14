"""Yearly expanding fits using labels strictly available before January in Shanghai."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch

import direction_trial as trial
import root_step_policy as path
import roster_transfer as compare
import run_matched_loss as standard
from hybrid_persistent import OUT, ROOT, publish, read, save, sha

control, c, book, fixed, audit = trial.control,trial.c,trial.book,trial.fixed,trial.audit
ROOTS, SEEDS = control.PATHS, control.SEEDS
SUPPLY = audit.run('bce_transfer')
PROTOCOL = ROOT/'docs/research_20261214_annual_root_protocol.md'
YEARS = {'validation': (2018,2019,2020), 'test': tuple(range(2021,2027))}
PARENTS = dict(PROXYROLL='FLAT',LEGROLL='FLAT')
STATUS = [f'year_{year}.json' for year in YEARS['validation'][1:]]
STORAGE = OUT/'trained'


def inputs():
    files = standard.inputs()+control.inputs()
    files += audit.signed('bce_transfer',['baskets.parquet',*[p+'_components.parquet' for p in fixed.PHASES]])
    files += audit.signed('root_steps',[p+'_members.parquet' for p in fixed.PHASES])
    for tag,mods in [('root_steps',(standard,standard.canonical,standard.trainer,path,path.clocks)),
                     ('bce_transfer',(compare,book)),('sign_delay',(trial,control,trial.avg))]:
        src = audit.run(tag)
        manifest = read(src/'manifest.json')['files']
        for m in mods:
            p = src/'source'/Path(m.__file__).name
            assert sha(p)==sha(Path(m.__file__))==manifest[str(p)]
            files.append(p)
    files += [ROOT/f'docs/research_20261214_{k}_results.md' for k in
                ('root_steps','bce_transfer','label_link','paired_dates','sign_delay')]
    return list(dict.fromkeys(files+[ROOT/'tests/test_annual_root.py']))


def observations(phase):
    """Obtain the two counterfactual gross spreads independently of old directional predictions."""
    r,active = book.roster(phase)
    tape = book.Tape(pd.read_parquet(book.frame_path(phase)),active.index)
    clock = path.clocks.clock(tape.raw,active)
    days = active.index[active]
    clock = clock.loc[days].copy()
    assert clock.index.year.unique().tolist()==list(YEARS[phase])
    assert (clock.decision.dt.year.to_numpy()==clock.index.year.to_numpy()).all()
    old = pd.read_parquet(SUPPLY/'baskets.parquet',columns=['date','longs','shorts']).set_index('date').loc[days]
    ids = (old.longs+'|'+old.shorts).str.split('|',expand=True,regex=False).to_numpy()
    assert ids.shape==(len(days),50) and all(len(set(a))==50 for a in ids)
    with np.load(standard.canonical.FEATURES,allow_pickle=False) as data:
        row = pd.DatetimeIndex(data['dates']).get_indexer(days)
        col = pd.Index(data['symbols']).get_indexer(ids.ravel()).reshape(ids.shape)
        assert row.min()>=0 and col.min()>=0
        y,valid = (data[k][row[:,None],col] for k in ('y','valid'))
        outcomes = [compare.proxy(v,m) for v,m in zip(y,valid,strict=True)]
    clock['PROXYROLL'],clock['proxy_missing'] = zip(*outcomes,strict=True)
    def held(q):
        intent = book.orders(r,book.decision('case',active,q))
        return tape.replay(tape.dense(intent),*book.COSTS[0]).set_index('date').loc[days]
    up,down = held(1.),held(0.)
    clock['LEGROLL'] = up.gross_ret-down.gross_ret+down.borrow_cost
    clock['traded_missing'] = up.missing+down.missing
    clock['usable'] = clock.proxy_missing.eq(0)&clock.traded_missing.eq(0)
    proof = pd.read_parquet(SUPPLY/f'{phase}_components.parquet',columns=['date','active','proxy','real','missing'],
                           filters=[('fee','=',10)]).set_index('date')
    sample = proof.loc[proof.active.astype(bool)]
    assert sample.index.equals(days)
    np.testing.assert_array_equal(clock.proxy_missing,sample.missing)
    for a,b in [('PROXYROLL','proxy'),('LEGROLL','real')]:
        np.testing.assert_allclose(clock[a],sample[b],rtol=0.,atol=1.e-12)
    assert not clock.isna().any().any()
    return clock


def available(table,year):
    cut = pd.Timestamp(year,1,1).tz_localize('Asia/Shanghai')
    if not table.ready.is_monotonic_increasing or not table.index.is_unique or not table.index.is_monotonic_increasing:
        raise ValueError('ambiguous clock')
    use = table.ready.lt(cut)
    matured = table.loc[use].copy()
    assert (matured.decision<cut).all() and (matured.exit<cut).all() and (matured.published<cut).all()
    eligible = matured.loc[matured.usable].copy()
    assert (eligible.index.year<year).all() and np.isfinite(eligible[list(PARENTS)]).all().all()
    return eligible


def source(table,year):
    visible = available(table,year)
    masked = table.copy()
    late = table.ready.ge(pd.Timestamp(year,1,1).tz_localize('Asia/Shanghai'))
    masked.loc[late,list(PARENTS)] = np.nan
    masked.loc[late,'usable'] = ~masked.loc[late,'usable']
    pd.testing.assert_frame_equal(visible,available(masked,year),check_exact=True)
    pd.testing.assert_frame_equal(visible,available(table.loc[~late],year),check_exact=True)
    return visible


def feature_pool(phases):
    frames = []
    models = {s:[] for s in SEEDS}
    for phase in phases:
        panel,_,vectors = c.decode(phase)
        days = panel.index[panel.active]
        frames.append(days)
        for s in SEEDS:
            np.testing.assert_array_equal(vectors[s],standard.prior.current(phase,s,days).numpy())
            models[s].append(vectors[s])
    dates = frames[0].append(frames[1:])
    assert dates.is_unique and dates.is_monotonic_increasing
    return dates,{s:np.concatenate(models[s]) for s in SEEDS}


def expand(base,extra,target):
    """Keep the locked training engine's denominator 473 with a common weight factor."""
    x,y,w = base
    n = len(extra)
    assert len(target)==n and x.shape==(1107,50,129)
    assert torch.isfinite(extra).all() and torch.isfinite(target).all()
    assert abs(float(w.sum())-473.)<1.e-4
    weights = torch.cat([w,torch.ones(n,dtype=w.dtype)])*(473./(473.+n))
    labels = torch.cat([y,(target>0.).to(y.dtype)])
    assert abs(float(weights.sum())-473.)<.001
    return torch.cat((x,extra)),labels,weights


def tensors(seed,pool,selected,arm):
    days,vector = pool
    pos = days.get_indexer(selected.index)
    assert len(pos)>0 and pos.min()>=0
    raw,mu,sd,_ = standard.canonical_data(seed)
    new = (torch.as_tensor(vector[seed][pos])-mu)/sd
    y = torch.as_tensor(selected[arm].to_numpy())
    training = expand(raw[:3],new,y)
    assert training[0].dtype==torch.float32
    assert torch.equal(training[0][1107:],new)
    np.testing.assert_array_equal(training[1][1107:].numpy(),selected[arm].gt(0.))
    return training,mu,sd


def preflight():
    files = inputs()
    assert path.self_check(OUT/'restart')
    obs = observations('validation')
    pool = feature_pool(['validation'])
    assert obs.index.equals(pool[0])
    assert source(obs,2018).empty
    for arm in PARENTS:
        for seed in SEEDS:
            raw,mu,sd,_ = standard.canonical_data(seed)
            old = read(ROOTS/f'fit_{seed}.json')
            assert old['center']==mu.tolist() and old['scale']==sd.tolist()
            for year in YEARS['validation'][1:]:
                selected = source(obs,year)
                base = tensors(seed,pool,selected,arm)[0]
                assert len(base[0])==1107+len(selected)
                assert torch.equal(base[0][:1107],raw[0])
    save(OUT/'known_validation.parquet',obs.reset_index())
    save(OUT/'ready.json',dict(inputs=len(files),history=False,clock=sha(OUT/'known_validation.parquet'),
                                    resume=True,arms=list(PARENTS),years=YEARS))


def batch(year):
    return 'validation' if year<=2020 else 'test'


def table(phase):
    dest = OUT/'known_validation.parquet'
    assert sha(dest)==read(OUT/'ready.json')['clock']
    val = pd.read_parquet(dest).set_index('date')
    pd.testing.assert_frame_equal(val,observations('validation'),check_exact=True)
    if phase=='validation':
        return val
    assert phase=='test' and study.chosen()
    return pd.concat([val,observations('test')],verify_integrity=True)


def folder(year,k):
    return STORAGE/str(year)/k


def fit(year):
    phase = batch(year)
    arms = study.arms(phase)
    final = OUT/f'year_{year}.json'
    if not arms:
        assert phase=='test'
        save(final,dict(year=year,skipped=True))
        return
    calendar = table(phase)
    sample = source(calendar,year)
    pool = feature_pool(['validation'] if phase=='validation' else ['validation','test'])
    assert pool[0].equals(calendar.index) and len(sample)>0
    names = OUT/f'members_{year}.parquet'
    save(names,sample.rename_axis('date').reset_index())
    info = {}
    for k in arms:
        root = folder(year,k)
        info[k] = {}
        for seed in SEEDS:
            data,mu,sd = tensors(seed,pool,sample,k)
            trace = path.fit(root,seed,data)
            assert [a['step'] for a in trace]==list(range(1,101))
            signatures = [path.trainer.signature(v) for v in data]
            def state(step):
                t = path.restore(root/f'{seed}_{step:03d}.pt',trace[step-1])
                assert t['key']==[seed,'ROOT',473,*signatures] and t['step']==step
                return t['model']
            first,last = state(10),state(100)
            assert all(torch.equal(first[name],last[name]) for name in ('proj.weight','proj.bias'))
            info[k][seed] = dict(seed=seed,center=mu.tolist(),scale=sd.tolist(),trace=trace,signature=signatures)
            print('fit',year,k,seed,len(sample),sample.ready.max(),flush=True)
    save(final,dict(year=year,skipped=False,rows=len(sample),clock=sample.ready.max().isoformat(),
                    members=sha(names),heads=info))


def read_year(year,arms,calendar):
    meta = read(OUT/f'year_{year}.json')
    assert meta['year']==year and not meta['skipped'] and list(meta['heads'])==arms
    p = OUT/f'members_{year}.parquet'
    assert sha(p)==meta['members']
    v = source(calendar,year)
    pd.testing.assert_frame_equal(v,pd.read_parquet(p).set_index('date'),check_exact=True)
    assert meta['clock']==v.ready.max().isoformat() and meta['rows']==len(v)
    return meta


def design(phase,arms):
    calendar = table(phase)
    panel,legs,x = c.decode(phase)
    days = panel.index[panel.active]
    assert days.isin(calendar.index).all()
    raw = pd.read_parquet(ROOTS/f'{phase}_members.parquet',columns=['date','active','scores'])
    assert days.equals(pd.DatetimeIndex(raw.date[raw.active]))
    original = np.stack(raw.scores[raw.active].map(json.loads))
    baseline = original.mean(1)
    parts = {k:[] for k in arms}
    for year in YEARS[phase]:
        where = np.flatnonzero(days.year==year)
        assert len(where)>0
        current = days[where]
        cut = pd.Timestamp(year,1,1).tz_localize('Asia/Shanghai')
        assert (calendar.loc[current,'decision']>=cut).all()
        if year==2018:
            assert source(calendar,year).empty
            heads = {str(s):read(ROOTS/f'fit_{s}.json') for s in SEEDS}
            assert max(read(standard.prior.DATA/'dates.json')['train'])=='2017-12-15'
            meta = dict(rows=0,clock='original-only',heads={k:heads for k in arms})
        else:
            meta = read_year(year,arms,calendar)
            assert pd.Timestamp(meta['clock'])<cut
        for k in arms:
            info = meta['heads'][k]
            root = ROOTS/'steps' if year==2018 else folder(year,k)
            pieces = []
            for s in SEEDS:
                # Reuse the original batch dimensions for the exact 2018 path check.
                src = x[s] if year==2018 else x[s][where]
                z = path.predictions(root,info[str(s)],src)
                pieces.append(z[where] if year==2018 else z)
            scores = np.hstack(pieces)
            if year==2018:
                np.testing.assert_array_equal(scores,original[where])
            frame = pd.DataFrame(dict(date=current,arm=k,year=year,new_weeks=meta['rows'],
                through=meta['clock'],cutoff=cut.isoformat(),score=scores.mean(1),flat=baseline[where],
                **{f'z{s}':z.mean(1) for s,z in zip(SEEDS,pieces,strict=True)}))
            frame['main_long'] = frame.score.gt(0.)
            frame['changed'] = frame.main_long.ne(frame.flat.gt(0.))
            parts[k].append(frame)
    frames,plans = [],[]
    for k in arms:
        f = pd.concat(parts[k],ignore_index=True)
        assert pd.DatetimeIndex(f.date).equals(days)
        plans.append(c.choice(panel,k,f.set_index('date').main_long))
        frames.append(f)
    return trial.assemble(phase,panel,legs,plans,frames)


study = trial.Trial(PARENTS,design,['known_validation.parquet',*STATUS])


def extend(summary):
    proof = {}
    for phase,years in YEARS.items():
        arms = study.arms(phase)
        if not arms:
            assert all(read(OUT/f'year_{y}.json')['skipped'] for y in years)
            continue
        timeline = table(phase)
        for y in years:
            if y==2018:
                continue
            meta = read_year(y,arms,timeline)
            proof[y] = dict(rows=meta['rows'],through=meta['clock'],members=meta['members'])
            for k in arms:
                for seed in SEEDS:
                    trace = meta['heads'][k][str(seed)]['trace']
                    for rec in trace:
                        path0 = folder(y,k)/f"{seed}_{rec['step']:03d}.pt"
                        assert sha(path0)==rec['sha'] and read(path0.with_suffix('.json'))==rec
                        for p in (path0,path0.with_suffix('.json')):
                            summary['files'][str(p.relative_to(OUT))] = sha(p)
    summary['annual'] = proof


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        stages = dict(preflight=['ready.json','known_validation.parquet'])
        for p,years in YEARS.items():
            for y in years:
                if y>2018:
                    stages[f'year_{y}'] = [f'year_{y}.json']
            for op in ('plan_','settle_'):
                stages[op+p] = trial.stages()[op+p]
        stages['report'] = trial.stages()['report']
        needs = fixed.NEEDS+[read(audit.run(k)/'jobs.json')[-1]['id'] for k in
             ('root_steps','root_kit','plain_guard','matched_loss','bce_transfer','label_link','paired_dates','sign_delay')]
        modules = (path,path.clocks,compare,standard,standard.canonical,standard.loss,standard.trial,
                   standard.prior,standard.prior.model)
        publish(Path(__file__),sys.argv[2],inputs,stages,needs,protocol=PROTOCOL,
                deps=trial.deps()+[Path(m.__file__) for m in modules])
    elif cmd=='preflight':
        preflight()
    elif cmd.startswith('year_'):
        fit(int(cmd[5:]))
    else:
        study.run(cmd,extend)
