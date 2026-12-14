"""Mix the protected targets of the fixed final-step ROOT restart accounts, no optimizer."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import init_pool as pool
import root_choices as c
import sleeve_matrix as matrix
import hybrid_guard_trial as trial
from hybrid_persistent import OUT,O,ROOT,read,save,publish,sha

book,fixed = c.book,c.fixed
PROTOCOL = ROOT/'docs/research_20261214_fresh_pool_protocol.md'
SOURCE = O/'root_pairs_v1/a001'
CHECK = O/'sleeve_attribution_v1/a001'
ARMS = tuple(pool.WINDOWS)
PAIRS = [(a,'POOL39') for a in ARMS[1:]]
REFS = c.REFS
MODELS = list(range(1,40))


def inputs():
    files = c.inputs()+fixed.inputs()
    files += c.audit.signed('root_pairs',['frozen.json','validation_scores.parquet','test_scores.parquet'])
    files += c.audit.signed('sleeve_attribution',['accounts.parquet','w153.npz','w295.npz','w255.npz'])
    for tag,modules in [('sleeve_attribution',[matrix]),('root_steps',[c,c.slim,pool.clock])]:
        path = c.audit.run(tag)
        for mod in modules:
            src = path/'source'/Path(mod.__file__).name
            assert sha(src)==sha(Path(mod.__file__))==read(path/'manifest.json')['files'][str(src)]
            files.append(src)
    return files+[ROOT/f'docs/research_20261214_{tag}_results.md' for tag in ('sleeve_attribution','root_pairs','root_steps')]


def preflight():
    files = inputs()
    for a in (np.empty((0,39)),np.ones((5,39)),np.tile(np.arange(39)/100.,(5,1))):
        w = pool.weights(a)
        assert min(w)>0 and max(w)<3.*min(w)
    save(OUT/'ready.json',dict(inputs=len(files),members=MODELS,arms=ARMS))


def signal(phase,active):
    path = SOURCE/f'{phase}_scores.parquet'
    frozen = read(SOURCE/'frozen.json')[phase]
    assert sha(path)==frozen['sha'] and active.index[active].strftime('%Y-%m-%d').tolist()==frozen['dates']
    g = pd.read_parquet(path,filters=[('family','=','fresh'),('slot','=','last')]).sort_values('init')
    assert list(g.init)==MODELS
    scores = np.stack([np.fromstring(r,sep=',') for r in g.signals]).T
    assert scores.shape==(int(active.sum()),39) and np.isfinite(scores).all()
    np.testing.assert_array_equal((scores<=0).sum(0),g.short)
    flags = np.zeros((len(active),39),bool)
    flags[active] = scores>0.
    return flags


def shadow(phase):
    if phase=='test' and not trial.eligible():
        save(OUT/'test_members.json',dict(skipped=True))
        return
    panel,legs,_ = c.decode(phase)
    t = book.Tape(pd.read_parquet(book.frame_path(phase)),panel.index)
    clock = pool.clock.clock(t.raw,panel.active)
    flags = signal(phase,panel.active)
    shares = np.where(flags,panel.up.to_numpy()[:,None],panel.down.to_numpy()[:,None])
    net = np.zeros_like(shares)
    lengths = (153,) if phase=='validation' else (295,255)
    rows = pd.read_parquet(CHECK/'accounts.parquet',filters=[
        ('slot','=','last'),('arm','=','SPLIT'),('weeks','in',list(lengths))])
    ref = rows.set_index(['init','weeks','fee'],verify_integrity=True)
    for n in lengths:
        with np.load(CHECK/f'w{n}.npz',allow_pickle=False) as old:
            np.testing.assert_array_equal(old['dates'],panel.index[:n])
            np.testing.assert_array_equal(old['signals'][39:],flags[:n].T)
            np.testing.assert_allclose(old['shares'][matrix.ARMS.index('SPLIT'),39:],shares[:n].T,atol=1.e-12,rtol=0.)
    maximum = 0.
    for j,number in enumerate(MODELS):
        plan = book.decision('independent',panel.active,shares[:,j],'tail')
        target = t.dense(c.orders(legs,plan))
        for fee,rate in book.COSTS:
            w = t.replay(target,fee,rate)
            if fee==10:
                net[:,j] = w.net
            for n in lengths:
                r = w.iloc[:n]
                metrics = book.metrics(r.assign(net_missing20=r.net))
                values = dict(gross=r.gross_ret.mean()*1.e4,trade=r.trading_cost.mean()*1.e4,borrow=r.borrow_cost.mean()*1.e4,
                              **{k:metrics[k] for k in ['bp','cagr','turn','dd','sharpe']})
                check = ref.loc[(number,n,fee)]
                assert check.pattern==np.packbits(flags[:n,j]).tobytes().hex()
                maximum = max(maximum,max(abs(v-check[k]) for k,v in values.items()))
    assert maximum<1.e-9 and np.isfinite(net).all() and not net[~panel.active].any()
    path = OUT/f'{phase}_members.parquet'
    q = pd.concat([clock,pd.DataFrame(net,index=clock.index,columns=[f'r{i}' for i in MODELS]),
                   pd.DataFrame(shares,index=clock.index,columns=[f'x{i}' for i in MODELS])],axis=1)
    save(path,q.rename_axis('date').reset_index())
    save(OUT/f'{phase}_members.json',dict(sha=sha(path),verified=len(rows),max_error=maximum))
    print('fixed-step accounts',phase,len(rows),maximum,flush=True)


def frames(phase):
    group = []
    for p in fixed.PHASES:
        path = OUT/f'{p}_members.parquet'
        assert sha(path)==read(OUT/f'{p}_members.json')['sha']
        group.append(pd.read_parquet(path).set_index('date'))
        if p==phase:
            break
    return pd.concat(group),sum(len(g) for g in group[:-1])


def design(phase,arms):
    panel,legs,_ = c.decode(phase)
    frame,start = frames(phase)
    assert panel.index.equals(frame.index[start:]) and panel.active.equals(frame.active.iloc[start:])
    net,x = [frame[[k+str(i) for i in MODELS]].to_numpy() for k in ('r','x')]
    accounts,details = [],[]
    for arm in arms:
        data = pool.allocate(frame,net,x,arm,start)
        cut = start+37
        prior = pool.allocate(frame.iloc[:cut],net[:cut],x[:cut],arm,start)
        pd.testing.assert_frame_equal(data.iloc[:len(prior)],prior,check_exact=True)
        share = data.set_index('date').long_target
        assert share.index.equals(panel.index[panel.active])
        a = book.decision(arm,panel.active,share.reindex(panel.index,fill_value=0.),'tail')
        accounts.append(a)
        details.append(data)
    return c.assemble(phase,panel,legs,accounts,details)


def diagnose(arms,frames,ledger):
    out = {}
    for k,z in frames['scenarios'].groupby('arm'):
        q = dict(active=len(z),funding_changed=int(z.redistributed.gt(1.e-12).sum()),
                 positions_changed=int(z.difference.abs().gt(1.e-12).sum()),
                 signed_switch=int(((z.long_target>.5)!=(z.equal>.5)).sum()),
                 delta_average=float(z.difference.abs().mean()),delta_max=float(z.difference.abs().max()),
                 effective_mean=float(z.effective.mean()),effective_min=float(z.effective.min()),
                 fallback=int(z.observations.eq(0).sum()))
        for f,_ in book.COSTS:
            m = ledger[ledger.fee.eq(f)].groupby('arm')[['gross_ret','net','trading_cost','borrow_cost','turnover']].mean()
            q[str(f)] = {b:(m.loc[k]-m.loc[b]).to_dict() for b in ('BASE','SPLIT','POOL39') if b in m.index}
        out[k] = q
    return out


if __name__=='__main__':
    stage = sys.argv[1]
    study = sys.modules[__name__]
    if stage=='publish':
        steps = dict(preflight=['ready.json'],shadow=['validation_members.json','validation_members.parquet'],
            plan=['validation_lock.json','validation_intents.parquet','validation_scenarios.parquet','validation_allocation.parquet'],
            validation=['validation.json','choice.json','validation_weekly.parquet','validation_intervals.parquet','validation_years.parquet'],
            conditional=['test_members.json','test_lock.json'],history=['test.json'],report=['summary.json'])
        needs = fixed.NEEDS+[read(c.audit.run(s)/'jobs.json')[-1]['id'] for s in
            ('sleeve_attribution','root_steps','root_pairs','root_kit','plain_guard')]
        modules = (c,c.audit,c.slim,trial,pool,pool.clock,matrix)
        publish(Path(__file__),sys.argv[2],inputs,steps,needs,deps=fixed.deps()+[Path(m.__file__) for m in modules],
                protocol=PROTOCOL)
    elif stage=='conditional':
        shadow('test')
        trial.plan('test',study)
    elif stage=='shadow':
        shadow('validation')
    else:
        trial.run(study)
