"""Lock every passing disagreement-based guard using only settled shadow returns."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import run_jack_lock as prior
import run_range_vote as rule
from hybrid_persistent import O,OUT,ROOT,publish,read,save,sha

PROTOCOL = ROOT/'docs/research_20261214_range_lock_protocol.md'
FIRST = O/'range_vote_v1/a001'
MATURE = O/'candidate_extension_v1/a001'
SEALED = OUT/'sealed'
policy,c = rule.policy,rule.c
audit,book = c.audit,c.book
earlier,kit,t = prior.earlier,prior.kit,prior.t
ARMS = list(rule.RULES)
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)


def inputs():
    paths = kit.inputs()+c.inputs()+audit.signed('range_vote',['test_intents.parquet','test_scenarios.parquet',
                                                              'test_lock.json'])
    paths += audit.signed('root_steps',['validation_members.parquet','test_members.parquet',
                                         *[f'fit_{s}.json' for s in policy.SEEDS]])
    paths += audit.signed('candidate_extension',['execution.parquet','execution.json'])
    paths += audit.signed('q1_december',data=True)
    assert audit.run('q1_december')==t.SNAP and audit.run('candidate_extension')==MATURE
    ref = read(FIRST/'summary.json')
    assert ref['improved']==ref['selected']==ARMS and not ref['dynamic'] and not ref['increment']
    steps = read(rule.SOURCE/'summary.json')['files']
    for s in policy.SEEDS:
        for j in range(1,101):
            for ext in ('pt','json'):
                f = rule.SOURCE/'steps'/f'{s}_{j:03d}.{ext}'
                assert sha(f)==steps[str(f.relative_to(rule.SOURCE))]
                paths.append(f)
    for tag,dest,key in [('plain_lock',prior.PLAIN,'targets.parquet'),('dual_lock',prior.EXTRA,'extension.json')]:
        paths += audit.signed(tag,['locked.json'])
        lock = read(dest/'summary.json')
        f = dest/'sealed'/key
        assert lock['before_label'] and sha(f)==lock['components'][str(f.relative_to(dest))]
        paths.append(f)
    for tag,mods in [('range_vote',(rule,policy,policy.clocks,c,c.slim)),('jack_lock',(prior,kit,earlier))]:
        d = audit.run(tag)
        manifest = read(d/'manifest.json')['files']
        for m in mods:
            f = d/'source'/Path(m.__file__).name
            assert sha(f)==manifest[str(f)]==sha(Path(m.__file__))
            paths.append(f)
    return paths+[ROOT/f'docs/research_20261214_{k}_results.md' for k in
                  ('root_steps','range_vote','candidate_extension','plain_lock','dual_lock','jack_lock')]


def preflight():
    assert earlier.now()<earlier.READY
    inputs()
    save(OUT/'ready.json',dict(arms=ARMS,market=sha(MATURE/'execution.parquet'),
            archive=sha(rule.SOURCE/'summary.json'),parent=sha(FIRST/'summary.json')))


def matrix(frame,name):
    a = np.array([json.loads(s) for s in frame[name]])
    assert a.shape==(len(frame),300) and np.isfinite(a).all()
    return a


def observations():
    panel,roster,_ = c.decode('test')
    full = list(prior.extension())
    assert [x['market']['date'] for x in full]==t.WINDOW[1:].strftime('%Y-%m-%d').tolist()
    situations = []
    old = c.reference('test','scenarios').set_index('date')
    assert old.index.equals(panel.index) and panel.active.all()
    for date,r in old.iterrows():
        situations.append((date,bool(r.main_long),r.pulse,r.depth,r.score))
    legs,extra = [],[]
    models = c.slim.weights(kit.SOURCE/'weights')
    for x in full:
        day,values = c.slim.inspect(x)
        date = pd.Timestamp(day)
        assert values is not None
        m,shock = x['market'],x['shock']
        up,down,_,_ = c.slim.baskets(m)
        for side,b in [(1,up),(-1,down)]:
            legs.extend((date,name,side,w) for name,w in sorted(b.items()))
        s = c.slim.step(x,models)
        a = s['decision']
        protect = s['facts']['protect']
        situations.append((date,a['main_long'],protect['PULSE'],protect['DEPTH'],a['score']))
        def take(left,right,sign):
            return c.slim.guards(shock[left],shock[right],(m['trend']+.12*7/365.)*sign)['protect']['SPLIT']
        extra.append((date,True,1.-take('long','short',1),take('short','long',-1)))
    ext = pd.DataFrame(extra,columns=['date','active','up','down']).set_index('date')
    panel = pd.concat([panel[ext.columns],ext])
    roster = pd.concat([roster,pd.DataFrame(legs,columns=['date','symbol','side','unit'])],ignore_index=True)
    assert panel.index.is_unique and panel.index.is_monotonic_increasing and len(panel)==304
    np.testing.assert_allclose(roster.groupby(['date','side']).unit.sum(),1.,atol=1.e-12,rtol=0.)
    setup = pd.DataFrame(situations,columns=['date','main','pulse','depth','score']).set_index('date')
    assert setup.index.equals(panel.index)
    return panel,roster,setup,full


def shadow():
    assert earlier.now()<earlier.READY
    panel,roster,setup,full = observations()
    prior_data = pd.read_parquet(rule.SOURCE/'test_members.parquet').set_index('date')
    assert prior_data.index.equals(panel.index[:295])
    blocks = []
    pick = []
    for j,s in enumerate(policy.SEEDS):
        spec = read(rule.SOURCE/f'fit_{s}.json')
        x = np.array([case['features'][f'x{s}'] for case in full],dtype=np.float32)
        blocks.append(policy.predictions(rule.SOURCE/'steps',spec,x))
        pick.append(100*j+spec['checked'][1]-1)
    scores = np.vstack([matrix(prior_data,'scores'),np.column_stack(blocks)])
    main = scores[:,pick].mean(1)
    assert pick==[99,113,280] and scores.shape==(304,300)
    np.testing.assert_array_equal(main>0,setup.main)
    np.testing.assert_allclose(main,setup.score,atol=2.e-5,rtol=0.)
    end = 302
    tape = book.Tape(pd.read_parquet(MATURE/'execution.parquet'),panel.index[:end])
    clock = policy.clocks.clock(tape.raw,panel.active.iloc[:end])
    for key in ('decision','ready','active'):
        assert clock[key].iloc[:295].equals(prior_data[key])
    assert clock.ready.max()==pd.Timestamp('2026-12-07 18:00',tz='Asia/Shanghai')
    def dense(side):
        subset = panel.iloc[:end]
        allocation = book.decision(side,subset.active,subset[side],'tail')
        return tape.dense(c.orders(roster[roster.date.le(t.CUT)],allocation))
    up,down = dense('up'),dense('down')
    net = np.empty((end,300))
    previous = {}
    for j,signal in enumerate(scores[:end].T>0):
        key = signal.tobytes()
        if key not in previous:
            targets = np.where(signal[:,None,None],up,down)
            previous[key] = tape.replay(targets,*book.COSTS[0]).net.to_numpy()
        net[:,j] = previous[key]
    error = float(np.max(np.abs(net[:295]-matrix(prior_data,'shadow'))))
    assert error<1.e-12 and np.isfinite(net).all()
    tmp = OUT/'shadows.tmp'
    with tmp.open('wb') as f:
        np.savez(f,scores=scores,net=net)
    tmp.replace(OUT/'shadows.npz')
    save(OUT/'clock.parquet',clock.rename_axis('date').reset_index())
    save(OUT/'check.json',dict(paths=len(previous),error=error,primary=float(np.abs(main-setup.score).max()),
                       inputs=sha(OUT/'shadows.npz'),clock=sha(OUT/'clock.parquet')))
    print('verified 88500 mature shadow returns',len(previous),'distinct paths',error,flush=True)


def known_rows(ready,valid,when,window):
    """Only rows with an actual observation of settlement can be considered."""
    ids = np.flatnonzero((ready<when)&valid)
    if window=='FLAT':
        return ids[:0]
    if window=='M1':
        end = when.normalize().replace(day=1)
        start = end-pd.DateOffset(months=1)
        return ids[(ready[ids]>=start)&(ready[ids]<end)]
    if window not in ('W1','W4','W5'):
        raise ValueError('unknown decision clock')
    width = int(window[1:])
    return ids[-width:] if len(ids)>=width else ids[:0]


def generate():
    assert earlier.now()<earlier.READY
    proof = read(OUT/'check.json')
    assert sha(OUT/'shadows.npz')==proof['inputs'] and sha(OUT/'clock.parquet')==proof['clock']
    panel,roster,setup,_ = observations()
    data = pd.read_parquet(t.SNAP/'snapshot/labels.parquet',columns=['date','decision_at'])
    when = data.drop_duplicates().set_index('date',verify_integrity=True).decision_at.loc[panel.index]
    verified = pd.read_parquet(OUT/'clock.parquet').set_index('date')
    assert when.iloc[:302].equals(verified.decision)
    validation = pd.read_parquet(rule.SOURCE/'validation_members.parquet').set_index('date')
    known = pd.concat([validation[verified.columns],verified])
    assert known.index.is_monotonic_increasing and known.index.is_unique and known.ready.is_monotonic_increasing
    with np.load(OUT/'shadows.npz',allow_pickle=False) as bag:
        net = np.vstack([matrix(validation,'shadow'),bag['net']])
        scores = bag['scores']
    ready = pd.DatetimeIndex(known.ready)
    valid = known.active.to_numpy()
    assert len(known)==len(net)==455
    assert [ready[ready<u].max().strftime('%Y-%m-%d') for u in when.iloc[-2:]]==['2026-11-30','2026-12-07']
    old = pd.read_parquet(FIRST/'test_scenarios.parquet').set_index(['arm','date'],verify_integrity=True)
    frames = []
    qerror = 0.
    direction = setup.main.to_numpy(bool)
    for k,window in rule.RULES.items():
        shares = []
        reference = policy.clocks.windows(known,window) if window!='FLAT' else [()] * len(known)
        for i,(day,u) in enumerate(when.items()):
            ix = known_rows(ready,valid,u,window)
            if i<302:
                np.testing.assert_array_equal(ix,reference[i+len(validation)])
            assert (ready[ix]<u).all() and (known.index[ix]<day).all()
            masked = net.copy()
            masked[ready>=u] = np.nan
            w = policy.weights(masked,ix)
            np.testing.assert_array_equal(w,policy.weights(net,ix))
            q = float(w[(scores[i]>0)!=direction[i]].sum())
            if i<295:
                ref = old.loc[(k,day)]
                assert int(ref.n)==len(ix) and ref.decision==u
                assert bool(ref.main_long)==bool(direction[i])
                qerror = max(qerror,abs(float(ref.fraction)-q))
            h = rule.blend(setup.pulse.iloc[i],setup.depth.iloc[i],q)
            shares.append(1.-h if direction[i] else h)
        frames.append(c.orders(roster,book.decision(k,panel.active,shares,'tail')))
    assert qerror<1.e-12
    frame = t.pack(pd.concat(frames,ignore_index=True))
    base = c.choice(panel,'SPLIT',setup.main)
    ref = pd.read_parquet(prior.PLAIN/'sealed/targets.parquet',filters=[('arm','=','SPLIT')])
    test = pd.read_parquet(FIRST/'test_intents.parquet',filters=[('arm','in',ARMS)])
    checks = dict(shadow=proof['error'],fraction=qerror,split=t.compare(c.orders(roster,base),ref),
                  prefix=t.compare(frame[frame.date.le(t.WINDOW[0])],test))
    digests = earlier.verify_orders(frame,dict(arms=ARMS))
    SEALED.mkdir(exist_ok=True)
    f = SEALED/'targets.parquet'
    save(f,frame)
    created = earlier.now()
    assert created<earlier.READY
    save(OUT/'locked.json',dict(targets=digests,created=created.isoformat(),before_open=bool(created<earlier.OPEN),
              before_label=True,days=304,checks=checks,components={str(f.relative_to(OUT)):sha(f)}))
    print('sealed five accounts before label',created.isoformat(),checks,flush=True)


def report():
    h = read(OUT/'locked.json')
    assert all(sha(OUT/k)==v for k,v in h['components'].items())
    data = pd.read_parquet(SEALED/'targets.parquet')
    stamp = pd.Timestamp(h['created'])
    assert stamp<=earlier.now() and stamp<earlier.READY and (stamp<earlier.OPEN)==h['before_open']
    assert earlier.verify_orders(data,dict(arms=ARMS))==h['targets']
    proof = read(OUT/'check.json')
    assert sha(OUT/'shadows.npz')==proof['inputs'] and sha(OUT/'clock.parquet')==proof['clock']
    assert max(h['checks'].values())<1.e-12
    files = {k:sha(OUT/k) for k in ['ready.json','locked.json','check.json','clock.parquet','shadows.npz']}
    save(OUT/'summary.json',dict(**h,shadow=proof,files={**h['components'],**files}))
    print('all five paths reconciled',flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        assert earlier.now()<earlier.READY
        mods = (*t.MODULES,earlier.h,t,earlier,kit,audit,prior,prior.jack,c.slim,rule,policy,
                policy.clocks,policy.trainer,rule.matched_objectives)
        deps = t.fixed.deps()+rule.gate.DEPS+[Path(m.__file__) for m in mods]
        steps = dict(preflight=['ready.json'],shadow=['check.json','shadows.npz','clock.parquet'],
                     generate=['locked.json','sealed/targets.parquet'],report=['summary.json'])
        publish(Path(__file__),sys.argv[2],inputs,steps,['range_vote_a001_report','root_steps_a002_report',
             'candidate_extension_a001_report','q1_december_a001_verify','jack_lock_a001_report',
             'dual_lock_a001_report','plain_lock_a001_report'],deps=deps,protocol=PROTOCOL)
    else:
        dict(preflight=preflight,shadow=shadow,generate=generate,report=report)[stage]()
