"""Keep the 39 matched restarts paired *within* each date before resampling market weeks."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import continuation_account as audit
import family_bands as bands
from hybrid_persistent import OUT, ROOT, read, save, sha, publish

book,fixed = audit.book,audit.fixed
PAIR,OLD = (audit.run(k) for k in ('root_pairs','bce_retrain_null'))
PROTOCOL = ROOT/'docs/research_20261214_paired_dates_protocol.md'
GROUPS = ('fresh','paired')
LOSSES = ('BCE','ROOT')
SLOTS = ('selected','last')
LENGTH = (4,8,13)
WINDOWS = dict(validation=(153,),test=(295,255))
N = 39


def inputs():
    files = fixed.inputs()
    names = ['frozen.json']
    for phase in fixed.PHASES:
        files += book.sources(phase)
        names += [f'{phase}_{k}.parquet' for k in (*SLOTS,'scores')]
    files += audit.signed('root_pairs',names)
    files += audit.signed('bce_retrain_null',[p+'_signals.parquet' for p in fixed.PHASES])
    for tag,modules in [('root_pairs',(book,)),('family_review',(bands,bands.risk,bands.risk.pairs))]:
        stage = audit.run(tag)
        for m in modules:
            p = stage/'source'/Path(m.__file__).name
            assert sha(Path(m.__file__))==sha(p)==read(stage/'manifest.json')['files'][str(p)]
            files.append(p)
    return files+[ROOT/f'docs/research_20261214_{k}_results.md' for k in
                  ('root_pairs','bce_retrain_null','family_review','walk_head')]+[ROOT/'tests/test_paired_dates.py']


def signals(phase,active):
    h = read(PAIR/'frozen.json')[phase]
    assert h['dates']==active.index[active].strftime('%Y-%m-%d').tolist()
    assert h['sha']==sha(PAIR/f'{phase}_scores.parquet')
    rows = {'BCE':pd.read_parquet(OLD/f'{phase}_signals.parquet').rename(columns={'group':'family','logits':'signals'}),
            'ROOT':pd.read_parquet(PAIR/f'{phase}_scores.parquet')}
    output = {}
    for loss,x in rows.items():
        for slot in SLOTS:
            for group in GROUPS:
                y = x.loc[x.slot.eq(slot)&x.family.eq(group)].sort_values('init')
                assert y.init.tolist()==list(range(1,N+1))
                z = np.stack([np.fromstring(s,sep=',') for s in y.signals])
                assert z.shape==(N,int(active.sum())) and np.isfinite(z).all()
                np.testing.assert_array_equal((z<=0.).sum(1),y.short)
                vote = np.zeros((N,len(active)),bool)
                vote[:,active.to_numpy()] = z>0.
                output[loss,slot,group] = vote
    return output


def contrasts(matrix):
    delta = {}
    for slot in SLOTS:
        true = {}
        for loss in LOSSES:
            a,b = [matrix[loss,slot,group] for group in GROUPS]
            assert a.shape==b.shape and a.shape[0]==N and np.isfinite(a).all() and np.isfinite(b).all()
            delta[loss+'_'+slot] = a-b
            true[loss] = a
        delta['sub_'+slot] = true['ROOT']-true['BCE']
    for loss in LOSSES:
        a,b = [matrix[loss,k,'fresh'] for k in SLOTS]
        delta['pick_'+loss] = a-b
    assert len(delta)==8
    return pd.DataFrame({name:d.mean(axis=0)*10000. for name,d in delta.items()})


def replay(phase):
    roster,active = book.roster(phase)
    signals_by_group = signals(phase,active)
    t = book.Tape(pd.read_parquet(book.frame_path(phase)),active.index)
    def raw(q):
        return t.dense(book.orders(roster,book.decision('diagnostic',active,q)))
    side = [raw(0.),raw(1.)]
    source = {slot:pd.read_parquet(PAIR/f'{phase}_{slot}.parquet').set_index(
                          ['family','fee','weeks','init'],verify_integrity=True).sort_index() for slot in SLOTS}
    by_vote = {}
    weekly = []
    diagnostic = []
    for fee,rate in book.COSTS:
        matrix = {}
        for (loss,slot,group),votes in signals_by_group.items():
            values = []
            for i,s in enumerate(votes,1):
                fingerprint = (fee,np.packbits(s).tobytes())
                if fingerprint not in by_vote:
                    intent = np.where(s[:,None,None],side[1],side[0])
                    if i==1:
                        np.testing.assert_array_equal(intent,raw(s))
                    ledger = t.replay(intent,fee,rate)
                    assert pd.DatetimeIndex(ledger.date).equals(active.index)
                    np.testing.assert_allclose(ledger.net,ledger.gross_ret-ledger.trading_cost-ledger.borrow_cost,
                                               rtol=0.,atol=1.e-12)
                    by_vote[fingerprint] = ledger.net.to_numpy()
                values.append(by_vote[fingerprint])
            v = np.stack(values)
            for n in WINDOWS[phase]:
                ref = source[slot].loc[(group,fee,n),('old' if loss=='BCE' else 'new')+'_bp']
                assert ref.index.tolist()==list(range(1,N+1))
                np.testing.assert_allclose(v[:,:n].mean(1)*1.e4,ref,rtol=0.,atol=1.e-9)
                diagnostic.append(dict(loss=loss,slot=slot,group=group,fee=fee,weeks=n,
                          worst=float(np.max(np.abs(v[:,:n].mean(1)*1.e4-ref))),
                          weekly=float(v[:,:n].mean()*1.e4),median=float(ref.median())))
            matrix[loss,slot,group] = v
        x = contrasts(matrix)
        x['date'] = active.index
        x['fee'] = fee
        weekly.append(x)
        print(phase,fee,len(by_vote),'ledger keys',flush=True)
    for k,frames in [('weekly',pd.concat(weekly,ignore_index=True)),('reconciliation',pd.DataFrame(diagnostic))]:
        save(OUT/f'{phase}_{k}.parquet',frames)
    seal = [f'{phase}_{k}.parquet' for k in ('weekly','reconciliation')]
    save(OUT/f'{phase}.json',dict(files={p:sha(OUT/p) for p in seal},keys=len(by_vote)))


def paired_bands(frame,n,length):
    parts = [x.iloc[:n].drop(columns='fee').set_index('date',verify_integrity=True)
             for _,x in frame.groupby('fee',sort=True)]
    assert len(parts)==2 and parts[0].index.equals(parts[1].index)
    day = parts[0].index
    assert len(day)==n and day.is_monotonic_increasing
    block = bands.risk.pairs.blocks(n,length)
    assert block.shape==(5000,n)
    draws,stats = [],[]
    for (fee,_),q in zip(book.COSTS,parts,strict=True):
        for k,d in q.items():
            v = d.to_numpy(dtype=float)
            assert np.isfinite(v).all()
            draws.append(v[block].mean(1))
            excl = [v[day.year!=y].mean() for y in sorted(set(day.year))]
            stats.append(dict(fee=fee,key=k,weeks=n,length=length,point=v.mean(),trim10=np.sort(v)[:-10].mean(),
                              worst_year=min(excl),best_year=max(excl),changed=int((np.abs(v)>1.e-9).sum())))
    table = pd.DataFrame(stats)
    assert len(table)==16
    lim = bands.limits(table.point,draws,np.ones(len(table),bool))
    # Zero observed variation means no information on off-support events.
    # Retain those columns with zero bootstrap radius, but flag them separately.
    for k in ('lower','upper'):
        lim.loc[lim.constant,'all_'+k] = table.point[lim.constant]
    return pd.concat([table,lim[['point_lower','point_upper','sd','constant','all_c','all_lower','all_upper']]],axis=1)


def assemble():
    frames = []
    for phase,windows in WINDOWS.items():
        assert all(sha(OUT/n)==h for n,h in read(OUT/f'{phase}.json')['files'].items())
        q = pd.read_parquet(OUT/f'{phase}_weekly.parquet')
        assert len(q)==windows[0]*2 and sorted(q.fee.unique())==[10,30]
        for n in windows:
            for size in LENGTH:
                frames.append(paired_bands(q,n,size))
    return pd.concat(frames,ignore_index=True)


def verdict(frame):
    checks = {}
    for k,g in frame.groupby('key'):
        assert len(g)==18 and not g.duplicated(['weeks','fee','length']).any()
        valid = ~g.constant
        inside = (g.all_lower>=-1.)&(g.all_upper<=1.)&valid
        lead = (g.all_lower>0.)&valid
        robust = lead&(g.trim10>0.)&(g.worst_year>0.)
        checks[k] = dict(constant=int((~valid).sum()),positive=int(lead.sum()),equivalent=int(inside.sum()),
                     noninferior=int(((g.all_lower>=-1.)&valid).sum()),supported=int(robust.sum()),
                     passed=bool((inside if k.startswith('sub_') else robust).all()))
    return checks


def preflight():
    paths = inputs()
    for phase in fixed.PHASES:
        _,live = book.roster(phase)
        q = signals(phase,live)
        assert len(q)==8
        d = contrasts({k:v.astype(float) for k,v in q.items()})
        assert len(d)==len(live)
    for n in (153,295,255):
        for length in LENGTH:
            ids = bands.risk.pairs.blocks(n,length)
            assert int(ids.min())==0 and int(ids.max())==n-1
            np.testing.assert_array_equal((ids[:,:length]-ids[:,0:1])%n,np.tile(np.arange(length),(5000,1)))
    save(OUT/'ready.json',dict(inputs=len(paths),windows=WINDOWS,columns=16,lengths=LENGTH))


def report():
    frame = assemble()
    pd.testing.assert_frame_equal(frame,pd.read_parquet(OUT/'bands.parquet'),check_exact=True)
    result = verdict(frame)
    assert len(frame)==144 and len(result)==8
    save(OUT/'summary.json',dict(results=result,files=fixed.stamp()))
    print('gates',{k:v['passed'] for k,v in result.items()},flush=True)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        jobs = dict(preflight=['ready.json'])
        for p in WINDOWS:
            jobs[p] = [f'{p}.json',f'{p}_weekly.parquet',f'{p}_reconciliation.parquet']
        jobs.update(calculate=['bands.parquet'],report=['summary.json'])
        needs = fixed.NEEDS+[read(audit.run(k)/'jobs.json')[-1]['id'] for k in
                             ('root_pairs','bce_retrain_null','family_review','walk_head')]
        publish(Path(__file__),sys.argv[2],inputs,jobs,needs,protocol=PROTOCOL,
                deps=fixed.deps()+[Path(m.__file__) for m in (bands,audit)])
    elif cmd in WINDOWS:
        replay(cmd)
    elif cmd=='calculate':
        save(OUT/'bands.parquet',assemble())
    else:
        dict(preflight=preflight,report=report)[cmd]()
