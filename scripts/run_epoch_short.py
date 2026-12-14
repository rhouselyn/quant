"""Two layers of strictly lagged P6 allocation, preserving the ROOT direction and B0 long leg."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import epoch_ballot as vote
import leg_trial as legs
from hybrid_persistent import ROOT, O, OUT, publish, read, save, sha

clock, policy = vote.clock, vote.policy
audit, book, fixed, c = legs.audit, legs.book, legs.fixed, legs.c
PROTOCOL = ROOT/'docs/research_20261214_epoch_short_protocol.md'
PARENTS = {f'PE{layer}_{w}':'PLAIN6' for layer in ('H','E') for w in clock.WINDOWS}
REG = ROOT/'docs/evidence/20261123_combination_baseline/manifest.json'
SPEC = O/'p6_muon_seeds_v1/specs.json'
LITE = audit.run('lite_guard')
REFS = dict(**c.REFS,PLAIN6=LITE)
SEEDS = policy.SEEDS


def registry():
    info = {r['seed']:r for r in read(REG)['stock_members']}
    entries = {r['seed']:r for r in read(SPEC) if r['arm']=='P6_MUON_SQRELU'}
    assert set(info)==set(entries)==set(SEEDS)
    q = {}
    for s in SEEDS:
        row,w = info[s],entries[s]
        assert ROOT/row['selection']==Path(w['lock']) and ROOT/row['run']==Path(w['run'])
        q[s] = dict(epochs=row['short_epochs'],head=ROOT/row['linear_heads'],lock=Path(w['lock']),
                    files={p:Path(w[p+'_scores']) for p in fixed.PHASES})
    return q


def inputs():
    files = legs.sources()
    files += audit.signed('member_rotation')+audit.signed('member_tilt')
    files += audit.signed('lite_guard',[f'{p}_{n}.parquet' for p in fixed.PHASES for n in
                                   ('intents','scenarios','allocation','weekly')])
    for p in fixed.PHASES:
        files += book.locked(book.BENCH/'manifest.json',book.frame_path(p).with_name('ranks.parquet'))
    files += [ROOT/'docs/research_20261214_epoch_short_recovery.md',ROOT/'docs/evidence/20261214_epoch_short_recovery/a001.json']
    files += [REG,SPEC,ROOT/'tests/test_epoch_short.py',ROOT/'docs/research_20261214_member_rotation_results.md',
              ROOT/'docs/research_20261214_lite_guard_results.md',ROOT/'docs/research_20261214_member_tilt_results.md']
    ref = read(REG)['files']
    for s,r in registry().items():
        lock,head = r['lock'],r['head']
        proof = head.parent/'validation_lock.json'
        assert sha(head)==read(proof)['heads_sha256']
        for f in (lock,head,proof):
            assert sha(f)==ref[str(f.relative_to(ROOT))]
            files.append(f)
        assert read(lock)['seed']==s and read(lock)['short_epochs']==r['epochs'] and len(set(r['epochs']))==3
        for phase,p in r['files'].items():
            meta = p.with_suffix('.json')
            q = read(meta)
            assert q['stage']==phase and q['scores_sha256']==sha(p)
            if phase=='validation':
                assert sha(p)==read(lock)['validation_scores_sha256']
            else:
                assert sha(lock)==q['lock_sha256']
            files.extend([p,meta])
    old = audit.run('member_rotation')/'source'/'adaptive_members.py'
    assert sha(old)==sha(Path(clock.__file__))==read(audit.run('member_rotation')/'manifest.json')['files'][str(old)]
    return list(dict.fromkeys([old,*files]))


def matrices(phase,tape,active):
    ix = tape.dates[active.to_numpy()]
    ix0 = pd.MultiIndex.from_product([ix,tape.names],names=book.KEY)
    heads,cols = {},[]
    for s,row in registry().items():
        heads[s] = torch.load(row['head'],weights_only=True,map_location='cpu')['short']
        scores = pd.read_parquet(row['files'][phase],columns=book.KEY+['score','epoch','available'],
                  filters=[('epoch','in',row['epochs'])])
        scores['date'] = pd.to_datetime(scores.date)
        q = scores[scores.date.isin(ix)]
        assert np.array_equal(q.available,np.isfinite(q.score))
        z = q.pivot(index=book.KEY,columns='epoch',values='score').sort_index()
        assert z.index.equals(ix0) and set(z)==set(row['epochs'])
        cols.append(z[row['epochs']].to_numpy(dtype=float).reshape(len(ix),580,3).transpose(0,2,1))
    return heads,np.stack(cols,axis=1)


def recover(phase,panel):
    original,live = book.roster(phase)
    assert live.equals(panel.active)
    source = book.frame_path(phase)
    tape = book.Tape(pd.read_parquet(source),panel.index)
    times = clock.clock(tape.raw,live)
    heads,groups = matrices(phase,tape,live)
    ranks = pd.read_parquet(source.with_name('ranks.parquet'),filters=[('side','=','short'),('long_n','=',0)])
    archive = {d:g.sort_values('symbol') for d,g in ranks.groupby('date')}
    selected = original[original.side.eq(-1)].sort_values(['date','rank']).groupby('date').symbol.agg(tuple)
    values = tape.raw[policy.h.FEATURES].to_numpy().reshape(len(panel),580,30)
    amount = tape.raw.amount.to_numpy().reshape(len(panel),580)
    verified,books = [],{}
    for j,i in enumerate(np.flatnonzero(live)):
        d = tape.dates[i]
        raw = groups[j]
        p = vote.Pool(raw,amount[i],tape.allowed[i],values[i],heads)
        a,r,n = policy.rank(raw,'P6',tape.names.to_numpy(),amount[i],tape.allowed[i],values[i],heads)
        for expected,actual in zip((a,r,n),(p.ids,p.static,p.original),strict=True):
            np.testing.assert_array_equal(actual,expected)
        y = archive[d]
        np.testing.assert_array_equal(tape.names.get_indexer(y.symbol),a)
        old = y[[f'rank_{s}' for s in SEEDS]].to_numpy(dtype=int).T
        differences = int((r!=old).sum())
        assert tuple(tape.names[n])==selected[d],('static P6 list changed',d)
        books[i] = p
        verified.append(dict(date=d,ranks=int(r.size),different=differences,selected=len(n),eligible=len(a)))
    return tape,times,books,pd.DataFrame(verified)


def shadow(tape,pools):
    idx = np.array(list(pools))
    raw = np.stack([p.shadows() for p in pools.values()])
    assert raw.shape==(len(idx),20,10)
    assert np.min(np.diff(np.sort(raw,axis=-1),axis=-1))>0
    assert tape.allowed[idx[:,None,None],raw].all()
    columns = []
    for j in range(20):
        target = np.zeros_like(tape.asset)
        target[idx[:,None],1,raw[:,j]] = .1
        np.testing.assert_allclose(target.sum((1,2))[idx],1.,rtol=0,atol=1.e-12)
        q = tape.replay(target,10,.0835)
        assert np.isfinite(q.net).all() and q.net.min()>-1.
        columns.append(q.net.to_numpy())
    return np.stack(columns,axis=1)


def reference(phase,kind):
    return pd.read_parquet(LITE/f'{phase}_{kind}.parquet',filters=[('arm','=','PLAIN6')])


def observations(panel,roster,tape,books,side):
    data = {}
    for i,pool in books.items():
        day = tape.dates[i]
        y = roster[(roster.date==day)&(roster.side==1)]
        names,moves,last = legs.price_moves(day)
        assert last==pd.Timestamp(panel.at[day,'through']) and names.equals(tape.names)
        loss = legs.losses(y,names,moves,1)
        up = bool(side.at[day,'main_long'])
        trend = float(panel.at[day,'trend'])
        baseline = legs.hedge(up,trend,loss,moves[:,pool.original].mean(1))
        assert abs(baseline-side.at[day,'hedge'])<1.e-12
        data[i] = (up,trend,loss,moves,baseline)
    return data


def schedule(k,net,tape,times,pools,obs):
    mode,key = k.split('_')
    plan = vote.schedule(net,times,key,mode=='PEH')
    rows,weights = [],[]
    for i,pool in pools.items():
        d = tape.dates[i]
        up,trend,loss,moves,prior = obs[i]
        known,ew,sw = plan[i]
        current = pool.pick(pool.fit(ew),sw)
        if not len(known):
            np.testing.assert_array_equal(pool.original,current)
        h = legs.hedge(up,trend,loss,moves[:,current].mean(1))
        after = len(set(current)-set(pool.original))
        if after==0:
            assert abs(h-prior)<1.e-12
        rows.append(dict(arm=k,date=d,main_long=up,hedge=h,original=prior,long_target=1.-h if up else h,
                    different=after,known=len(known),ready=None if not len(known) else times.ready.iloc[known[-1]].isoformat(),
                    input_dates=','.join(str(tape.dates[j].date()) for j in known),decision=times.decision.iloc[i].isoformat(),
                    epoch=json.dumps(ew.tolist()),seed=json.dumps(sw.tolist())))
        weights.append(pd.DataFrame(dict(date=d,symbol=tape.names[current],side=-1,unit=.1)))
    return pd.DataFrame(rows).set_index('date'),pd.concat(weights,ignore_index=True)


def design(phase,arms):
    panel,roster,_ = c.decode(phase)
    side = reference(phase,'scenarios').set_index('date',verify_integrity=True)
    tape,times,pools,check = recover(phase,panel)
    assert side.index.equals(panel.index[panel.active])
    obs = observations(panel,roster,tape,pools,side)
    net = shadow(tape,pools)
    static = reference(phase,'allocation')
    old = reference(phase,'intents')
    targets = pd.concat([pd.DataFrame(dict(date=tape.dates[i],symbol=tape.names[p.original],side=-1,unit=.1))
                         for i,p in pools.items()],ignore_index=True)
    longs = roster.loc[roster.side.eq(1)]
    original = c.orders(pd.concat([longs,targets],ignore_index=True),static)
    np.testing.assert_allclose(tape.dense(original),tape.dense(old),rtol=0,atol=1.e-12)
    alloc,orders = [c.reference(phase,'allocation'),static],[c.reference(phase,'intents'),old]
    frames = []
    for k in arms:
        plan,short = schedule(k,net,tape,times,pools,obs)
        avg = plan.hedge.groupby(plan.main_long).transform('mean')
        level = avg.where(~plan.main_long,1.-avg)
        actual = plan.long_target.reindex(panel.index,fill_value=0.)
        other = level.reindex(panel.index,fill_value=0.)
        np.testing.assert_allclose(actual.groupby(plan.main_long).sum(),other.groupby(plan.main_long).sum(),rtol=0,atol=1.e-12)
        updated = pd.concat([longs,short],ignore_index=True)
        for name,v in ((k,actual),('MATCH_'+k,other)):
            a = book.decision(name,panel.active,v,'tail')
            alloc.append(a)
            orders.append(c.orders(updated,a))
        frames.append(plan.reset_index())
        print('choices',phase,k,len(plan),int(plan.different.gt(0).sum()),flush=True)
    names = [f's{s}_e{e}' for s,m in registry().items() for e in m['epochs']]+[f's{s}' for s in SEEDS]
    accounts = pd.DataFrame(net,index=tape.dates,columns=names)
    accounts = times.join(accounts).rename_axis('date').reset_index()
    return dict(allocation=pd.concat(alloc,ignore_index=True),intents=pd.concat(orders,ignore_index=True),
                scenarios=pd.concat(frames,ignore_index=True),p6_audit=check,shadows=accounts)



class Trial(legs.LegTrial):
    def choose(self,q):
        return [k for k in super().choose(q) if q[k]['gates']['increment']]


def skill(rows,acct):
    inside = []
    for r in rows.itertuples():
        if r.known==0:
            continue
        v = acct.loc[r.date].to_numpy(float)
        one = v[:15].reshape(5,3)
        group = v[15:]
        ew,sw = clock.normalize(json.loads(r.epoch)),clock.normalize(json.loads(r.seed))
        diff = one*ew
        epoch = (diff.sum(1)-one.mean(1)).mean()
        seed = sw@group-group.mean()
        joint = sw@diff.sum(1)-one.mean()
        inside.append((epoch,seed,joint))
    arr = np.asarray(inside)
    return dict(n=len(arr),epoch_bp=float(arr[:,0].mean()*1.e4),seed_bp=float(arr[:,1].mean()*1.e4),
                combined_bp=float(arr[:,2].mean()*1.e4),wins=int((arr[:,2]>1.e-12).sum()),
                losses=int((arr[:,2]<-1.e-12).sum()))


def summarize(q):
    q['changes'] = {}
    for phase in (fixed.PHASES if q['selected'] else ('validation',)):
        frames = pd.read_parquet(OUT/f'{phase}_scenarios.parquet')
        archive = pd.read_parquet(OUT/f'{phase}_shadows.parquet').set_index('date')
        accounts = archive[[k for k in archive if k.startswith('s')]]
        assert accounts.shape[1]==20
        verify = pd.read_parquet(OUT/f'{phase}_p6_audit.parquet')
        changes = {}
        for k,g in frames.groupby('arm',sort=False):
            assert g.date.is_unique and len(g)==len(verify)
            changes[k] = dict(active=len(g),decisions=int(g.known.gt(0).sum()),
                           changed=int(g.different.gt(0).sum()),names=int(g.different.sum()),
                           traded_change=int((g.different.gt(0)&g.long_target.lt(1.-1.e-12)).sum()),
                           guard=int(((g.hedge-g.original).abs()>1.e-12).sum()),skill=skill(g,accounts))
        q['changes'][phase] = dict(ranks=int(verify.ranks.sum()),differences=int(verify.different.sum()),arms=changes)


def preflight():
    paths = inputs()
    np.testing.assert_allclose(clock.normalize(vote.tickets([1.,2.,3.])),[1./4.,1./3.,5./12.])
    np.testing.assert_allclose(clock.normalize(vote.tickets(np.ones(5))),.2)
    panel = c.decode('validation')[0]
    _,_,_,check = recover('validation',panel)
    views = {s:r['epochs'] for s,r in registry().items()}
    save(OUT/'ready.json',dict(inputs=len(paths),windows=clock.WINDOWS,primary='PEH_W5',epochs=views,
                             dates=len(check),ranks=int(check.ranks.sum()),diff=int(check.different.sum())))
    print('original validation recovered',len(check),int(check.different.sum()),flush=True)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        stages = dict(preflight=['ready.json'],**legs.trial.stages())
        stages['plan_validation'] += ['validation_shadows.parquet','validation_p6_audit.parquet']
        needs = fixed.NEEDS+[read(audit.run(k)/'jobs.json')[-1]['id'] for k in
                              ('root_kit','plain_guard','lite_guard','day_root','member_rotation','member_tilt')]
        publish(Path(__file__),sys.argv[2],inputs,stages,needs,protocol=PROTOCOL,
                deps=legs.trial.deps()+[Path(m.__file__) for m in (legs,vote,clock,policy,policy.h)])
    elif cmd=='preflight':
        preflight()
    else:
        Trial(PARENTS,design,REFS,('validation_shadows.parquet','validation_p6_audit.parquet')).run(cmd,summarize)
