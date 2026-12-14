"""Recover the locked B0/P6 ensemble and its independent exchange-time shadow books."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

import adaptive_members as mix
import hybrid_portfolio as book
from hybrid_persistent import O,read,sha

SEEDS = (42,43,44,45,46)
EPOCHS = {42:[1,2,3],43:[5,6,7],44:[1,2,3],45:[2,3,4],46:[4,5,6]}
NAMES = [f'E{s}_{e}' for s in SEEDS for e in EPOCHS[s]]+[f'{p}{s}' for p in ('L','S') for s in SEEDS]
B0 = O/'linear_seed_ensemble_v1'


def source(phase,seed):
    if seed==42:
        root = O/'dataset_v2/standard_v1'
        name = 'research_B0_F0_s42_a1'
        return root/'scores'/name/f'{phase}.parquet',root/'selections'/name/'lock.json'
    root = O/'rolling_anchor_seeds_v1'/f'seed{seed}'/'B0'
    return root/'direct_scores'/f'{phase}.parquet',root/'direct_selection/lock.json'


def dependencies():
    identity = B0/'input_manifest.json'
    receipt = read(identity)
    files = [identity]
    for phase in ('validation','test'):
        ranks = book.frame_path(phase).with_name('ranks.parquet')
        files += book.locked(book.BENCH/'manifest.json',ranks,B0/'orders'/phase/'direct/L20.parquet')
        for s in SEEDS:
            p,l = source(phase,s)
            m = p.with_suffix('.json')
            for path in (p,m,l):
                assert receipt[str(path)]==sha(path),path
                files.append(path)
            meta,rule = read(m),read(l)
            assert rule['seed']==s and rule['long_epochs']==EPOCHS[s] and rule['validation_weeks']==153
            assert meta['stage']==phase and meta['scores_sha256']==sha(p)
            assert set(EPOCHS[s])<=set(map(int,meta['checkpoint_sha256']))
            for k in ('config_sha256','preprocessing_sha256'):
                assert meta[k]==rule[k]
            if phase=='test':
                assert meta['lock_sha256']==sha(l)
            else:
                assert rule['validation_scores_sha256']==sha(p)
    return list(dict.fromkeys(files))


def scores(phase,dates,names):
    index = pd.MultiIndex.from_product([dates,names],names=book.KEY)
    data = []
    for s in SEEDS:
        p,_ = source(phase,s)
        x = pd.read_parquet(p,filters=[('epoch','in',EPOCHS[s])])
        x['date'] = pd.to_datetime(x.date)
        x = x[x.date.isin(dates)]
        assert set(x.epoch)==set(EPOCHS[s]) and x.date.nunique()==len(dates)
        assert not x.duplicated(['date','symbol','epoch']).any()
        x['z'] = x.groupby(['epoch','date']).score.transform(lambda v:(v-v.mean())/(v.std(ddof=0)+1.e-12))
        z = x.pivot(index=book.KEY,columns='epoch',values='z').reindex(index=index,columns=EPOCHS[s])
        assert z.shape==(len(index),3)
        data.append(z.to_numpy().reshape(len(dates),len(names),3).transpose(0,2,1))
    z = np.stack(data,axis=1)
    finite = np.isfinite(z)
    assert np.all(finite==finite[:,0:1,0:1,:]) and finite[:,0,0].sum(1).min()>=20
    return z


@dataclass
class Slate:
    long: np.ndarray
    short: np.ndarray
    z: np.ndarray
    lr: np.ndarray
    sr: np.ndarray


def slates(phase,tape,r,active):
    z = scores(phase,tape.dates,tape.names)
    archive = pd.read_parquet(book.frame_path(phase).with_name('ranks.parquet'),
                              filters=[('side','=','short'),('long_n','=',0)])
    archive = {date:g.sort_values('symbol') for date,g in archive.groupby('date')}
    original = r.sort_values(['date','side','rank']).groupby(['date','side']).symbol.agg(tuple)
    result = []
    for i,d in enumerate(tape.dates):
        li = np.flatnonzero(np.isfinite(z[i,0,0]))
        x = z[i][:,:,li]
        ranks = mix.rank_descending(x.mean(1))
        l0 = li[np.argsort(ranks.sum(0),kind='stable')[:20]]
        assert tuple(tape.names[l0])==original[d,1],('long roster',d)
        if not active.iloc[i]:
            result.append(None)
            continue
        s = archive[d]
        si = tape.names.get_indexer(s.symbol)
        sr = s[[f'rank_{n}' for n in SEEDS]].to_numpy(dtype=int).T
        assert len(si)>=10 and np.all(si>=0) and tape.allowed[i,si].all()
        assert np.all(np.sort(sr,axis=1)==np.arange(len(si)))
        b0 = si[np.argsort(sr.sum(0),kind='stable')[:10]]
        assert tuple(tape.names[b0])==original[d,-1],('short roster',d)
        result.append(Slate(li,si,x,ranks,sr))
    return result


def shadow(tape,slates):
    picks = np.zeros((len(tape.dates),25,20),dtype=int)
    for i,q in enumerate(slates):
        if q is None:
            continue
        ranks = mix.rank_descending(q.z).reshape(15,len(q.long))
        picks[i,:20] = q.long[np.argsort(np.vstack([ranks,q.lr]),axis=1)[:,:20]]
        picks[i,20:,:10] = q.short[np.argsort(q.sr,axis=1)[:,:10]]
    valid = np.array([q is not None for q in slates])
    days = np.flatnonzero(valid)
    results = []
    for j in range(len(NAMES)):
        side = int(j>=20)
        n = 10 if side else 20
        target = np.zeros_like(tape.asset)
        target[days[:,None],side,picks[valid,j,:n]] = 1./n
        assert np.all(target[:,1,:][~tape.allowed]==0.)
        np.testing.assert_allclose(target.sum((1,2)),valid.astype(float),atol=1.e-12,rtol=0)
        daily = tape.replay(target,10,.0835)
        assert np.all(daily.net[~valid]==0.) and np.isfinite(daily.net).all() and daily.net.min()>-1.
        results.append(daily.net.to_numpy())
    return np.stack(results,axis=1)


def load(phase):
    r,active = book.roster(phase)
    t = book.Tape(pd.read_parquet(book.frame_path(phase)),active.index)
    calendar = mix.clock(t.raw,active)
    sets = slates(phase,t,r,active)
    return t,r,calendar,sets,shadow(t,sets)
