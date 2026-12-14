"""Reconstruct the old direction input from raw historical bars, never from future returns."""
import hashlib
import sys
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import torch
import yaml

import historical_inputs as h
import legacy_direction as old
import hybrid_portfolio as book
from hybrid_persistent import O,ROOT,OUT,read,sha,save,publish,cached

PROTOCOL = ROOT/'docs/research_20261214_source_replay_protocol.md'
ARCH = ROOT/'docs/evidence'
DEC = O/'december_book_v1/a002'
ZIP = DEC/'source/q1_383992e210b828909f4a.zip'
LIB = DEC/'old/builder/src'
PANEL = ROOT/'data/sw_580_observed_features_2000_fri_path30'
RAW = ROOT/'data/sw_file_20/raw_ak2000'
QUARTER = ROOT/'data/margin_eligibility'
TRANSFER = ARCH/'20261214_bce_transfer'
TIMING = ARCH/'20261214_bce_timing'
WEEKS = pd.date_range('2000-01-07','2026-10-09',freq='W-FRI')
END = WEEKS[-1]
COLS = h.BARS+h.FEATURES+['observed']
MARKS = h.KEY+COLS
SEEDS = old.MEMBERS
CUT = 939


def run(s):
    return O/('abl2000_base' if s==42 else f'abl2000_base_s{s}')


def config(s):
    q = yaml.safe_load((run(s)/'config.yaml').read_text(encoding='utf8'))
    assert q['seed']==s and q['feature_names']==h.FEATURES and q['train_end']==CUT
    assert q['n_stocks']==580 and q['lookback']==40 and q['min_history_weeks']==32
    assert q['market_features']==6 and not q.get('daily_n_days') and not q.get('market_history')
    return q


def cache(s):
    return O/'directional_2018'/('features.npz' if s==42 else f'features_s{s}.npz')


def uni():
    u = pd.read_csv(PANEL/'universe.csv').set_index('symbol').sort_index()
    assert len(u)==580 and u.index.is_unique
    return u


def inputs():
    dependencies = [ZIP,*(PANEL/v for v in ('universe.csv','weekly.parquet','market_features.csv')),
                    *(RAW/(n+'.parquet') for n in uni().index),*sorted(QUARTER.glob('*Q*.json'))]
    for s in SEEDS:
        dependencies.extend([run(s)/'config.yaml',run(s)/'best.pt',cache(s)])
    files = book.locked(DEC/'manifest.json',*dependencies)+old.inputs()
    assert sha(DEC/'manifest.json')==sha(ARCH/'20261213_december_book/manifest.json')
    with zipfile.ZipFile(ZIP) as z:
        for p in sorted((LIB/'quant_mvp').rglob('*.py')):
            assert sha(p)==hashlib.sha256(z.read(p.relative_to(LIB.parent).as_posix())).hexdigest()
            files.append(p)
    for parent,names in [(TRANSFER,['baskets.csv']),(TIMING,['validation_signals.csv','test_signals.csv']),
                         (ARCH/'20261213_december_book',['manifest.json'])]:
        hashes = read(parent/'archive.json')
        files.append(parent/'archive.json')
        for name in ['receipts.json','summary.json',*names]:
            assert sha(parent/name)==hashes[name]
            files.append(parent/name)
    for phase in ('validation','test'):
        files+=book.sources(phase)
    failure = ARCH/'20261214_source_replay_recovery/a001.json'
    assert sha(failure)=='dc3d32b411b41fab0e61395ced7de0bb00e04b5e34db22f5d4e1e38de9cb7bc0'
    return files+[ROOT/'docs/research_20261214_source_replay_recovery.md',failure]


def dates():
    active = pd.concat([book.roster(p)[1] for p in ('validation','test')])
    assert len(active)==448 and active.sum()==435 and active.index.is_unique and active.index.max()==END
    assert active.index.is_monotonic_increasing and (WEEKS.get_indexer(active.index)>=0).all()
    return active


def stats(actual,ref,absolute=1.e-8,relative=1.e-8):
    assert actual.shape==ref.shape
    bad = ~np.isclose(actual,ref,rtol=relative,atol=absolute,equal_nan=True)
    finite = np.isfinite(actual)&np.isfinite(ref)
    return dict(errors=int(bad.sum()),max_abs=float(np.max(abs(actual[finite]-ref[finite]),initial=0.)),
                finite=int(finite.sum()),missing=int((~finite).sum()))


def daily(symbol):
    d = pd.read_parquet(RAW/f'{symbol}.parquet',columns=['date','symbol']+h.BARS,filters=[('date','<=',END)])
    assert d.symbol.eq(symbol).all() and d.date.le(END).all()
    return d


def eligibility(day):
    prior = day-pd.offsets.QuarterEnd(1)
    q = str(prior.to_period('Q'))
    p = QUARTER/f'{q}.json'
    if not p.exists():
        assert q=='2017Q4'
        return set(),dict(quarter=q,delta=0,latest=None,known=True)
    value = read(p)
    live,alt = set(value['rz']),set(value['rq'])
    stamps = [pd.to_datetime(value['meta'][k],format='%Y%m%d') for k in ('sse_date','szse_date')]
    return live,dict(quarter=q,delta=len(live^alt),latest=str(max(stamps).date()),known=max(stamps)<day)


def preflight():
    files = inputs()
    for s in SEEDS:
        config(s)
    d = dates()
    a = []
    for date,active in d.items():
        pool,r = eligibility(date)
        assert bool(pool)==active
        a.append(dict(date=date,pool=len(pool),active=bool(active),**r))
    save(OUT/'eligibility.parquet',pd.DataFrame(a))
    tested = 0
    for sym in uni().index[::80]:
        x = daily(sym)
        full = h.one(x,WEEKS)
        for day in ('2018-04-06','2020-12-25','2024-02-09','2026-05-22'):
            t = pd.Timestamp(day)
            cal = WEEKS[WEEKS<=t]
            altered = x.copy()
            altered.loc[altered.date>t,h.BARS] = 0.
            prior = h.one(altered,cal)
            pd.testing.assert_frame_equal(prior,full.loc[:t],check_exact=True)
            tested+=1
    save(OUT/'ready.json',dict(input_files=len(files),cases=tested,days=len(d),active=int(d.sum()),
                               eligibility=sha(OUT/'eligibility.parquet')))
    print('checked raw prefixes',tested,flush=True)


def reconstruct():
    cache_dir = OUT/'raw_check'
    cache_dir.mkdir(exist_ok=True)
    names = uni().index
    hashes = {}
    for i in range(0,len(names),20):
        p = cache_dir/f'g{i:03d}.parquet'
        def make():
            return pd.concat([h.one(daily(name),WEEKS).assign(symbol=name).reset_index()[MARKS]
                              for name in names[i:i+20]],ignore_index=True)
        buf = cached(p,make)
        assert len(buf)==20*len(WEEKS) and buf.symbol.unique().tolist()==names[i:i+20].tolist()
        hashes[p.name] = sha(p)
        print('built through',i+20,'stocks',flush=True)
    save(OUT/'bars.json',hashes)


def tensor(panel,m):
    raw = panel[h.FEATURES].to_numpy().reshape(len(WEEKS),580,30)
    obs = panel.observed.to_numpy(bool).reshape(len(WEEKS),580)
    return h.normalize(raw,obs,m[h.MARKET].to_numpy(),CUT)


def compressed(p,**kw):
    tmp = p.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**kw)
    tmp.replace(p)


def features():
    q = read(OUT/'bars.json')
    assert len(q)==29
    def read_one(name):
        f = OUT/'raw_check'/name
        assert sha(f)==q[name]
        return pd.read_parquet(f)
    calculated = pd.concat([read_one(n) for n in sorted(q)],ignore_index=True)
    frame = calculated.set_index(h.KEY).sort_index()
    del calculated
    days = pd.DatetimeIndex(frame.index.get_level_values(0).unique())
    assert WEEKS.equals(days) and frame.index.equals(pd.MultiIndex.from_product([WEEKS,uni().index]))
    market = h.market(frame.close.unstack('symbol'),frame.amount.unstack('symbol'))
    # No objective or label may enter the reference comparison, either.
    ref = pd.read_parquet(PANEL/'weekly.parquet',columns=MARKS,filters=[('date','<=',END)]).set_index(h.KEY).sort_index()
    assert frame.index.equals(ref.index) and frame.observed.equals(ref.observed)
    old_market = pd.read_csv(PANEL/'market_features.csv',parse_dates=['date']).set_index('date').loc[WEEKS]
    stock = {k:stats(frame[k].to_numpy(),ref[k].to_numpy()) for k in h.BARS+h.FEATURES}
    market_checks = {k:stats(market[k].to_numpy(),old_market[k].to_numpy()) for k in h.MARKET}
    x,m,a = tensor(frame,market)
    u,v,b = tensor(ref,old_market)
    assert np.array_equal(a,b)
    normal = {'stock':stats(x,u,1.e-5,0.),'market':stats(m,v,1.e-5,0.)}
    # Remove all observations after different checkpoints and run the time transforms again.
    for n in (1010,1096,1280):
        daily = frame.loc[:WEEKS[n-1]]
        partial = h.market(daily.close.unstack('symbol'),daily.amount.unstack('symbol'))
        pd.testing.assert_frame_equal(partial,market.iloc[:n],check_exact=True)
        xx,mm,aa = h.normalize(daily[h.FEATURES].to_numpy().reshape(n,580,30),
                              daily.observed.to_numpy(bool).reshape(n,580),partial.to_numpy(),CUT)
        for orig,new in ((x,xx),(m,mm),(a,aa)):
            np.testing.assert_array_equal(orig[:n],new)
    dest = OUT/'encoded_input.npz'
    compressed(dest,stock=x,market=m,available=a)
    save(OUT/'features.json',dict(stock=stock,market=market_checks,normal=normal,records=len(frame),
         observed=int(frame.observed.sum()),weeks=len(WEEKS),cut=str(WEEKS[CUT-1].date()),array=sha(dest)))
    print('verified bars, features, market, and scores-only calendar',len(frame),flush=True)


def encode(seed):
    sys.path.insert(0,str(LIB))
    from quant_mvp.hierarchy import HierarchicalRanker
    import quant_mvp.hierarchy as code
    assert Path(code.__file__).resolve()==(LIB/'quant_mvp/hierarchy.py').resolve()
    torch.set_num_threads(4)
    d = dates()
    indices = WEEKS.get_indexer(d.index)
    assert len(indices)==448 and indices[0]==CUT and (np.diff(indices)>0).all()
    assert WEEKS[indices].equals(d.index) and WEEKS[CUT-1]==pd.Timestamp('2017-12-29')
    src = OUT/'encoded_input.npz'
    assert sha(src)==read(OUT/'features.json')['array']
    with np.load(src,allow_pickle=False) as data:
        X,M,visible = (data[n] for n in ['stock','market','available'])
    cfg = config(seed)
    model = HierarchicalRanker(cfg,uni().industry_id.to_numpy(np.int64)).cpu().eval()
    model.load_state_dict(torch.load(run(seed)/'best.pt',map_location='cpu',weights_only=True))
    root = OUT/f'seed{seed}'
    root.mkdir(exist_ok=True)
    paths,records = {},[]
    with torch.inference_mode():
        for start in range(0,len(indices),16):
            f = root/f'b{start:03d}.npz'
            stamp = f.with_suffix('.sha256')
            subset = indices[start:start+16]
            def forward(block):
                x = np.stack([X[i-39:i+1].transpose(1,0,2) for i in block])
                _,v,s,_ = model(torch.from_numpy(x),None,torch.from_numpy(M[block]),torch.from_numpy(visible[block]))
                return v.numpy(),s.numpy()
            if not stamp.exists():
                chunks = [forward(subset[j:j+4]) for j in range(0,len(subset),4)]
                compressed(f,index=subset,z=np.concatenate([a for a,_ in chunks]),score=np.concatenate([b for _,b in chunks]))
                save(stamp,sha(f))
            assert read(stamp)==sha(f)
            paths[f.name] = sha(f)
            with np.load(f,allow_pickle=False) as outputs:
                np.testing.assert_array_equal(outputs['index'],subset)
                if start==0:
                    for label,q in zip(('z','score'),forward(subset[:4]),strict=True):
                        np.testing.assert_allclose(outputs[label][:4],q,rtol=0.,atol=0.,equal_nan=True)
                records.append((outputs['score'],outputs['z']))
            print('cpu scoring',seed,start+len(subset),flush=True)
    props = dict(checkpoint=sha(run(seed)/'best.pt'),files=paths)
    with np.load(cache(seed),allow_pickle=False) as ref:
        take = pd.DatetimeIndex(ref['dates']).get_indexer(d.index)
        assert min(take)>=0 and ref['symbols'].tolist()==uni().index.tolist()
        ok = visible[indices]
        assert np.array_equal(ok,ref['available'][take])
        for name,j in (('score',0),('z',1)):
            actual = np.concatenate([item[j] for item in records])
            prior = ref[name][take]
            assert np.isfinite(actual[ok]).all()
            props[name] = stats(actual[ok],prior[ok],2.e-5,1.e-4)
    save(OUT/f's{seed}.json',props)


def rank():
    table = read(OUT/'features.json')
    assert table['array']==sha(OUT/'encoded_input.npz')
    d = dates()
    symbols = uni().index.to_numpy(str)
    with np.load(OUT/'encoded_input.npz',allow_pickle=False) as raw:
        mask = raw['available'][WEEKS.get_indexer(d.index)]
    scores,reference = [],[]
    for s in SEEDS:
        store = OUT/f'seed{s}'
        idx,values = [],[]
        for name,hash_ in read(OUT/f's{s}.json')['files'].items():
            assert sha(store/name)==hash_
            with np.load(store/name,allow_pickle=False) as f:
                idx.extend(f['index'].tolist())
                values.append(f['score'])
        np.testing.assert_array_equal(WEEKS[idx],d.index)
        scores.append(h.ranks(np.concatenate(values),mask))
        with np.load(cache(s),allow_pickle=False) as ref:
            i = pd.DatetimeIndex(ref['dates']).get_indexer(d.index)
            reference.append(h.ranks(ref['score'][i],mask))
    calc,source = np.mean(scores,axis=0),np.mean(reference,axis=0)
    positions,original,days,rows = [],[],[],[]
    symbol_index = pd.Index(symbols)
    rosters = pd.read_csv(TRANSFER/'baskets.csv',parse_dates=['date']).set_index('date')
    assert rosters.index.equals(d.index[d])
    for j,(day,active) in enumerate(d.items()):
        pool,_ = eligibility(day)
        a = h.choose(calc[j],mask[j],symbols,pool)
        b = h.choose(source[j],mask[j],symbols,pool)
        if not active:
            assert not a and not b
            continue
        wanted = rosters.loc[day]
        frozen = (wanted.longs+'|'+wanted.shorts).split('|')
        assert len(a)==len(b)==len(frozen)==50
        ref = symbol_index.get_indexer(frozen).tolist()
        assert min(ref)>=0
        rows.append(dict(date=day,cached_exact=b==ref,exact=a==ref,
                     members=set(a[:40])==set(ref[:40]) and set(a[40:])==set(ref[40:]),
                     reordered=sum(u!=v for u,v in zip(a,ref,strict=True)),
                     max_rank_gap=float(abs(calc[j,mask[j]]-source[j,mask[j]]).max()),
                     current='|'.join(symbols[a]),prior='|'.join(frozen)))
        positions.append(a)
        original.append(ref)
        days.append(j)
    comp = pd.DataFrame(rows)
    assert len(days)==435 and pd.DatetimeIndex(d.index[days]).equals(rosters.index)
    token_info = {}
    for s in SEEDS:
        arrays = []
        for name in read(OUT/f's{s}.json')['files']:
            with np.load(OUT/f'seed{s}'/name,allow_pickle=False) as f:
                arrays.append(f['z'])
        embeddings = np.concatenate(arrays)[days]
        def build(which):
            x = embeddings[np.arange(len(days))[:,None],np.asarray(which)]
            side = np.broadcast_to(np.r_[np.ones(40),-np.ones(10)][None,:,None],(len(days),50,1))
            return torch.from_numpy(np.concatenate([x,side],axis=2).astype(np.float32))
        x,anchored = build(positions),build(original)
        reference = torch.cat([old.vectors(p,rosters.index[rosters.index.year<=2020] if p=='validation'
                                   else rosters.index[rosters.index.year>2020],s) for p in ('validation','test')])
        token_info[s] = dict(raw=stats(x.numpy(),reference.numpy(),2.e-5,1.e-4),
                             original=stats(anchored.numpy(),reference.numpy(),2.e-5,1.e-4))
        comp[f'head{s}'] = old.forward(x,s)
        comp[f'fixed{s}'] = old.forward(anchored,s)
        del arrays,embeddings
    ref = pd.concat([pd.read_csv(TIMING/f'{p}_signals.csv',parse_dates=['date']) for p in ('validation','test')])
    np.testing.assert_array_equal(ref.date,comp.date)
    for s in SEEDS:
        comp[f'prior{s}'] = ref[f'z{s}'].to_numpy()
    comp['old'] = ref.reference.to_numpy()
    comp['fresh'] = comp[[f'head{s}' for s in SEEDS]].mean(1)
    comp['anchored'] = comp[[f'fixed{s}' for s in SEEDS]].mean(1)
    comp['same'] = comp.fresh.gt(0.)==comp.old.gt(0.)
    comp['same_anchor'] = comp.anchored.gt(0.)==comp.old.gt(0.)
    save(OUT/'directions.parquet',comp)
    save(OUT/'ranking.json',dict(tokens=token_info,file=sha(OUT/'directions.parquet')))


def report():
    ranking = read(OUT/'ranking.json')
    assert ranking['file']==sha(OUT/'directions.parquet')
    lock = read(OUT/'ready.json')
    assert lock['eligibility']==sha(OUT/'eligibility.parquet')
    el = pd.read_parquet(OUT/'eligibility.parquet')
    t = pd.read_parquet(OUT/'directions.parquet')
    inputs_ = read(OUT/'features.json')
    enc = {str(s):read(OUT/f's{s}.json') for s in SEEDS}
    errors = {k:sum(v['errors'] for v in inputs_[k].values()) for k in ['stock','market','normal']}
    errors.update(encoding=sum(v[k]['errors'] for v in enc.values() for k in ('score','z')),
            tokens=sum(v['raw']['errors'] for v in ranking['tokens'].values()),
            snapshots=int((~el.known).sum()),cached_order=int((~t.cached_exact).sum()),
            reordered=int((~t.exact).sum()),changed_members=int((~t.members).sum()),flips=int((~t.same).sum()))
    heads = {k:stats(t[k].to_numpy(),t[r].to_numpy(),2.e-5,1.e-4) for k,r in
              [('fresh','old'),('anchored','old'),*[(f'head{s}',f'prior{s}') for s in SEEDS]]}
    errors['outputs'] = sum(z['errors'] for k,z in heads.items() if k!='anchored')
    quarters = el.drop_duplicates('quarter')
    assert len(t)==435 and len(el)==448
    files = {p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.suffix in ('.parquet','.json','.npz')
                                  and p.stem not in ('manifest','jobs','summary')}
    save(OUT/'summary.json',dict(complete=not any(errors.values()),errors=errors,features=inputs_,heads=heads,
         encoders=enc,days=len(t),cash=len(el)-len(t),quarters=int(quarters.pool.gt(0).sum()),
         unequal=int(quarters.delta.ne(0).sum()),same_anchor=int(t.same_anchor.sum()),files=files))
    print('identity checks',errors,flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        jobs = dict(preflight=['ready.json','eligibility.parquet'],raw=['bars.json'],
                    features=['encoded_input.npz','features.json'])
        jobs.update({f'encode_{s}':[f's{s}.json'] for s in SEEDS})
        jobs.update(rank=['directions.parquet','ranking.json'],report=['summary.json'])
        publish(Path(__file__),sys.argv[2],inputs,jobs,['december_book_a002_report','bce_timing_a001_report',
                'bce_transfer_a001_report'],deps=[Path(m.__file__) for m in (book,old,h)],protocol=PROTOCOL)
    elif stage.startswith('encode_'):
        encode(int(stage.split('_')[1]))
    else:
        dict(preflight=preflight,raw=reconstruct,features=features,rank=rank,report=report)[stage]()
