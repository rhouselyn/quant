"""Original BW T2 short heads and B0 tail weights on the six settled extension weeks."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import yaml

import hybrid_portfolio as book
if __name__=='__main__' and sys.argv[1]=='publish':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'outputs/p6_transfer_v1/a001'))
import p6_transfer_book as ranking
from hybrid_persistent import O, OUT, ROOT, SEEDS, cached, publish, read, save, sha

WEIGHTS = O/'t2_retrieve_v1/a001'
TAPE = O/'weekly_extension_v1/a001'
SNAP = TAPE/'snapshot'
P6 = O/'p6_reference_extension_v1/a002'
B0 = O/'b0_weight_extension_v1/a002'
REF = O/'b0_long_transfer_extension_v1/a001'
BATCH = O/'p6_transfer_v1/a001'
T2 = BATCH/'book_results/T2'
HEADS = BATCH/'book_inputs'
PREFIX = O/'sleeve_factorial_v1/a001'
DAYS = pd.date_range('2026-10-09','2026-11-20',freq='W-FRI')
KEY = ['date','symbol']
VALUES = ['score','mu_log','scale_log']
COLUMNS = KEY+['epoch','available']+VALUES
ARMS = ['BASE','TAIL','T2','TAIL_T2']
PROTOCOL = ROOT/'docs/research_20261213_tail_t2_extension_protocol.md'


def inputs():
    receipt = O/'t2_receipt_v1/a002/complete.json'
    assert read(receipt)['raw_weeks']==304 and read(receipt)['calendar_weeks']==297
    files = [receipt]
    for name,h in read(receipt)['files'].items():
        assert sha(WEIGHTS/name)==h
        files.append(WEIGHTS/name)
    files += [TAPE/'complete.json',BATCH/'delivery.json',BATCH/'book_results/complete.json']
    assert sha(SNAP/'manifest.json')==read(TAPE/'complete.json')['snapshot']
    files += book.locked(SNAP/'manifest.json',*(SNAP/k for k in ['weekly.parquet','market_features.csv','universe.csv']))
    assert sha(BATCH/'book_results/complete.json')==read(BATCH/'delivery.json')['portfolio']
    assert sha(T2/'complete.json')==read(BATCH/'book_results/complete.json')['arms']['T2']
    assert sha(HEADS/'complete.json')==read(T2/'complete.json')['inputs']
    files += book.locked(HEADS/'complete.json',HEADS/'rules.json',*(HEADS/f'head-{s}.pt' for s in SEEDS))
    files += book.locked(T2/'complete.json',T2/'history-rosters.parquet')
    files += book.locked(P6/'complete.json',P6/'signals.csv',P6/'orders.parquet')
    files += book.locked(B0/'complete.json',B0/'events.parquet')
    files += book.locked(REF/'complete.json',REF/'weeks.parquet')
    files += book.locked(PREFIX/'summary.json',PREFIX/'test_weekly.parquet',PREFIX/'test_allocation.parquet')
    assert sha(P6/'execution.parquet')==read(P6/'execution.json')['frame']
    files += [P6/'execution.json',P6/'execution.parquet']
    return files + book.sources('test')


def original(seed):
    root = WEIGHTS/f's{seed}'
    lock = read(root/'lock.json')
    f = pd.read_parquet(root/'history.parquet',columns=COLUMNS,filters=[('epoch','in',lock['short_epochs'])])
    f.date = pd.to_datetime(f.date)
    return f[f.date.isin(DAYS[:4])].reset_index(drop=True)


def scoring(n):
    from quant_mvp.financial_return import build_model
    from quant_mvp.hierarchy_data import arrays
    from quant_mvp.hierarchy_engine import predict
    torch.set_num_threads(4)
    data = None
    for seed in SEEDS:
        root = WEIGHTS/f's{seed}'
        lock = read(root/'lock.json')
        cfg = yaml.safe_load((root/'config.yaml').read_text(encoding='utf8'))
        assert lock['seed']==cfg['seed']==seed and cfg['p6_dec_arm']=='T2'
        assert not cfg.get('industry_ids_path') and cfg['feature_names']==read(HEADS/'rules.json')['features']
        cfg.update(cache_path=str(SNAP/'weekly.parquet'),market_path=str(SNAP/'market_features.csv'),
                   universe_path=str(SNAP/'universe.csv'),scores_only=True,
                   frozen_preprocessing=read(root/'preprocessing.json'))
        if data is None:
            data = arrays(cfg)
            template = cfg
            ix = pd.DatetimeIndex(data[6]).get_indexer(DAYS[:n])
            assert min(ix)>=0 and np.all(np.diff(ix)==1)
        else:
            for k in ('frozen_preprocessing','feature_names','lookback','train_end','context_lengths'):
                assert cfg.get(k)==template.get(k),k
        path = OUT/f's{seed}_{n}.parquet'
        def compute():
            model = build_model(cfg,data[8],data[9]).cpu().eval()
            parts = []
            for e in lock['short_epochs']:
                print('scoring',seed,e,n,flush=True)
                w = root/f'epoch_{e}.pt'
                assert sha(w)==lock['checkpoint_sha256'][str(e)]
                model.load_state_dict(torch.load(w,map_location='cpu',weights_only=True))
                f = predict(model,data,cfg,ix[0],ix[-1]+1,torch.device('cpu'))
                f.date = pd.to_datetime(f.date)
                parts.append(f.assign(epoch=e)[COLUMNS])
            return pd.concat(parts,ignore_index=True)
        got = cached(path,compute)
        assert len(got)==n*580*3
        x = got[got.date.isin(DAYS[:4])].set_index(KEY+['epoch']).sort_index()
        y = original(seed).set_index(KEY+['epoch']).sort_index()
        assert x.index.equals(y.index) and x.index.is_unique
        np.testing.assert_array_equal(x.available,y.available)
        diff = {}
        for col in VALUES:
            np.testing.assert_allclose(x[col],y[col],atol=2e-5,rtol=1e-4,equal_nan=True)
            diff[col] = float((x[col]-y[col]).abs().max())
        if n>4:
            prior = pd.read_parquet(OUT/f's{seed}_4.parquet').set_index(KEY+['epoch']).sort_index()
            np.testing.assert_allclose(x[VALUES],prior[VALUES],rtol=1e-4,atol=2e-5,equal_nan=True)
        save(OUT/f's{seed}_{n}.json',dict(error=diff,sha256=sha(path),epochs=lock['short_epochs']))
        print('accepted',seed,n,diff,flush=True)


def order_book(days,remote=False):
    cfg = read(HEADS/'rules.json')
    x = pd.read_parquet(P6/'execution.parquet',columns=KEY+['amount','short_ok'])
    f = pd.read_parquet(SNAP/'weekly.parquet',columns=KEY+cfg['features'],filters=[('date','in',list(days))])
    base = x[x.date.isin(days)].merge(f,on=KEY,validate='one_to_one').sort_values(KEY)
    assert len(base)==len(days)*580
    rank = {}
    for seed in SEEDS:
        path = OUT/f's{seed}_{len(days)}.parquet'
        if remote:
            scores = original(seed)
        else:
            assert sha(path)==read(path.with_suffix('.json'))['sha256']
            scores = pd.read_parquet(path)
        epochs = read(WEIGHTS/f's{seed}/lock.json')['short_epochs']
        mat = scores.pivot(index=KEY,columns='epoch',values='score').sort_index()
        mask = scores.pivot(index=KEY,columns='epoch',values='available').sort_index()
        assert np.isfinite(mat).equals(mask) and mask.eq(mask.iloc[:,0],axis=0).all().all()
        raw = pd.Series(np.mean(mat[epochs].to_numpy().T,axis=0),index=mat.index,dtype=float)
        z = raw.groupby(level=0).transform(lambda s:(s-s.mean())/(s.std(ddof=0)+1e-12))
        d = base.merge(z.rename('score'),on=KEY,validate='one_to_one')
        head = torch.load(HEADS/f'head-{seed}.pt',map_location='cpu',weights_only=True)['short']
        for date,g in d.groupby('date'):
            assert g.symbol.is_monotonic_increasing
            known = np.isfinite(g.score)
            amount = g.amount.where(known & g.amount.gt(0) & np.isfinite(g.amount))
            ok = amount.rank(pct=True).gt(.6) & g.short_ok
            _,ix = ranking.rank_one(-g.score.to_numpy(),g[cfg['features']].to_numpy(float),ok.to_numpy(),head,'short')
            names = pd.Index(g.symbol.to_numpy()[ix],name='symbol')
            rank.setdefault(date,[]).append(pd.Series(range(len(names)),index=names,name=str(seed)))
    orders = []
    for date,v in rank.items():
        frame = pd.concat(v,axis=1)
        assert len(v)==5 and frame.notna().all().all() and len(frame)>=10
        frame['total'] = frame.sum(axis=1)
        t = frame.reset_index().sort_values(['total','symbol']).head(10)
        orders.append(t.assign(date=date,position=range(1,11)))
    return pd.concat(orders,ignore_index=True)


def check_orders(f):
    ref = order_book(DAYS[:4],remote=True)
    got = f.loc[f.date.isin(DAYS[:4])].reset_index(drop=True)
    pd.testing.assert_frame_equal(got[['date','position','symbol']],ref[['date','position','symbol']])
    stored = old_shorts()
    assert list(got.loc[got.date==DAYS[0],'symbol'])==list(stored.loc[stored.date==DAYS[0],'symbol'])
    return int((got.total!=ref.total).sum())


def old_shorts():
    f = pd.read_parquet(T2/'history-rosters.parquet')
    return f[(f.control=='HYBRID')&(f.leg=='SHORT')&(f.side==-1)].sort_values(['date','rank'])


def preflight():
    scoring(4)
    swaps = check_orders(order_book(DAYS[:4]))
    save(OUT/'ready.json',dict(positions=40,changed_rank_sums=swaps))
    print('verified 4 date overlap',swaps,flush=True)


def score():
    scoring(7)
    save(OUT/'scores.json',{str(s):read(OUT/f's{s}_7.json') for s in SEEDS})


def plan():
    f = order_book(DAYS)
    changed = check_orders(f)
    save(OUT/'shorts.parquet',f)
    save(OUT/'lock.json',dict(orders=sha(OUT/'shorts.parquet'),changed_rank_sums=changed))
    print('locked',len(f),flush=True)

def replay(smoke=False):
    assert sha(OUT/'shorts.parquet')==read(OUT/'lock.json')['orders']
    old,active = book.roster('test')
    assert active.all()
    dates = active.index.append(DAYS[1:])
    a = pd.read_parquet(PREFIX/'test_allocation.parquet')
    signal = pd.read_csv(P6/'signals.csv',parse_dates=['date']).set_index('date').fixed_5
    assert signal.index.equals(DAYS) and signal.notna().all()
    prev = book.legacy(active.index,'test')
    assert (prev.iloc[-1]>0)==(signal.iloc[0]>0)
    sign = pd.concat([prev,signal.iloc[1:]]).gt(0)
    assert sign.index.equals(dates)
    wref = pd.read_parquet(PREFIX/'test_weekly.parquet')
    anchor = pd.read_parquet(REF/'weeks.parquet')
    ext = pd.read_parquet(P6/'execution.parquet')
    panel = pd.read_parquet(book.frame_path('test'),columns=ext.columns.tolist())
    tape = book.Tape(pd.concat([panel[panel.date<=DAYS[0]],ext[ext.date>DAYS[0]]],ignore_index=True),dates)
    missing = tape.raw.label_available_at.isna()
    assert tape.raw.loc[missing,['long_r','short_r']].isna().all().all()
    assert (tape.raw.label_available_at.dropna()<pd.Timestamp('2026-12-01',tz='Asia/Shanghai')).all()
    add = pd.read_parquet(B0/'events.parquet',columns=KEY+['arm','desired'])
    long = add.pivot(index=KEY,columns='arm',values='desired').reset_index().rename(columns={'B0':'equal','TAIL40':'tail'})
    long['side'] = 1
    fields = KEY+['side','equal','tail']
    long = long[fields].sort_values(KEY).rename_axis(None,axis='columns')
    prior = old[old.side.eq(1)].sort_values(KEY)
    pd.testing.assert_frame_equal(long[long.date<=DAYS[0]].reset_index(drop=True),
                                  prior[fields].reset_index(drop=True),check_dtype=False,rtol=0,atol=1e-12)
    existing = old[old.side.eq(-1)][fields]
    current = pd.read_parquet(P6/'orders.parquet')
    current = current[current.side=='short']
    new = pd.read_parquet(OUT/'shorts.parquet')
    def combine(old_frame,new_frame):
        return pd.concat([old_frame[KEY],new_frame.loc[new_frame.date>DAYS[0],KEY]],
                         ignore_index=True).assign(side=-1,equal=.1,tail=.1)
    short = [combine(existing,current),combine(old_shorts(),new)]
    results,checks = [],{}
    for i,arm in enumerate(ARMS):
        d = book.decision(arm,pd.Series(True,index=dates),sign,'tail' if i%2 else 'equal')
        pd.testing.assert_frame_equal(a.loc[a.arm.eq(arm),d.columns].reset_index(drop=True),
                                      d.iloc[:295].reset_index(drop=True),check_exact=True)
        r = pd.concat([long,short[i//2]],ignore_index=True).sort_values(KEY)
        assert len(r)==301*30 and r.groupby('date').size().eq(30).all()
        intent = book.orders(r,d)
        target = tape.dense(intent)
        if smoke:
            np.testing.assert_allclose(target.sum((1,2)),1,rtol=0,atol=1e-12)
            continue
        for fee,rate in book.COSTS:
            w = tape.replay(target,fee,rate)
            checks[f'{arm}_{fee}'] = book.assert_same(w.iloc[:295],wref[wref.arm.eq(arm)&wref.fee.eq(fee)])
            if i<2:
                alias = ['BASE','LONG_WEIGHTS'][i]
                checks[f'{arm}_301_{fee}'] = book.assert_same(w,anchor[anchor.arm.eq(alias)&anchor.fee.eq(fee)])
            stress = tape.replay(target,fee,rate,penalty=.2)
            results.append(w.assign(arm=arm,fee=fee,net_missing20=stress.net.to_numpy(),
                                    long_target=d.long_target.to_numpy(),short_target=d.short_target.to_numpy()))
        print('replayed',arm,flush=True)
    if smoke:
        return
    save(OUT/'checks.json',checks)
    save(OUT/'weekly.parquet',pd.concat(results,ignore_index=True))


def report():
    w = pd.read_parquet(OUT/'weekly.parquet')
    rows = book.compare(w)
    added = w[w.date>DAYS[0]]
    six = []
    for (arm,fee),g in added.groupby(['arm','fee']):
        assert len(g)==6
        six.append(dict(arm=arm,fee=int(fee),compound=float((1+g.net).prod()-1),
                        bp=float(g.net.mean()*10000),turnover=float(g.turnover.mean())))
    data = {(r['arm'],r['fee']):r['compound'] for r in six}
    passed = all(data['TAIL_T2',fee]>max(data['BASE',fee],data['TAIL',fee]) for fee,_ in book.COSTS)
    save(OUT/'summary.json',dict(metrics=rows,added6=six,passed=passed,
         files={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.parquet','.json')
                and p.name not in ('summary.json','jobs.json','manifest.json')}))
    print('added six weeks',six,'check',passed,flush=True)


PREVIOUS = O/'tail_t2_extension_v1/a001'


def restored_inputs():
    assert read(PREVIOUS/'lock.json')['orders']==sha(PREVIOUS/'shorts.parquet')
    files = inputs()
    hashes = read(PREVIOUS/'manifest.json')['files']
    assert all(sha(p)==hashes[str(p)] for p in files)
    return files + [PREVIOUS/n for n in ('shorts.parquet','lock.json','scores.json','ready.json','manifest.json','jobs.json')]


def restore():
    import shutil
    for n in ('shorts.parquet','lock.json','scores.json'):
        tmp = OUT/(n+'.part')
        shutil.copyfile(PREVIOUS/n,tmp)
        assert sha(tmp)==sha(PREVIOUS/n)
        tmp.replace(OUT/n)
    replay(smoke=True)
    save(OUT/'ready.json',dict(supersedes='tail_t2_extension_a001_replay',
        overlap=read(PREVIOUS/'ready.json'),receipt=sha(PREVIOUS/'manifest.json')))
    print('original scores, orders and all 301-week targets verified',flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish' and sys.argv[2]=='a002':
        publish(Path(__file__),'a002',restored_inputs,
            dict(restore=['ready.json','shorts.parquet','lock.json','scores.json'],
                 replay=['weekly.parquet','checks.json'],report=['summary.json']),
            ['tail_t2_extension_a001_plan','b0_long_transfer_extension_a001_replay'],
            deps=[Path(book.__file__),Path(ranking.__file__),PROTOCOL,ROOT/'docs/research_20261213_tail_t2_recovery.md'],
            protocol=ROOT/'docs/research_20261213_tail_t2_replay_recovery.md')
    elif stage=='publish':
        publish(Path(__file__),sys.argv[2],inputs,
                dict(preflight=['ready.json']+[f's{s}_4.parquet' for s in SEEDS],
                     score=['scores.json']+[f's{s}_7.parquet' for s in SEEDS],
                     plan=['shorts.parquet','lock.json'],replay=['weekly.parquet','checks.json'],
                     report=['summary.json']),
                ['t2_receipt_a002_verify','sleeve_factorial_a001_report','b0_long_transfer_extension_a001_replay',
                 'b0_weight_extension_a002_replay','p6_reference_extension_a002_replay','weekly_extension_a001_verify'],
                deps=[Path(book.__file__),Path(ranking.__file__),ROOT/'docs/research_20261213_tail_t2_recovery.md'],package=True,protocol=PROTOCOL)
    else:
        {'restore':restore,'preflight':preflight,'score':score,'plan':plan,'replay':replay,'report':report}[stage]()
