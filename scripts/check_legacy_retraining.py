"""Offline verification of the 278 old-head fits, independent of the study trainer and P&L vectorizer."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import hybrid_portfolio as book

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT/'docs/evidence/20261214_bce_retrain_null'
CONTROL = ROOT/'docs/evidence/20261214_bce_timing'
DATA = ROOT/'outputs/bce_old_roster_vectors_v1'
SLOTS = ('selected','initial','early','last')


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def checked(directory,name):
    file = directory/name
    assert digest(file)==load(directory/'archive.json')[name], file
    return file


def signature(y):
    return hashlib.sha256(np.asarray(y,dtype=np.float32).tobytes()).hexdigest()


def make_hashes():
    dates = pd.DatetimeIndex(load(DATA/'dates.json')['train'])
    with np.load(DATA/'old_s42_data.npz',allow_pickle=False) as f:
        y,vy = f['aug_y']>0,f['vy']>0
    df = pd.read_csv(DATA/'common_baskets.csv',parse_dates=['date'])
    missing = pd.read_csv(DATA/'missing_returns.csv',parse_dates=['date'])
    invalid = set(zip(missing.date,missing.variant))
    bundles = {d:{} for d in dates}
    for j,row in enumerate(df[df.phase.isin(['train','augmentation'])].itertuples()):
        if (row.date,row.variant) not in invalid:
            bundles[row.date][row.variant] = y[j]
    groups,weights,raw = {},[],[]
    for i,(date,d) in enumerate(bundles.items()):
        variants = sorted(v for v in d if v>=0)
        groups.setdefault((date.year,sum(2**v for v in variants)),[]).append(i)
        weights.extend([.95 if variants else 1.]+[.05/len(variants) for _ in variants])
        raw.append([d[-1]]+[d[v] for v in variants])
    assert len(invalid)==74 and len(weights)==1107 and len(raw)==473
    ref = pd.read_parquet(ROOT/'outputs/old_longshort_bce_loss_v1/report/signals.parquet',columns=['split','date'])
    target = pd.DatetimeIndex(load(DATA/'dates.json')['validation'])
    val = pd.DatetimeIndex(ref[ref.split.eq('val')].date)
    mask = np.flatnonzero(val.isin(target)).astype(np.int64)
    assert val[mask].equals(target)
    output = []
    for k in range(200):
        rng = np.random.default_rng(2026121400+k)
        move = np.arange(473)
        if k:
            for label in sorted(groups):
                rows = groups[label]
                move[rows] = rng.permutation(rows)
        np.testing.assert_array_equal(dates.year,dates.year[move])
        labels = [v for i in move for v in raw[i]]
        output.append([signature(labels),signature(vy),signature(weights),473,hashlib.sha256(mask.tobytes()).hexdigest()])
    return output


def readout(weights,x):
    def linear(v,layer):
        return F.linear(v,weights[layer+'.weight'],weights[layer+'.bias'])
    def normalized(v,layer):
        return F.layer_norm(v,(32,),weights[layer+'.weight'],weights[layer+'.bias'])
    v = linear(x,'proj')
    h = normalized(torch.stack((v[:,:40].mean(1),v[:,40:].mean(1)),dim=1),'norm')
    u = normalized(h+linear(F.gelu(linear(h,'ffn.0')),'ffn.2'),'final_norm')
    return linear(u.flatten(1),'output').flatten().numpy()


def check_training(attempt,source,calendar):
    specs = [('actual',0,0)]+[('shuffled',i,0) for i in range(1,200)]
    specs += [('fresh',0,i) for i in range(1,40)]+[('paired',i,i) for i in range(1,40)]
    lock = checked(ARCH,'selection.json')
    assert digest(lock)==load(checked(ARCH,'signals.json'))['locked']
    selection = load(lock)
    assert specs==list(map(tuple,selection['ordered']))
    records = {(r['draw'],r['encoder']):r for r in selection['frozen']}
    assert len(records)==len(selection['frozen'])==834
    signatures = make_hashes()
    total = {p:np.zeros((278,4,len(calendar[p])),dtype=np.float64) for p in source}
    vdays = pd.DatetimeIndex(load(DATA/'dates.json')['validation'])
    valpos = calendar['validation'].get_indexer(vdays)
    assert len(valpos)==123 and min(valpos)>=0
    for encoder in (42,43,44):
        vx = torch.load(ROOT/f'outputs/direction_head_v1/a001/val_{encoder}.pt',map_location='cpu',weights_only=True)
        with np.load(DATA/f'old_s{encoder}_data.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(f['vx'],vx[valpos])
            flat = f['base'].reshape(-1,129)
            mu,sd = torch.from_numpy(flat.mean(0)),torch.from_numpy(flat.std(0)+1e-6)
            features = dict(validation=(vx-mu)/sd,test=(torch.from_numpy(f['hx'])-mu)/sd)
            vy = f['vy']>0.
        for i,(group,k,start) in enumerate(specs):
            r = records[i,encoder]
            assert [r['group'],r['shuffle'],r['init']]==[group,k,start]
            seed = 120000+3*start+encoder-42 if start else encoder
            path = attempt/'checkpoints'/f'draw_{i:03d}_{encoder}.pt'
            assert digest(path)==r['file'] and r['seed']==seed
            cp = torch.load(path,map_location='cpu',weights_only=True)
            assert cp['key']==[seed,*signatures[k]] and cp['epoch']==len(cp['trace'])==100
            if i==0:
                orig = ROOT/f'outputs/bce_resample_low_grid_v1/fixed_5_{encoder}.pt'
                truth = torch.load(orig,weights_only=True,map_location='cpu')['state']
                assert all(torch.equal(v,cp['selected'][key]) for key,v in truth.items())
                assert r['errors']['parameter']==0 and r['errors']['trace']<2.e-6
            trace = np.asarray(cp['trace'])
            assert trace.shape==(100,2) and np.isfinite(trace).all()
            assert np.argmin(trace[:,1])+1==cp['step']==r['step'] and trace[:,1].min()==cp['best']==r['bce']
            assert all(torch.equal(cp['early'][key],cp['model'][key]) for key in ('proj.weight','proj.bias'))
            for j,slot in enumerate(('selected','initial','early','model')):
                for p,x in features.items():
                    scores = readout(cp[slot],x)
                    total[p][i,j] += scores.astype(float)/3.
                    if p=='validation' and j!=1:
                        truth = np.where(vy,-1.,1.)
                        loss = np.logaddexp(0.,truth*scores[valpos]).mean()
                        expected = {0:cp['best'],2:trace[9,1],3:trace[-1,1]}
                        assert abs(loss-expected[j])<2e-6
        print('verified encoder',encoder,'and all 278 selections',flush=True)
    for p in source:
        s = source[p]
        assert list(zip(s.draw,s.slot))==[(i,key) for i in range(278) for key in SLOTS]
        z = np.stack([np.fromstring(v,sep=',') for v in s.logits])
        ref = total[p].reshape(z.shape)
        np.testing.assert_allclose(z,ref,atol=2e-6,rtol=0)
        np.testing.assert_array_equal(z>0.,ref>0.)
        assert [b.tobytes().hex() for b in np.packbits(z>0.,axis=1)]==list(s.signs)
        if p=='validation':
            bce = np.logaddexp(0.,z[:,valpos]*np.where(vy,-1.,1.)).mean(1)
            np.testing.assert_allclose(s.validation_bce,bce,atol=2e-6,rtol=0)
        for i in range(1,200):
            np.testing.assert_array_equal(z[4*i+1],z[1])
        np.testing.assert_array_equal(z[239*4+1::4],z[200*4+1:239*4:4])


def paths(frame,dates,signs,fee,rate):
    """Use the union of consecutive trade lists, no full-universe path shortcuts."""
    n = len(signs)
    result = np.empty(signs.shape)
    previous = {}
    for j,(d,rows) in enumerate(frame.groupby('date',sort=True)):
        assert d==dates[j] and rows.borrow_days.nunique()==1
        quantities,earnings = {},{}
        for x in rows.itertuples(index=False):
            long = x.side==1
            filled = x.long_entry if long else x.short_entry
            if not filled:
                continue
            ret = x.long_r if long else x.short_r
            ret = ret if np.isfinite(ret) else 0.
            asset = x.symbol,x.side
            assert asset not in quantities and (long or x.short_ok)
            quantities[asset] = (signs[:,j]==long)*x.equal
            earnings[asset] = ret
        turnover = sum((np.abs(quantities.get(k,0.)-previous.get(k,0.)) for k in sorted(
            set(quantities)|set(previous))),np.zeros(n))
        borrow = rows.borrow_days.iat[0]*rate/365.
        pnl = sum((v*(earnings[k]*k[1]-(borrow if k[1]==-1 else 0.)) for k,v in quantities.items()),np.zeros(n))
        result[:,j] = pnl-turnover*fee/1e4
        assert result[:,j].min()>-1.
        previous = {k:v*(1.+earnings[k])/(1.+result[:,j]) for k,v in quantities.items()}
    assert j+1==len(dates)
    return result


def observations(net,days):
    nav = np.column_stack((np.ones(len(net)),np.cumprod(1.+net,axis=1)))
    avg = np.mean(net,axis=1)
    return dict(cagr=nav[:,-1]**(365.2425/days)-1.,bp=avg*1e4,
                sharpe=np.sqrt(52.)*avg/net.std(1,ddof=1),
                dd=(1.-nav/np.maximum.accumulate(nav,axis=1)).max(1))


def stats(phase,s,summary):
    roster,active = book.roster(phase)
    d = active.index
    rows = roster[roster.date.isin(d[active])]
    raw = pd.read_parquet(book.frame_path(phase))
    values = ['date','symbol','borrow_days','short_ok','long_entry','short_entry','long_r','short_r']
    rows = rows[['date','symbol','side','equal']].merge(raw[values],on=['date','symbol'],validate='m:1')
    # Insert one zero position for cash weeks, including their closing turnover.
    rows = pd.concat([rows,pd.DataFrame(dict(date=d[~active],side=1,long_entry=False,
                         equal=0.,symbol='CASH',borrow_days=0.))],ignore_index=True)
    logit = np.stack([np.fromstring(v,sep=',') for v in s.logits])
    signals = np.zeros((len(s),len(d)),bool)
    signals[:,active.values] = logit>0.
    table = pd.read_csv(checked(ARCH,phase+'_audit.csv'),float_precision='round_trip')
    ref = pd.read_csv(checked(CONTROL,phase+'_weekly.csv'),parse_dates=['date'])
    largest = 0.
    for fee,rate in ((10,.0835),(30,.12)):
        net = paths(rows,d,signals,fee,rate)
        base = ref[(ref.arm=='BASE')&(ref.fee==fee)]
        long = ref[(ref.arm=='BASE__LONG')&(ref.fee==fee)]
        assert d.equals(pd.DatetimeIndex(base.date)) and d.equals(pd.DatetimeIndex(long.date))
        np.testing.assert_allclose(net[0],base.net,atol=1e-12,rtol=0)
        for n in ([153] if phase=='validation' else [295,255]):
            days = (pd.Timestamp(base.exit_at.iloc[n-1])-pd.Timestamp(base.entry_at.iloc[0])).total_seconds()/86400.
            metrics = observations(net[:,:n],days)
            sub = table[(table.weeks==n)&(table.fee==fee)]
            assert list(zip(sub.draw,sub.slot))==list(zip(s.draw,s.slot))
            a = signals[:,:n][:,active.values[:n]]
            metrics.update(vs_long=metrics['bp']-long.net.iloc[:n].mean()*1e4,
                          vs_old=metrics['bp']-metrics['bp'][0],short=(~a).sum(1),
                          changes=(a[:,1:]!=a[:,:-1]).sum(1),disagree=(a!=a[0]).sum(1))
            for name,arr in metrics.items():
                err = np.max(np.abs(arr-sub[name].to_numpy()))
                largest = max(largest,err)
                assert err<1.e-9,(phase,fee,n,name,err)
            for i,key in enumerate(SLOTS):
                row, = [r for r in summary['rows'] if (r['weeks'],r['fee'],r['slot'])==(n,fee,key)]
                b = metrics['bp'][i::4]
                paired = b[200:239]-b[239:]
                np.testing.assert_allclose([row['actual']['bp'],row['randomized']['bp']['q95'],
                                           row['paired']['median']], [b[0],np.percentile(b[1:200],95),np.median(paired)],
                                           atol=1.e-9,rtol=0.)
                assert row['paired_indices']==(1+np.flatnonzero(paired>1.e-10)).tolist()
                assert row['upper']==(1+np.sum(b[1:200]>=b[0]-1.e-10))/200
    print(phase,len(table),'rows maximum absolute error',largest)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    attempt = ROOT/'outputs/bce_retrain_null_v1/a002'
    summary = load(checked(ARCH,'summary.json'))
    source = {p:pd.read_csv(checked(ARCH,p+'_signals.csv'),dtype={'signs':str},float_precision='round_trip')
              for p in ('validation','test')}
    days = {r['phase']:pd.DatetimeIndex(r['dates']) for r in summary['signals']['phases']}
    for p in source:
        active = book.roster(p)[1]
        assert days[p].equals(active.index[active])
    check_training(attempt,source,days)
    for p,s in source.items():
        stats(p,s,summary)
    chosen = [r for r in summary['rows'] if r['weeks'] in (153,295) and r['slot']=='selected']
    winners = {str(n):sorted(set.intersection(*(set(r['paired_indices']) for r in chosen if r['weeks']==n)))
               for n in (153,295)}
    assert winners==summary['same_pair_wins'] and len(chosen)==4 and len(summary['rows'])==24
    assert summary['stable']==(all(len(v)>=26 for v in winners.values()) and all(
        r['actual']['bp']>r['randomized']['bp']['q95'] and r['paired']['median']>0 for r in chosen))
    print('all 834 checkpoints and 6672 repriced account summaries checked')


if __name__=='__main__':
    main()
