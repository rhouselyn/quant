"""Recover the original fixed 5% augmentation population from pre-existing stock vectors."""
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from hybrid_persistent import O,read,sha

GRID = O/'bce_resample_low_grid_v1'
STOCK = O/'bce_old_roster_vectors_v1'
BASKETS = STOCK/'common_baskets.csv'
MISSING = STOCK/'missing_returns.csv'
FEATURES = O/'directional_2018/features.npz'
LEGACY = O/'old_longshort_bce_loss_v1/report/signals.parquet'
VECTORS = O/'direction_head_v1/a001'
LOCK = GRID/'validation_lock.json'
TRACE = GRID/'training_loss.csv'


def inputs():
    assert sha(LOCK)=='f9b298e96de7a73fe9262a00dfdd01ad6de0643a2fb680aa16ede07effa04487'
    assert sha(TRACE)=='590861f9ccced4f48c0da618a7b0a687f05b10c537a9dc3e44e499089ef04c66'
    assert sha(MISSING)=='4cef63bf6d06d922aa705c7485e6d6bcbc0a00c8b1f968e094592f4594a617c0'
    assert sha(BASKETS)=='70f725f01ba2862f4ad4b6cbc3aa32580fcde42c0196b7a57ec9b60d419c0226'
    files = [FEATURES,GRID/'run_grid.py',LEGACY]
    for path in files:
        assert sha(path)==read(LOCK)['hashes'][str(path.resolve())],path
    return files+[LOCK,TRACE,MISSING,BASKETS,GRID/'draw_diagnostic.csv']


def structure(year,order,origin,variant):
    """Group whole weeks by year and exact active augmentation slots, in canonical order."""
    n = len(year)
    rows = np.full((n,4),-1,dtype=np.int64)
    rows[origin[order],variant[order]+1] = np.arange(len(order))
    assert (rows[:,0]>=0).all()
    np.testing.assert_array_equal(rows[rows>=0],np.arange(len(order)))
    bits = (rows[:,1:]>=0).astype(int) @ np.array([1,2,4])
    key = np.asarray(year)*8+bits
    return [np.flatnonzero(key==i) for i in np.unique(key)],rows


def mapping(index,groups,rows):
    if index<0:
        raise ValueError('negative permutation')
    p = np.arange(len(rows))
    if index:
        rng = np.random.default_rng(2026121400+index)
        for g in groups:
            p[g] = rng.permutation(g)
    records = rows[p]
    np.testing.assert_array_equal(records>=0,rows>=0)
    order = records[records>=0]
    np.testing.assert_array_equal(np.sort(order),np.arange(len(order)))
    return order


@lru_cache(maxsize=1)
def population():
    train = pd.DatetimeIndex(read(STOCK/'dates.json')['train'])
    lock = read(LOCK)
    assert pd.DatetimeIndex(lock['train_dates']).equals(train)
    df = pd.read_csv(BASKETS,parse_dates=['date'])
    table = df[df.phase.isin(['train','augmentation'])].reset_index(drop=True)
    assert train.equals(pd.DatetimeIndex(table.date[:473])) and len(table)==1181
    origin,variant = train.get_indexer(table.date),table.variant.to_numpy(int)
    np.testing.assert_array_equal(origin[473:],np.repeat(lock['active_train_indices'],3))
    np.testing.assert_array_equal(variant[:473],-1)
    np.testing.assert_array_equal(variant[473:],np.tile(np.arange(3),236))
    with np.load(FEATURES,allow_pickle=False) as f:
        t = pd.DatetimeIndex(f['dates']).get_indexer(table.date)
        ids = pd.Index(f['symbols']).get_indexer(
            (table.longs+'|'+table.shorts).str.split('|',regex=False,expand=True).to_numpy().ravel()).reshape(-1,50)
        assert t.min()>=0 and ids.min()>=0 and len(ids)==len(table)
        assert (np.diff(np.sort(ids),axis=1)>0).all()
        y = f['y'][t[:,None],ids]
        keep = f['valid'][t[:,None],ids].all(1)
    assert np.isfinite(y[keep]).all() and keep[:473].all()
    assert not table.duplicated(['date','longs','shorts']).any()
    miss = pd.read_csv(MISSING,parse_dates=['date'])
    keys = ['date','phase','variant']
    pd.testing.assert_frame_equal(table.loc[~keep,keys].reset_index(drop=True),miss[keys])
    r = np.expm1(y[keep])
    truth = r[:,:40].mean(1)+r[:,40:].mean(1)+.08/52 > 0
    with np.load(STOCK/'old_s42_data.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(truth,f['aug_y'][keep]>0)
    count = np.bincount(origin[473:][keep[473:]],minlength=473)
    diag = pd.read_csv(GRID/'draw_diagnostic.csv').iloc[0]
    assert diag.step==1 and diag.valid_variants==count.sum()==634
    assert diag.augmented_weeks==(count>0).sum()==220
    source = np.flatnonzero(keep)
    order = source[np.argsort(origin[source],kind='stable')]
    w = np.where(variant==-1,np.where(count[origin]>0,.95,1.),.05/np.maximum(1,count[origin]))[order]
    np.testing.assert_allclose(np.bincount(origin[order],weights=w),1.,rtol=0.,atol=1.e-12)
    groups,rows = structure(train.year,order,origin,variant)
    return order,torch.tensor(w,dtype=torch.float32),groups,rows


def validation(seed,days):
    all_val = pd.read_parquet(LEGACY,columns=['split','date'])
    old_val = pd.DatetimeIndex(all_val.loc[all_val.split=='val','date'])
    use = pd.DatetimeIndex(days).get_indexer(old_val)
    wanted = pd.DatetimeIndex(read(STOCK/'dates.json')['validation'])
    label = old_val.get_indexer(wanted)
    assert len(days)==140 and len(use)==133 and len(label)==123 and min(use)>=0 and min(label)>=0
    vx = torch.load(VECTORS/f'val_{seed}.pt',weights_only=True,map_location='cpu')[use]
    return vx,torch.from_numpy(label)


def tensors(seed,days):
    order,w,_,_ = population()
    with np.load(STOCK/f'old_s{seed}_data.npz',allow_pickle=False) as f:
        base,array = f['base'],f['aug_x']
        np.testing.assert_array_equal(base,array[:473])
        np.testing.assert_array_equal(f['y'],f['aug_y'][:473])
        assert np.isfinite(f['aug_y']).all() and np.isfinite(f['vy']).all()
        flat = base.reshape(-1,129)
        mu,sd = (torch.from_numpy(v) for v in (flat.mean(0),flat.std(0)+1.e-6))
        x,y = torch.from_numpy(array[order]),torch.from_numpy(f['aug_y'][order]>0).float()
        vx,mask = validation(seed,days)
        np.testing.assert_array_equal(vx[mask].numpy(),f['vx'])
        vy = torch.from_numpy(f['vy']>0).float()
        assert x.shape==(1107,50,129) and len(y)==len(w)==1107 and len(vy)==123
        assert abs(float(w.sum())-473)<1.e-4 and all(torch.isfinite(t).all() for t in (x,vx))
        return ((x-mu)/sd,y,w,(vx-mu)/sd,vy),mu,sd,mask
