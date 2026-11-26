"""Precompute causal data-dependent daily blocks for the H-Net-style control."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import yaml


def dynamic_blocks(values,valid,mean,std):
    """Pack legal sessions and choose up to eight chunks of one to eight days."""
    if values.ndim!=5 or values.shape[-3:]!=(8,5,6) or valid.shape!=values.shape[:-1]:
        raise ValueError('expected [batch,stock,8,5,6] and matching mask')
    batch,stocks=values.shape[:2];flat=values.reshape(-1,40,6);mask=valid.reshape(-1,40)
    n=mask.sum(1).astype(int);order=np.argsort(~mask,axis=1,kind='stable')
    packed=np.take_along_axis(flat,order[:,:,None],axis=1)
    # Cut before a surprising observed day; all observations precede the decision.
    signal=np.abs((packed[:,:,0]*std[0]+mean[0])+(packed[:,:,1]*std[1]+mean[1]))
    signal+=.01*np.abs(packed[:,:,3]*std[3]+mean[3])
    count=len(flat);dp=np.full((count,41,9),-np.inf,dtype=np.float32);back=np.zeros((count,41,9),dtype=np.int8);dp[:,0,0]=0
    for end in range(1,41):
        for k in range(1,min(8,end)+1):
            best=np.full(count,-np.inf,dtype=np.float32);chosen=np.zeros(count,dtype=np.int8)
            for length in range(min(8,end),0,-1):
                cut=end-length;score=dp[:,cut,k-1]+(signal[:,cut] if k>1 else 0)
                better=score>best;best=np.where(better,score,best);chosen=np.where(better,length,chosen)
            dp[:,end,k]=best;back[:,end,k]=chosen
    chunks=np.minimum(n,8);rows=np.arange(count);end=n.copy()
    out=np.zeros((count,8,8,6),dtype=values.dtype);out_mask=np.zeros((count,8,8),dtype=bool)
    for k in range(8,0,-1):
        active=chunks>=k;length=np.where(active,back[rows,end,k],0).astype(int)
        if (active & (length==0)).any():raise ValueError('no valid chunk partition')
        start=end-length
        for slot in range(8):
            keep=active & (slot<length);ids=rows[keep]
            out[ids,k-1,slot]=packed[ids,start[keep]+slot];out_mask[ids,k-1,slot]=True
        end=np.where(active,start,end)
    if (end!=0).any() or not np.array_equal(out_mask.sum((1,2)),n):raise ValueError('invalid chunk coverage')
    return out.reshape(batch,stocks,8,8,6),out_mask.reshape(batch,stocks,8,8)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--daily',type=Path,required=True);parser.add_argument('--config',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    cfg=yaml.safe_load(args.config.read_text(encoding='utf-8'));cache=np.load(args.daily)
    train=np.arange(cfg['train_end']-5-104,cfg['train_end']-5);validation=np.arange(cfg['train_end'],cfg['valid_end']);indices=np.concatenate((train,validation))
    daily,mask=cache['x'],cache['mask'];xs=[];ms=[]
    for off in range(0,len(indices),2):
        ts=indices[off:off+2];x=np.stack([daily[t-7:t+1].transpose(1,0,2,3) for t in ts]);m=np.stack([mask[t-7:t+1].transpose(1,0,2) for t in ts]);a,b=dynamic_blocks(x,m,cache['mean'],cache['std']);xs.append(a);ms.append(b)
        if off%20==0:print(f'prepared {off+len(ts)}/{len(indices)} decision weeks',flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out,x=np.concatenate(xs),mask=np.concatenate(ms),indices=indices,dates=cache['dates'],symbols=cache['symbols'])
    print(f'dynamic daily blocks -> {args.out}',flush=True)


if __name__=='__main__':main()
