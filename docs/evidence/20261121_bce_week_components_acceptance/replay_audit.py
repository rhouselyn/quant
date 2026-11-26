"""Independent stock selection and drift/cost replay of all 152 books."""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
from replay_equal_weight_model_books import legacy_inputs,locked_history
from r1111_common import BOOTSTRAP_SEED

ROOT=Path.cwd();OUT=ROOT/'outputs/bce_week_components_v1';HERE=Path(__file__).resolve().parent
def main():
    signal=pd.read_csv(OUT/'test_logits.csv',parse_dates=['date']).set_index('date')
    data,dates,*_=legacy_inputs();frame,schedule,_=locked_history();schedule=schedule.loc[schedule.date.isin(signal.index)]
    assert len(schedule)==295 and schedule.entry_at.iloc[0].strftime('%Y-%m-%d')=='2021-01-11' and schedule.exit_at.iloc[-1].strftime('%Y-%m-%d')=='2026-10-19'
    symbols=pd.Index(sorted(frame.symbol.unique()));books=[]
    for day in signal.index:
        g=frame.loc[frame.date.eq(day)].copy();scores=pd.Series(data['score'][dates.get_loc(day)],index=data['symbols'])
        g['score']=g.symbol.map(scores);g=g.loc[np.isfinite(g.score)]
        long=g.sort_values(['score','symbol'],ascending=[False,True]).head(20)
        liquid=g.loc[np.isfinite(g.amount)&g.amount.gt(0)].copy();liquid=liquid.loc[liquid.amount.rank(pct=True).gt(.6)]
        short=liquid.loc[liquid.short_ok&~liquid.symbol.isin(long.symbol)].sort_values(['score','symbol']).head(10)
        l=np.zeros(len(symbols));s=l.copy();l[symbols.get_indexer(long.loc[long.long_entry,'symbol'])]=1/20;s[symbols.get_indexer(short.loc[short.short_entry,'symbol'])]=1/10
        g=frame.loc[frame.date.eq(day)].set_index('symbol');lr=g.long_r.reindex(symbols).fillna(0).to_numpy();sr=g.short_r.reindex(symbols).fillna(0).to_numpy()
        books.append((l,s,lr,sr,float(g.borrow_days.iloc[0])))
    saved=pd.read_parquet(OUT/'weekly.parquet');checks=[]
    for arm in signal:
        for rule in ('wide','full'):
            shares=np.where(signal[arm]>0,.7,.4) if rule=='wide' else (signal[arm]>0).astype(float).to_numpy()
            for fee,borrow in [(10,.0835),(30,.12)]:
                previous=np.zeros(len(symbols));computed=[]
                for share,(l,s,lr,sr,days) in zip(shares,books):
                    target=share*l-(1-share)*s;positive=target.clip(min=0);negative=target.clip(max=0)
                    delta_long=np.abs(positive-previous.clip(min=0)).sum();delta_short=np.abs(negative-previous.clip(max=0)).sum()
                    long_cost=fee*delta_long/10000;short_cost=fee*delta_short/10000;borrow_cost=-negative.sum()*borrow*days/365
                    long_net=positive@lr-long_cost;short_net=negative@sr-short_cost-borrow_cost;net=long_net+short_net
                    gross=positive@lr+negative@sr
                    computed.append([net,gross,long_cost+short_cost,borrow_cost,delta_long+delta_short,long_net,short_net])
                    previous=target*(1+np.where(target<0,sr,lr))/(1+net)
                q=saved.loc[saved.arm.eq(arm)&saved.rule.eq(rule)&saved.fee.eq(fee)].set_index('date').loc[signal.index]
                columns=['net','gross_ret','trading_cost','borrow_cost','turnover','long_net','short_net'];error=np.abs(q[columns].to_numpy()-computed).max()
                np.testing.assert_allclose(q[columns],computed,atol=1e-12,rtol=0);checks.append(dict(arm=arm,rule=rule,fee=fee,rows=295,max_error=float(error)))
    pd.DataFrame(checks).to_csv(HERE/'independent_stock_replay.csv',index=False)
    reference=pd.read_parquet(ROOT/'outputs/bce_b0_best_v1/weekly.parquet')
    for label,prefix,end in [('old','old_',''),('b0e3','e3_','_f10'),('b0best','best_','_f10')]:
        for suffix in ('plain','fixed5'):
            q=saved.loc[saved.arm.eq('ref'+label+'_'+suffix)].merge(reference.loc[reference.arm.eq(prefix+suffix+end)],on=['rule','fee','date'],validate='one_to_one');assert len(q)==1180
            for c in ['net','gross_ret','trading_cost','borrow_cost','turnover','long_net','short_net']:np.testing.assert_allclose(q[c+'_x'],q[c+'_y'],atol=1e-12,rtol=0)
    rng=np.random.default_rng(BOOTSTRAP_SEED);starts=rng.integers(0,288,size=(5000,math.ceil(295/8)));idx=(starts[...,None]+np.arange(8)).reshape(5000,-1)[:,:295]
    contrasts=pd.read_csv(OUT/'contrasts.csv',keep_default_na=False);interval_checks=[]
    for r in contrasts.itertuples():
        q=saved.loc[saved.rule.eq(r.rule)&saved.fee.eq(r.fee)].pivot(index='date',columns='arm',values='net');name=lambda b,c:f'{b}{c}{r.policy}_{r.suffix}_f10'
        if r.budget=='M_minus_N':v=q[name('M',r.contrast)]-q[name('N',r.contrast)]
        elif r.contrast=='delete_add_interaction':v=q[name(r.budget,'C')]-q[name(r.budget,'D')]-q[name(r.budget,'A')]+q[name(r.budget,'B')]
        else:v=q[name(r.budget,dict(delete30='D',add46='A',both='C')[r.contrast])]-q[name(r.budget,'B')]
        lo,hi=np.quantile(v.to_numpy()[idx].mean(1),[.025,.975])*1e4
        np.testing.assert_allclose([lo,hi],[r.mean_lo_bps,r.mean_hi_bps],atol=1e-9,rtol=0);interval_checks.append(dict(policy=r.policy,suffix=r.suffix,rule=r.rule,fee=r.fee,budget=r.budget,contrast=r.contrast,lo=lo,hi=hi))
    pd.DataFrame(interval_checks).to_csv(HERE/'bootstrap_mean_checks.csv',index=False)
    p=HERE/'verification.json';result=json.loads(p.read_text());result.update(independent_stock_replay_books=152,independent_stock_replay_rows=44840,reference_reproduced_rows=7080,bootstrap_mean_intervals=192)
    p.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
