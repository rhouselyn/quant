"""Replay all registered DyT/CS members through the existing execution rules."""
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'outputs/dyt_cs_v1/frozen_source/src'))
import pandas as pd
import run_dyt_cs as worker
import report_p4_muon_seeds as r


def main():
    worker.bind()
    q=worker.q
    specs=q.read(worker.OUT/'specs.json')
    report=worker.OUT/'report'
    report.mkdir(exist_ok=True)
    validation=[]
    norms=[]
    for spec in specs:
        training=pd.read_csv(Path(spec['run'])/'training_metrics.csv')
        validation.append(training.iloc[-1].to_dict() | dict(arm=spec['arm'],seed=spec['seed']))
        if spec['arm']=='DYT_LN':
            import torch
            state=torch.load(Path(spec['run'])/'epoch_8.pt',map_location='cpu',weights_only=True)
            norms += [dict(arm=spec['arm'],seed=spec['seed'],name=k,alpha=float(v))
                      for k,v in state.items() if k.endswith('.alpha')]
    pd.DataFrame(validation).to_csv(report/'fixed_epoch8_validation.csv',index=False)
    pd.DataFrame(norms).to_csv(report/'dyt_alpha_epoch8.csv',index=False)
    weeks=[]
    for phase in ('validation','test'):
        directory=q.STANDARD/('validation' if phase=='validation' else 'history')
        base,schedule,_=r.phase_proxy(directory,r.snapshot(directory),r.TAPE,r.TAPE.with_name('eligibility.parquet'),phase=phase)
        for spec in specs:
            frame=r.source(spec,phase,base,schedule)
            for book,budget in r.BOOKS.items():
                for fee,borrow in r.FEES:
                    week=r.run_book(frame,schedule,budget,fee,borrow)[0]
                    weeks.append(week.assign(phase=phase,arm=spec['arm'],seed=spec['seed'],ensemble=False,
                        book=book,trade_bps=fee,borrow_annual=borrow))
    weekly=pd.concat(weeks,ignore_index=True)
    weekly.to_parquet(report/'weekly.parquet',index=False)
    metrics,years=r.calculate(weekly)
    metrics.to_csv(report/'metrics.csv',index=False)
    years.to_csv(report/'yearly.csv',index=False)
    pairs=[]
    for (phase,book,fee,borrow,seed), group in weekly.groupby(r.KEYS+['seed']):
        for arm in worker.ARMS[1:]:
            a=group.loc[group.arm.eq(arm)].sort_values('date')
            for control in (('BASE','SELF') if arm in ('SOFTMAX','ENTMAX15') else ('BASE',)):
                b=group.loc[group.arm.eq(control)].sort_values('date')
                assert a.date.tolist()==b.date.tolist()
                pairs.append(dict(phase=phase,book=book,trade_bps=fee,borrow_annual=borrow,seed=seed,
                                  arm=arm,control=control,**r.paired(a.net.to_numpy(),b.net.to_numpy())))
    pd.DataFrame(pairs).to_csv(report/'paired.csv',index=False)
    shared=[]
    for case,group in weekly.groupby(r.KEYS):
        values=group.pivot(index='date',columns=['arm','seed'],values='net').sort_index()
        for arm in worker.ARMS[1:]:
            for control in (('BASE','SELF') if arm in ('SOFTMAX','ENTMAX15') else ('BASE',)):
                shared.append(dict(zip(r.KEYS,case),arm=arm,control=control,
                    **r.paired(values[arm].mean(axis=1).to_numpy(),values[control].mean(axis=1).to_numpy())))
    pd.DataFrame(shared).to_csv(report/'paired_shared_dates.csv',index=False)
    view=metrics.query('phase=="test" and book=="LS50" and trade_bps==10')
    result=ROOT/'docs/research_20261201_dyt_cs_results.md'
    result.write_text('# P6 DyT与全截面Transformer首轮结果\n\n'
        '2026-12-01 Asia/Shanghai。complete。'
        '[协议](research_20261201_dyt_cs_protocol.md)。三seed四个新臂八轮，原BASE复用；全部验证锁先于新历史评分。\n\n'
        '## 主费用LS50\n\n'+view.to_markdown(index=False)+'\n\n'
        '## 配对与限制\n\n'
        '逐seed及共同日期平均后的8周5000次移动块区间见outputs/dyt_cs_v1/report。'
        '平均seed路径仅用于统计，不是可执行组合。历史已读，沿用幸存池、回溯行业、代理成交与假设券费。'
        '未自动扩深度、符号头或其它mapping。机器表、年度结果及周账见同目录；权重仅本机。\n',encoding='utf8')
    q.write(report/'complete.json',dict(status='complete',members=len(specs),weekly_rows=len(weekly),
        artifacts={str(p):q.sha(p) for p in report.iterdir() if p.is_file() and p.name!='complete.json'}))
    print(view.to_string(index=False))


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):
        main()
