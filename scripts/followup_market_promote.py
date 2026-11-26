"""Freeze and queue history scoring when the market-summary ensemble warrants it."""
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BATCH=ROOT/'outputs/weekly_followup_v1'
WINDOWS={42:[2,3,4],43:[1,2,3],44:[5,6,7]}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report=json.loads((BATCH/'eval/CS_market_3seed_vs_B0_v2/metrics.json').read_text(encoding='utf-8'))
    main=report['long/L20/full/10']
    stress=report['long/L20/full/30']
    mean=main['paired']['mean_bps']
    sharpe_delta=main['candidate']['sharpe']-main['control']['sharpe']
    mdd_delta=main['candidate']['max_drawdown']-main['control']['max_drawdown']
    eligible=(mean>0 or sharpe_delta>0) and stress['paired']['mean_bps']>=-2 and mdd_delta<=.02
    decision=dict(eligible=eligible,mean_bps=mean,sharpe_delta=sharpe_delta,
                  stress_bps=stress['paired']['mean_bps'],mdd_delta=mdd_delta,
                  note='2021–2026 is a previously viewed historical recheck')
    decision_path=BATCH/'registry/market_history_decision.json'
    if not eligible:
        decision_path.write_text(json.dumps(decision,indent=2),encoding='utf-8')
        print('market ensemble did not trigger history scoring',flush=True)
        return
    runs=[]
    for seed,window in WINDOWS.items():
        name=f'CS_market_s{seed}_a{3 if seed==42 else 1}'
        run=BATCH/'runs'/name
        cfg=run/'config.yaml'
        runs.append(dict(run=str(run),epochs=window,config_sha256=sha(cfg),
                         checkpoint_sha256={str(e):sha(run/f'epoch_{e}.pt') for e in window}))
    lock=BATCH/'registry/market_history_lock.json'
    lock.write_text(json.dumps(dict(runs=runs,decision=decision),indent=2),encoding='utf-8')
    for seed in WINDOWS:
        name=f'CS_market_s{seed}_a{3 if seed==42 else 1}'
        run=BATCH/'runs'/name
        ident=f'CS_market_s{seed}_history_v2'
        output=BATCH/'eval'/ident
        job=dict(id=ident,priority=32,needs=['registry/market_history_lock.json'],
                 commands=[['python','-u','scripts/run_weekly_architecture.py','history-scores',
                    '--device','cuda','--cfg',str(run/'config.yaml'),'--run',str(run),
                    '--lock',str(lock),'--out',str(output)]],
                 outputs=[f'eval/{ident}/history_scores.parquet'])
        path=BATCH/'queue/inbox'/f'{ident}.json'
        if path.exists():
            raise FileExistsError(path)
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(job,indent=2),encoding='utf-8')
        os.replace(tmp,path)
    decision_path.write_text(json.dumps(decision,indent=2),encoding='utf-8')
    print('locked and queued three historical scoring jobs',flush=True)


if __name__=='__main__':
    main()
