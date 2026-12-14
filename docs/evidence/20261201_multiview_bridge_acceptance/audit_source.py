"""Independently check completed multiview artifacts without importing the runner."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch


ROOT = Path('C:\\Users\\14815\\Projects\\quant')
OUT = ROOT / 'outputs/multiview_bridge_v1'
QUEUE = ROOT / 'outputs/research_worker_v1/queue'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_files(value, base=None):
    for name, expected in value['files'].items():
        path = Path(name) if base is None else base / name
        assert sha(path) == expected, str(path)


def alive(identity):
    if identity is None:
        return False
    try:
        return abs(psutil.Process(identity['pid']).create_time() - identity['create_time']) < .01
    except psutil.NoSuchProcess:
        return False


def main():
    complete = read(OUT / 'complete.json')
    assert complete['status'] == 'complete'
    verify_files(complete)
    current = read(OUT / 'current_attempt.json')
    jobs = read(current['jobs'])
    jobs = jobs['jobs'] if isinstance(jobs, dict) else jobs
    assert len(jobs) == 31
    states = {}
    for job in jobs:
        state = read(QUEUE / 'state' / (job['id'] + '.json'))
        assert state['state'] == 'done' and state['exit_codes'] == [0], job['id']
        assert not alive(state['child']), job['id']
        running = read(QUEUE / 'commands' / (job['id'] + '.0.running.json'))
        assert running['job_digest'] == state['job_digest']
        for key in ('wrapper', 'child'):
            assert isinstance(running[key], dict) and not alive(running[key]), job['id']
        receipt = read(QUEUE / 'commands' / (job['id'] + '.0.result.json'))
        assert receipt['exit_code'] == 0 and receipt['job_digest'] == state['job_digest']
        states[job['id']] = state
    selections = read(OUT / 'validation_lock.json')['selections']
    assert len(selections) == 24
    for row in selections:
        assert row['steps'] == 100 and sha(row['path']) == row['sha256']
        assert sha(row['trace']) == row['trace_sha256']
        cp = torch.load(OUT / 'heads' / f"{row['arm']}_s{row['seed']}_training_state.pt",
                        weights_only=True, map_location='cpu')
        assert cp['completed_steps'] == 100 and len(cp['trace']) == 100
        trace = pd.read_csv(row['trace'])
        assert trace.step.tolist() == list(range(1, 101))
        np.testing.assert_allclose(trace[['train_objective', 'val_bce']],
                                   pd.DataFrame(cp['trace'])[['train_objective', 'val_bce']],
                                   atol=1e-14, rtol=0)
        chosen = int(trace.loc[trace.val_bce.idxmin(), 'step'])
        if cp['initial_val_bce'] is not None and cp['initial_val_bce'] <= trace.val_bce.min():
            chosen = 0
        assert chosen == row['selected_step'] == cp['selected']
        saved = torch.load(row['path'], weights_only=True, map_location='cpu')
        for key, value in cp['best_state'].items():
            torch.testing.assert_close(value, saved['state'][key], atol=0, rtol=0)
        steps = [int(value['step']) for value in cp['optimizer']['state'].values()]
        assert max(steps) == 100
        assert set(steps) <= ({10, 100} if row['arm'].startswith('FREE_') else {100})
    lock_done = states['multiview_a003_lock']['finished_at']
    assert min(Path(OUT / name).stat().st_mtime for name in
               ('signals.csv', 'member_logits.csv', 'quality.csv')) >= lock_done
    members = pd.read_csv(OUT / 'member_logits.csv')
    signals = pd.read_csv(OUT / 'signals.csv')
    averaged = members.groupby(['arm', 'phase', 'date']).logit.agg(['mean', 'size']).reset_index()
    assert averaged['size'].eq(3).all()
    paired = signals.merge(averaged, on=['arm', 'phase', 'date'], validate='one_to_one')
    assert len(paired) == len(signals) == 8 * (473 + 123 + 295)
    np.testing.assert_allclose(paired.logit, paired['mean'], atol=5e-7, rtol=2e-7)
    assert (paired.logit.gt(0) == paired['mean'].gt(0)).all()
    weekly = pd.read_parquet(OUT / 'weekly.parquet')
    weekly['date'] = pd.to_datetime(weekly.date)
    assert len(weekly) == 13570
    assert not weekly.duplicated(['book', 'arm', 'trade_bps', 'date']).any()
    np.testing.assert_allclose(weekly.net, weekly.gross_ret-weekly.trading_cost-weekly.borrow_cost,
                               atol=1e-12, rtol=0)
    metrics = pd.read_csv(OUT / 'metrics.csv')
    assert len(metrics) == 138
    for row in metrics.itertuples():
        g = weekly.loc[weekly.book.eq(row.book) & weekly.arm.eq(row.arm) &
                       weekly.trade_bps.eq(row.trade_bps)].sort_values('date')
        if row.period == 'through2025':
            g = g.loc[g.date.dt.year < 2026]
        elif row.period == 'post202406':
            g = g.loc[g.date >= '2024-07-01']
        else:
            assert row.period == 'full'
        returns = g.net.to_numpy(float)
        equity = np.r_[1., np.cumprod(1 + returns)]
        years = (pd.to_datetime(g.exit_at, utc=True).max() -
                 pd.to_datetime(g.entry_at, utc=True).min()).total_seconds() / (86400 * 365.2425)
        expected = [np.expm1(np.log1p(returns).sum() / years),
                    (1-equity/np.maximum.accumulate(equity)).max(),
                    returns.mean()/returns.std(ddof=1)*np.sqrt(52)]
        np.testing.assert_allclose([row.cagr, row.max_drawdown, row.sharpe], expected,
                                   atol=1e-12, rtol=1e-10)
    reference = pd.read_parquet(ROOT / 'outputs/pretrained_old_bce128_v1/weekly.parquet')
    count = 0
    for tag, old in {'OLD_708': 'old_fixed5', 'K_F10': 'kronos_fixed5',
                     'C_F10': 'chronos_fixed5', 'REGISTERED': 'registered_baseline'}.items():
        a = weekly.loc[weekly.arm.eq(tag)]
        b = reference.loc[reference.arm.eq(old)].copy()
        b['date'] = pd.to_datetime(b.date)
        merged = a.merge(b, on=['book', 'date', 'trade_bps'], validate='one_to_one')
        assert len(merged) == len(a)
        for name in ('net', 'gross_ret', 'turnover', 'trading_cost', 'borrow_cost'):
            np.testing.assert_allclose(merged[name+'_x'], merged[name+'_y'], atol=1e-12, rtol=0)
        count += len(merged)
    assert count == 4130
    for name in ('data_independent_audit.json', 'tokens_independent_audit.json'):
        assert read(OUT / name)['status'] == 'passed'
    evidence = ROOT / 'docs/evidence/20261201_multiview_bridge'
    verify_files(read(evidence / 'manifest.json'), evidence)
    gpu = ROOT / 'outputs/dataset_v2/gpu.lock'
    assert not gpu.exists() or read(gpu).get('attempt') != 'multiview-a003'
    result = dict(status='passed', checked_at=pd.Timestamp.now(tz='Asia/Shanghai').isoformat(),
                  jobs=31, heads=24, updates=2400, weekly_rows=13570, metrics=138,
                  reference_rows=4130, no_batch_child_or_gpu_lease=True,
                  complete_sha256=sha(OUT / 'complete.json'), script_sha256=sha(__file__))
    (OUT / 'acceptance_audit.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
