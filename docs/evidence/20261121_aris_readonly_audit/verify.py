"""Read original batch files; write only this audit's new verification record."""
from pathlib import Path
import hashlib
import json
import platform
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BATCH = ROOT / 'outputs/ensemble_frozen_bce_v1'
KEY = ['arm', 'mode', 'trade_bps', 'borrow_annual']


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def stats(frame):
    frame = frame.sort_values('date')
    r = frame.net.to_numpy()
    levels = np.r_[1., np.cumprod(1 + r)]
    days = (frame.exit_at.max() - frame.entry_at.min()).total_seconds() / 86400
    std = r.std(ddof=1)
    total = levels[-1] - 1
    result = dict(weeks=len(r), total=total, cumulative=total,
                  ann=(1 + total) ** (52 / len(r)) - 1,
                  cagr=np.expm1(np.log1p(r).sum() * 365.2425 / days),
                  elapsed_days=days, sharpe=r.mean() / std * np.sqrt(52) if std > 1e-12 else 0.,
                  vol=std * np.sqrt(52), max_drawdown=(1 - levels / np.maximum.accumulate(levels)).max(),
                  worst_week=r.min(), worst10_avg=np.sort(r)[:int(np.ceil(len(r) / 10))].mean(),
                  mean_bps=r.mean() * 1e4,
                  gross_cagr=np.expm1(np.log1p(frame.gross_ret).sum() * 365.2425 / days))
    for column in ['turnover', 'trading_cost', 'borrow_cost', 'gross_ret', 'long_w', 'short_w']:
        result['mean_' + column] = frame[column].mean()
    return result


def paired(a, b):
    rng = np.random.default_rng(42)
    n = len(a)
    indices = (rng.integers(0, n - 7, size=(5000, int(np.ceil(n / 8)), 1)) + np.arange(8)).reshape(5000, -1)[:, :n]
    k = int(np.ceil(n / 10))
    tail = lambda x: np.partition(x, k - 1, axis=-1)[..., :k].mean(axis=-1)
    result = {}
    for label, point, draws in [('mean', (a - b).mean(), (a[indices] - b[indices]).mean(axis=1)),
                                 ('tail10', tail(a) - tail(b), tail(a[indices]) - tail(b[indices]))]:
        low, high = np.quantile(draws, [.025, .975])
        result.update({label + '_delta_bps': point * 1e4, label + '_lo_bps': low * 1e4,
                       label + '_hi_bps': high * 1e4})
    return result


def main():
    # Small hand-computable checks guard the independent formulas.
    test = pd.DataFrame(dict(date=pd.date_range('2021-01-01', periods=2, freq='7D'), net=[.1, -.1],
                             gross_ret=[.1, -.1], entry_at=pd.to_datetime(['2021-01-04', '2021-01-11']),
                             exit_at=pd.to_datetime(['2021-01-11', '2021-01-18'])))
    for column in ['turnover', 'trading_cost', 'borrow_cost', 'long_w', 'short_w']:
        test[column] = 0.
    np.testing.assert_allclose([stats(test)['cumulative'], stats(test)['max_drawdown']], [-.01, .1])
    assert all(abs(v) < 1e-10 for v in paired(np.zeros(16), np.zeros(16)).values())
    assert all(abs(v - 100) < 1e-10 for v in paired(np.full(16, .01), np.zeros(16)).values())

    before = json.loads((HERE / 'target_before.json').read_text(encoding='utf-8'))
    manifest = json.loads((BATCH / 'input_manifest.json').read_text(encoding='utf-8'))
    complete = json.loads((BATCH / 'complete.json').read_text(encoding='utf-8'))
    input_results = {p: dict(expected=h, actual=sha(p)) for p, h in manifest['files'].items()}
    assert all(v['expected'] == v['actual'] for v in input_results.values())
    output_results = {p: sha(p) == h for p, h in complete['files'].items()}
    assert all(output_results.values())
    binding_results = {field: dict(expected=complete[field], actual=sha(ROOT / path)) for field, path in [
        ('results_sha256', 'docs/research_20261120_ensemble_frozen_bce_results.md'),
        ('audit_sha256', 'outputs/ensemble_frozen_bce_v1/audit_20261120.json')]}

    weekly = pd.read_parquet(BATCH / 'weekly.parquet')
    assert len(weekly) == 8260 and not weekly.duplicated(KEY + ['date']).any()
    assert np.isfinite(weekly.select_dtypes('number')).all().all()
    assert weekly.net.gt(-1).all()
    np.testing.assert_allclose(weekly.net, weekly.gross_ret - weekly.trading_cost - weekly.borrow_cost, atol=1e-12, rtol=0)
    np.testing.assert_allclose(weekly.trading_cost, weekly.turnover * weekly.trade_bps / 1e4, atol=1e-12, rtol=0)
    days = (weekly.exit_at - weekly.entry_at).dt.total_seconds() / 86400
    np.testing.assert_allclose(weekly.borrow_cost, weekly.short_w * weekly.borrow_annual * days / 365, atol=1e-12, rtol=0)
    assert (weekly.decision_at < weekly.entry_at).all() and (weekly.entry_at < weekly.exit_at).all()
    assert (weekly.label_available_at >= weekly.exit_at).all()
    signals = pd.read_csv(ROOT / 'outputs/bce_final_audit_v1/complete_calendar_signals.csv', parse_dates=['date']).set_index('date')
    for key, group in weekly.groupby(KEY):
        group = group.sort_values('date')
        assert len(group) == 295 and group.date.is_unique
        np.testing.assert_array_equal(group.exit_at.iloc[:-1], group.entry_at.iloc[1:])
        share = signals.loc[group.date, 'fixed_5'].gt(0).to_numpy()
        if key[1] == 'frozen_bce':
            assert (group.loc[share, 'short_w'] == 0).all() and (group.loc[~share, 'long_w'] == 0).all()
    errors = {}
    for filename, columns in [('metrics.csv', KEY), ('yearly.csv', KEY + ['year'])]:
        table = pd.read_csv(BATCH / filename).set_index(columns)
        assert len(table) == (28 if filename == 'metrics.csv' else 168) and table.index.is_unique
        measured = weekly.assign(year=weekly.date.dt.year)
        maximum = 0.
        for key, group in measured.groupby(columns):
            expected = stats(group)
            row = table.loc[key]
            for field, value in expected.items():
                np.testing.assert_allclose(row[field], value, atol=1e-10, rtol=1e-10, err_msg=str((key, field)))
                maximum = max(maximum, abs(row[field] - value))
            assert row.first_date == str(group.date.min().date()) and row.last_date == str(group.date.max().date())
        errors[filename] = maximum
    maximum = 0.
    comparisons = pd.read_csv(BATCH / 'paired.csv')
    assert len(comparisons) == 28
    for row in comparisons.itertuples(index=False):
        panel = weekly.loc[weekly.trade_bps.eq(row.trade_bps)].pivot(index='date', columns=['arm', 'mode'], values='net').sort_index()
        mode = 'fixed50' if row.control.endswith('_fixed50') else 'frozen_bce'
        control = row.control.removesuffix('_' + mode)
        computed = paired(panel[row.arm, 'frozen_bce'].to_numpy(), panel[control, mode].to_numpy())
        for field, value in computed.items():
            np.testing.assert_allclose(getattr(row, field), value, atol=1e-9, rtol=1e-10)
            maximum = max(maximum, abs(getattr(row, field) - value))
    errors['paired.csv'] = maximum

    # Actual called helpers, not all imports; these are not bound by this batch manifest.
    helpers = ['scripts/complementary_books_data.py', 'scripts/evaluate_dataset_three_year.py',
               'scripts/eval_weekly_architecture.py', 'scripts/report_rolling_anchor_seeds.py',
               'scripts/replay_tail_rerank.py', 'scripts/eval_dataset_experiments.py',
               'scripts/r1111_common.py', 'scripts/replay_kit_risk.py']
    covered = {Path(p).resolve() for p in manifest['files']}
    helper_hashes = {p: sha(ROOT / p) for p in helpers}
    old_audit = json.loads((BATCH / 'audit_20261120.json').read_text(encoding='utf-8'))
    helper_binding = dict(path='scripts/report_rolling_anchor_seeds.py',
                          recorded=old_audit['formula_helper_sha256'],
                          actual=helper_hashes['scripts/report_rolling_anchor_seeds.py'])
    snapshot = ROOT / 'outputs/dataset_v2/standard_v1/snapshots/history'
    snapshot_hashes = {str(p.relative_to(ROOT)): sha(p) for p in [snapshot / name for name in
                       ['manifest.json', 'labels.parquet', 'sessions.parquet', 'weekly.parquet']]}
    unchanged = {p: sha(ROOT / p) == h for p, h in before.items()}
    assert all(unchanged.values())
    assert all(sha(p) == v['actual'] for p, v in input_results.items())
    result = dict(status='pass', python=sys.version, platform=platform.platform(), pandas=pd.__version__, numpy=np.__version__,
                  input_hashes=input_results, output_hashes=output_results, complete_bindings=binding_results,
                  weekly_rows=len(weekly), full_metrics=28, annual_metrics=168, paired_rows=28,
                  maximum_absolute_numeric_errors=errors, target_unchanged=unchanged,
                  previous_audit_helper_binding=helper_binding,
                  actual_helper_hashes=helper_hashes, helpers_not_in_batch_manifest=[p for p in helpers if (ROOT / p).resolve() not in covered],
                  snapshot_current_hashes=snapshot_hashes,
                  snapshot_files_in_batch_manifest=[p for p in snapshot_hashes if (ROOT / p).resolve() in covered],
                  limits='No training, GPU, original main(), full per-stock replay or historical helper version reconstruction.')
    (HERE / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ['status', 'weekly_rows', 'full_metrics', 'annual_metrics', 'paired_rows',
                                           'maximum_absolute_numeric_errors', 'complete_bindings', 'helpers_not_in_batch_manifest']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
