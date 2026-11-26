"""Prepare KiT research features and evaluate causal holding-period risk baselines."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_dataset_snapshot import read_bars, sha256, usable_bars
from r1111_common import moving_block_bootstrap


ROOT = Path(__file__).resolve().parents[1]
STANDARD = ROOT / 'outputs/dataset_v2/standard_v1'
SNAPSHOT = STANDARD / 'snapshots/history'
B0 = STANDARD / 'scores/research_B0_F0_s42_a1'
WEEKLY = ['ret1', 'hl', 'amount_z20', 'close_pos', 'oc']
COLUMNS = [f'input_{i}' for i in range(30)]


def load_source():
    manifest = json.loads((SNAPSHOT / 'manifest.json').read_text())
    paths = [Path(p) for p in manifest['sources']]
    raw, hfq, universe, calendar = paths
    inputs = manifest['sources'] | {str(SNAPSHOT / p): h for p, h in manifest['files'].items()}
    if any(sha256(Path(p)) != h for p, h in inputs.items()):
        raise ValueError('daily or snapshot input digest differs from standard history')
    symbols = sorted(pd.read_csv(universe).symbol)
    end = pd.Timestamp(manifest['end_exclusive']).tz_localize(None)
    sessions = pd.DatetimeIndex(pd.read_parquet(calendar).trade_date)
    sessions = sessions[sessions < end]
    a, b = read_bars(raw, end, symbols), read_bars(hfq, end, symbols)
    tape = b.loc[usable_bars(b), ['date', 'symbol', 'open', 'high', 'low', 'close']].merge(
        a.loc[usable_bars(a) & a.date.isin(sessions), ['date', 'symbol', 'volume', 'amount']],
        on=['date', 'symbol'], validate='one_to_one').sort_values(['symbol', 'date'])
    assert sessions.is_unique and sessions.is_monotonic_increasing and len(symbols) == 580
    return tape, sessions, symbols, inputs


def risk(tape, sessions, symbols, out):
    opening = tape.pivot(index='date', columns='symbol', values='open').reindex(index=sessions, columns=symbols)
    amount = tape.pivot(index='date', columns='symbol', values='amount').reindex_like(opening)
    returns = np.log(opening).diff()
    rolling = returns.rolling(60, min_periods=40).std()
    ewma = returns.ewm(halflife=10, min_periods=40, ignore_na=False).std().where(rolling.notna())
    liquidity = amount.rolling(60, min_periods=40).median()
    schedule = pd.read_parquet(SNAPSHOT / 'sessions.parquet').set_index('date')
    labels = pd.read_parquet(SNAPSHOT / 'labels.parquet').set_index(['date', 'symbol'])
    rows = []
    for phase, (start, end) in {'validation': ('2018-01-01', '2021-01-08'),
                                'history': ('2021-01-08', '2026-11-03')}.items():
        score_path = B0 / ('validation.parquet' if phase == 'validation' else 'test.parquet')
        if sha256(score_path) != json.loads(score_path.with_suffix('.json').read_text())['scores_sha256']:
            raise ValueError(f'B0 score digest differs for {phase}')
        score_keys = pd.read_parquet(score_path, columns=['date', 'symbol', 'score'])
        availability = score_keys.assign(available=np.isfinite(score_keys.score))
        if availability.groupby(['date', 'symbol']).available.nunique().max() != 1:
            raise ValueError(f'B0 candidate mask differs across checkpoints for {phase}')
        candidate = availability.loc[availability.available, ['date', 'symbol']].drop_duplicates()
        candidate.date = pd.to_datetime(candidate.date)
        expected = 153 if phase == 'validation' else 297
        phase_dates = schedule.loc[schedule.index.to_series().between(start, end, inclusive='left')]
        phase_dates = phase_dates[phase_dates.exit_date.lt(end)]
        assert len(phase_dates) == expected
        for anchor, cols in candidate.groupby('date'):
            if anchor not in phase_dates.index:
                continue
            day = phase_dates.loc[anchor]
            i, j, k = sessions.get_indexer([day.last_session, day.entry_date, day.exit_date])
            assert 0 <= i < j < k
            names = cols.symbol.to_numpy()
            path = returns.iloc[j+1:k+1][names]
            history = returns.iloc[max(0, i-59):i+1][names]
            h = k-j
            block_vol = history.rolling(h).std().iloc[h-1:] if h >= 2 else history.iloc[:0]
            block_ret = history.rolling(h).sum().iloc[h-1:]
            valid = labels.loc[anchor].reindex(names)
            valid_ret = np.log(opening.iloc[k][names] / opening.iloc[j][names])
            np.testing.assert_allclose(valid_ret[valid.valid], valid.ret[valid.valid], atol=1e-12, rtol=0)
            bootstrap_ok = block_vol.count().ge(20)
            lohi = block_ret.loc[:, block_ret.count().ge(20)].quantile([.05, .95]).reindex(columns=names)
            rows.append(pd.DataFrame(dict(phase=phase, date=anchor, symbol=names, holding_sessions=h,
                vol=path.std().where(path.count().eq(h) & valid.valid), terminal=valid.ret,
                rolling=rolling.iloc[i][names], ewma=ewma.iloc[i][names],
                bootstrap=block_vol.mean().where(bootstrap_ok), liq=liquidity.iloc[i][names],
                p05=lohi.iloc[0], p95=lohi.iloc[1])))
    panel = pd.concat(rows, ignore_index=True)
    assert not panel.duplicated(['phase', 'date', 'symbol']).any()
    panel.to_parquet(out / 'risk_rows.parquet', index=False)
    metrics = []
    for (phase, date), group in panel.groupby(['phase', 'date']):
        g = group.dropna(subset=['vol', 'rolling', 'ewma', 'bootstrap', 'liq']).copy()
        terminal = group.dropna(subset=['p05', 'p95', 'terminal'])
        g['bucket'] = (pd.qcut(g['rolling'].rank(method='first'), 3, labels=False)*3
                       + pd.qcut(g.liq.rank(method='first'), 3, labels=False)) if len(g) else []
        for arm in ('rolling', 'ewma', 'bootstrap'):
            within = [sub[arm].corr(sub.vol, method='spearman') for _, sub in g.groupby('bucket')
                      if len(sub) >= 10 and sub[arm].nunique() > 1 and sub.vol.nunique() > 1]
            metrics.append(dict(phase=phase, date=date, arm=arm, candidates=len(group),
                full_path=group.vol.notna().sum(), matched=len(g), interval_n=len(terminal),
                interval_coverage=terminal.terminal.between(terminal.p05, terminal.p95).mean(),
                rankic=g[arm].corr(g.vol, method='spearman') if len(g) >= 10 else np.nan,
                within=np.mean(within) if within else np.nan,
                abs_terminal_rankic=g[arm].corr(g.terminal.abs(), method='spearman') if len(g) >= 10 else np.nan,
                mae=(g[arm]-g.vol).abs().mean()))
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(out / 'risk_weekly.csv', index=False)
    report = metrics.groupby(['phase', 'arm']).mean(numeric_only=True).reset_index()
    report.to_csv(out / 'risk_summary.csv', index=False)
    contrasts = []
    for phase, group in metrics.groupby('phase'):
        for metric in ['rankic', 'within', 'mae', 'abs_terminal_rankic']:
            pivot = group.pivot(index='date', columns='arm', values=metric)
            for arm in ['ewma', 'bootstrap']:
                delta = (pivot[arm] - pivot['rolling']).dropna()
                ci = moving_block_bootstrap(delta.to_numpy(), blocks=(8,))['L8']
                contrasts.append(dict(phase=phase, metric=metric, arm=arm, weeks=len(delta),
                                      delta=delta.mean(), lo=ci['lo'], hi=ci['hi']))
    pd.DataFrame(contrasts).to_csv(out / 'risk_pairs.csv', index=False)
    print(report.to_string(index=False))


def features(tape, sessions, symbols, out):
    weekday_slot = pd.Series(sessions, index=sessions).groupby(sessions.to_period('W-FRI')).cumcount()
    assert weekday_slot.max() < 5
    tape['slot'] = tape.date.map(weekday_slot)
    tape['session_id'] = sessions.get_indexer(tape.date)
    group = tape.groupby('symbol', sort=False)
    prev_close = group.close.shift()
    v = group.volume.transform(lambda x: x.ewm(halflife=5, adjust=False).mean().shift())
    relative = np.log((tape.volume+1)/(v+1))
    continuous = tape.session_id.sub(group.session_id.shift()).eq(1)
    gap = np.log(tape.open/prev_close)
    body = np.log(tape.close/tape.open)
    close_ret = np.log(tape.close/prev_close)
    np.testing.assert_allclose((gap+body)[continuous], close_ret[continuous], rtol=0, atol=1e-12)
    up = np.log(tape.high/tape[['open', 'close']].max(axis=1)).clip(lower=0)
    down = np.log(tape[['open', 'close']].min(axis=1)/tape.low).clip(lower=0)
    clv = ((tape.close-tape.low)/(tape.high-tape.low).replace(0, np.nan)).fillna(.5)
    anchors = pd.read_parquet(SNAPSHOT / 'sessions.parquet').date
    tape['week'] = tape.date.dt.to_period('W-FRI').dt.end_time.dt.normalize()
    weekly = pd.read_parquet(SNAPSHOT / 'weekly.parquet', columns=['date', 'symbol', *WEEKLY])
    wk = tape[['week', 'symbol']].merge(weekly, left_on=['week', 'symbol'], right_on=['date', 'symbol'],
                                      how='left', validate='many_to_one')[WEEKLY].set_axis(tape.index)
    fields = {
        'weekly': wk,
        'daily': pd.DataFrame(dict(ret=close_ret, span=np.log(tape.high/tape.low), relative=relative, clv=clv, gap=gap)),
        'candle': pd.DataFrame(dict(gap=gap, body=body, up=up, down=down, relative=relative)),
    }
    train_cut = anchors.iloc[938]
    files, coverage = {}, {}
    for arm, f in fields.items():
        common = continuous & np.isfinite(fields['daily']).all(axis=1) & np.isfinite(fields['candle']).all(axis=1)
        usable = common & np.isfinite(f).all(axis=1)
        fit_mask = usable & tape.week.le(train_cut)
        if arm == 'weekly':
            fit_mask &= ~tape.loc[usable].duplicated(['week', 'symbol']).reindex(tape.index, fill_value=False)
        fit = f.loc[fit_mask]
        assert not fit.empty
        z = ((f.loc[usable]-fit.mean())/(fit.std(ddof=0)+1e-6)).clip(-8,8)
        if arm == 'weekly':
            identity = tape.loc[z.index, ['week', 'symbol']]
            dedup = ~identity.duplicated()
            cross = z.loc[dedup].groupby(identity.week)
            mean, std = cross.mean().loc[identity.week].set_axis(z.index), cross.std(ddof=0).loc[identity.week].set_axis(z.index)
        else:
            cross = z.groupby(tape.date)
            mean, std = cross.transform('mean'), cross.transform('std', ddof=0)
        z = ((z - mean) / (std+1e-6)).clip(-6,6)
        part = tape.loc[usable, ['week', 'symbol', 'slot']].copy()
        part[list(range(5))] = z.to_numpy(dtype='float32')
        part[5] = np.float32(1)
        packed = part.set_index(['week', 'symbol', 'slot'])[list(range(6))].unstack('slot')
        packed = packed.reindex(columns=pd.MultiIndex.from_product([range(6), range(5)])).swaplevel(axis=1).sort_index(axis=1)
        packed = packed.reindex(pd.MultiIndex.from_product([anchors, symbols], names=['date', 'symbol'])).fillna(0)
        packed.columns = COLUMNS
        path = out / f'{arm}.parquet'
        packed.reset_index().to_parquet(path, index=False)
        files[str(path)] = sha256(path)
        coverage[arm] = dict(observed_sessions=int(usable.sum()), mean=fit.mean().tolist(), std=fit.std(ddof=0).tolist())
    assert coverage['daily']['observed_sessions'] == coverage['candle']['observed_sessions']
    (out/'feature_manifest.json').write_text(json.dumps(dict(files=files, fit_through=str(train_cut.date()), arms=coverage), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['risk', 'features'])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tape, sessions, symbols, inputs = load_source()
    inputs[str(Path(__file__).resolve())] = sha256(Path(__file__))
    if args.stage == 'risk':
        for name in ['validation', 'test']:
            path = B0 / f'{name}.parquet'
            inputs[str(path)] = sha256(path)
    (args.out / f'{args.stage}_inputs.json').write_text(json.dumps(inputs, indent=2))
    {'risk': risk, 'features': features}[args.stage](tape, sessions, symbols, args.out)
