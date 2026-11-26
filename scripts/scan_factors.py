"""Offline factor scan for the weekly 580-stock panel.

Builds candidate factors that are NOT in the current 30-feature training set,
then verifies each on the same panel the trained run used
(``data/sw_580_observed_features_2014_path30/weekly.parquet``):

* per-date cross-sectional Spearman RankIC vs next-week ``target``;
  reported for the full period and the out-of-sample test window
  (date index >= ``--valid-end``).
* Fama-MacBeth rank regression in the test window,
  rank(target) ~ rank(model_score) + rank(candidate): the t-stat of the
  candidate coefficient measures incremental signal beyond the trained model.
* redundancy: max |rank corr| against the strongest existing features.

Usage:  python scripts/scan_factors.py [--run <ens run>]
Writes  outputs/factor_scan/factor_scan.csv and prints the ranked table.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


EXISTING = ['ret1', 'ret2', 'ret5', 'ret10', 'ret20', 'ret60', 'oc', 'hl',
            'close_pos', 'vol5', 'vol20', 'vol60', 'mom5', 'mom20', 'mom60',
            'vlog', 'vchg', 'volume_z5', 'volume_z20', 'volume_z60',
            'range5', 'range20', 'range60', 'amount_z20',
            'd_on', 'd_in', 'dfront', 'd_onn', 'd_back', 'd_mon']


def build_candidates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(['symbol', 'date']).copy()
    mkt = df.groupby('date')['ret1'].transform('mean')
    df['mkt_dev'] = df['ret1'] - mkt
    gc = df.groupby('symbol', group_keys=False)
    MD = df['mkt_dev']

    # --- momentum family (skip-1 to stay orthogonal to reversal) -------------
    df['ret12_1'] = gc['close'].transform(lambda s: np.log(s).diff(12) - np.log(s).diff(1))
    df['ret26_1'] = gc['close'].transform(lambda s: np.log(s).diff(26) - np.log(s).diff(1))
    df['ret52_1'] = gc['close'].transform(lambda s: np.log(s).diff(52) - np.log(s).diff(1))
    # --- lottery / MAX effect -------------------------------------------------
    df['max4'] = gc['ret1'].transform(lambda s: s.rolling(4).max())
    df['max8'] = gc['ret1'].transform(lambda s: s.rolling(8).max())
    # --- 52-week high proximity ------------------------------------------------
    df['hi52'] = df['close'] / gc['high'].transform(lambda s: s.rolling(52).max())
    df['hi26'] = df['close'] / gc['high'].transform(lambda s: s.rolling(26).max())
    # --- volatility structure ---------------------------------------------------
    df['volratio_5_60'] = df['vol5'] / (df['vol60'] + 1e-12)
    df['volratio_20_60'] = df['vol20'] / (df['vol60'] + 1e-12)
    df['skew20'] = gc['ret1'].transform(lambda s: s.rolling(20).skew())
    df['kurt20'] = gc['ret1'].transform(lambda s: s.rolling(20).kurt())
    # --- beta / idio vol vs equal-weight market ----------------------------------
    # vectorised within-symbol rolling sums of ret1*mkt_dev and mkt_dev^2
    cross = df['ret1'] * MD
    mom_dev = cross.groupby(df['symbol']).transform(lambda s: s.rolling(26).sum())
    var_dev = (MD * MD).groupby(df['symbol']).transform(lambda s: s.rolling(26).sum())
    df['beta26'] = mom_dev / (var_dev + 1e-12)
    df['resid'] = df['ret1'] - df['beta26'].shift(1) * MD   # shift(1): beta known ex ante
    df['ivol20'] = gc['resid'].transform(lambda s: s.rolling(20).std())
    # --- liquidity / Amihud --------------------------------------------------------
    am = np.log1p(df['amount'].clip(lower=0))
    df['amihud20'] = (df['ret1'].abs() / (am + 6)).groupby(df['symbol']) \
        .transform(lambda s: s.rolling(20).mean())
    df['amount_z60'] = gc['amount'].transform(
        lambda s: (np.log1p(s) - np.log1p(s).rolling(60).mean()) /
        (np.log1p(s).rolling(60).std() + 1e-6))
    # --- volume trend -----------------------------------------------------------------
    df['vchg10'] = gc['vchg'].transform(lambda s: s.rolling(10).sum())
    # --- price-volume coupling (rolling pearson of ret1 vs log volume) ---------------
    xy = (df['ret1'] * df['vlog'])
    exy = xy.groupby(df['symbol']).transform(lambda s: s.rolling(26).mean())
    ex = df['ret1'].groupby(df['symbol']).transform(lambda s: s.rolling(26).mean())
    ey = df['vlog'].groupby(df['symbol']).transform(lambda s: s.rolling(26).mean())
    cov = exy - ex * ey
    v1 = ((df['ret1'] ** 2).groupby(df['symbol']).transform(lambda s: s.rolling(26).mean()) - ex ** 2).clip(lower=1e-12)
    v2 = ((df['vlog'] ** 2).groupby(df['symbol']).transform(lambda s: s.rolling(26).mean()) - ey ** 2).clip(lower=1e-12)
    df['pvcorr26'] = cov / np.sqrt(v1 * v2)
    # --- range slope & smooth position -----------------------------------------------
    df['rangeslope'] = df['range20'] / (df['range60'] + 1e-12)
    df['close_pos4'] = gc['close_pos'].transform(lambda s: s.rolling(4).mean())
    df['oc4'] = gc['oc'].transform(lambda s: s.rolling(4).mean())
    # --- in-week reversal shape: ret1 * (-oc) interaction ------------------------------
    df['oc_rev'] = df['ret1'] - df['oc']
    return df.replace([np.inf, -np.inf], np.nan)


CANDS = ['ret12_1', 'ret26_1', 'ret52_1', 'max4', 'max8', 'hi52', 'hi26',
         'volratio_5_60', 'volratio_20_60', 'skew20', 'kurt20',
         'beta26', 'ivol20', 'amihud20', 'amount_z60', 'vchg10', 'pvcorr26',
         'rangeslope', 'close_pos4', 'oc4', 'oc_rev']
DIRECT_SIGN = {  # expected IC sign, used to reject sign-flipping results
    'ret12_1': -1, 'ret26_1': -1, 'ret52_1': +1,
    'max4': -1, 'max8': -1, 'hi52': +1, 'hi26': +1,
    'volratio_5_60': -1, 'volratio_20_60': -1,
    'skew20': -1, 'kurt20': -1, 'beta26': -1, 'ivol20': -1,
    'amihud20': -1, 'amount_z60': -1, 'vchg10': -1, 'pvcorr26': +1,
    'rangeslope': -1, 'close_pos4': -1, 'oc4': -1, 'oc_rev': +1,
}

REFERENCE = ['ret1', 'mom20', 'vol20', 'volume_z20', 'range20', 'd_in', 'd_back', 'd_mon']


def per_date_ic(pred: pd.DataFrame, factor: str) -> float:
    ics = []
    for _, grp in pred.dropna(subset=[factor, 'target']).groupby('date'):
        if len(grp) < 30:
            continue
        ic = grp[factor].rank().corr(grp['target'].rank())
        if np.isfinite(ic):
            ics.append(ic)
    return float(np.mean(ics)) if ics else float('nan')


def fm_rank_t(pred: pd.DataFrame, factor: str) -> tuple[float, float]:
    """Fama-MacBeth OLS on ranks: rank(target) ~ rank(score) + rank(factor)."""
    coefs = []
    for _, grp in pred.dropna(subset=[factor, 'target', 'score']).groupby('date'):
        if len(grp) < 60:
            continue
        x = np.column_stack([np.ones(len(grp)), grp['score'].rank(pct=True).to_numpy(),
                             grp[factor].rank(pct=True).to_numpy()])
        y = grp['target'].rank(pct=True).to_numpy()
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            continue
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        coefs.append(coef[2])
    if len(coefs) < 10:
        return float('nan'), 0
    a = np.asarray(coefs)
    return float(a.mean()), float(a.mean() / (a.std(ddof=1) / np.sqrt(len(a)) + 1e-12))


def max_rank_corr(df: pd.DataFrame, factor: str, others: list[str]) -> tuple[str, float]:
    best, bestv = '—', 0.
    for o in others:
        corr = df[[factor, o]].corr(method='spearman').iloc[0, 1]
        if np.isfinite(corr) and abs(corr) > bestv:
            bestv, best = abs(corr), o
    return best, bestv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='real_hierarchical_580_fri_path30_2014_ens15')
    ap.add_argument('--valid-end', type=int, default=530)
    args = ap.parse_args()

    cache = Path('data/sw_580_observed_features_2014_path30/weekly.parquet')
    df = pd.read_parquet(cache)
    df = build_candidates(df)
    per = df[['date', 'symbol', 'target'] + CANDS + EXISTING + REFERENCE].copy()
    per['_idx'] = pd.factorize(pd.to_datetime(per['date']))[0]
    test = per[per['_idx'] >= args.valid_end]
    valid = per[(per['_idx'] >= 398) & (per['_idx'] < args.valid_end)]

    preds = pd.read_parquet(Path('outputs') / args.run / 'predictions.parquet')
    preds['date'] = pd.to_datetime(preds['date'])
    joined = test.merge(preds[['date', 'symbol', 'score']], on=['date', 'symbol'], how='left')

    out_path = Path('outputs/factor_scan'); out_path.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in CANDS:
        name_corr, red = max_rank_corr(per, f, EXISTING)
        ic_full = per_date_ic(per, f)
        ic_valid = per_date_ic(valid, f)
        ic_test = per_date_ic(test, f)
        beta, tstat = fm_rank_t(joined, f)
        ok = DIRECT_SIGN.get(f, 0) * ic_full > 0   # sign matches prior?
        rows.append(dict(factor=f, full_ic=round(ic_full, 4), valid_ic=round(ic_valid, 4),
                         test_ic=round(ic_test, 4), test_fm_beta=round(beta, 4),
                         test_fm_t=round(tstat, 2), sign_ok=bool(ok),
                         max_corr_with=name_corr, max_corr=round(red, 3)))
    res = pd.DataFrame(rows).sort_values('test_fm_t', key=abs, ascending=False)
    res.to_csv(out_path / 'factor_scan.csv', index=False)
    print(res.to_string(index=False))
    with open(out_path / 'factor_scan.json', 'w', encoding='utf-8') as fp:
        json.dump(rows, fp, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
