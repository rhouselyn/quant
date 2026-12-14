"""As-of, stock-specific capacity. Scenario masks do not consume future fills or returns."""
import numpy as np
import pandas as pd

SCENARIOS = ('LIQUID', 'THIN', 'COOL', 'HOT')
MODES = ('names','uniform')


def screen(day, main, extra, amount, close):
    if any(len(s) != 10 or len(set(s)) != 10 for s in (main, extra)):
        raise ValueError('expected two lists of ten stocks')
    if not amount.index.equals(close.index) or not amount.index.is_monotonic_increasing or not amount.index.is_unique:
        raise ValueError('mismatched observation dates')
    basket = sorted(set(main) | set(extra))
    # Discard later rows before any filling, ranking or rolling calculation.
    bars = amount.loc[:day, basket].tail(20).fillna(0.)
    prices = close.loc[:day, basket].ffill().tail(21)
    if len(bars) != 20 or len(prices) != 21:
        raise ValueError('need 21 prior sessions')
    if (bars < 0.).any().any() or not np.isfinite(bars.values).all():
        raise ValueError('unusable turnover')
    if (prices <= 0.).any().any() or not np.isfinite(prices.values).all():
        raise ValueError('missing price history')
    flow = bars.median().to_dict()
    move = (prices.iloc[-1]/prices.iloc[0]-1.).to_dict()
    liquidity = lambda s: (-float(flow[s]), s)
    momentum = lambda s: (float(move[s]), s)
    front = sorted(main, key=liquidity)[4]
    slow = sorted(main, key=momentum)[4]
    rows = []
    for s in basket:
        large, low = liquidity(s) <= liquidity(front), momentum(s) <= momentum(slow)
        rows.append(dict(date=day, through=bars.index[-1], start=prices.index[0], symbol=s,
                         p6=s in main, t2=s in extra, amount=flow[s], move=move[s],
                         amount_cut=front, move_cut=slow, LIQUID=large, THIN=not large, COOL=low, HOT=not low))
    for k in SCENARIOS:
        assert sum(row[k] for row in rows if row['p6']) == 5
    return rows


def shorten(positions, table, scenario):
    if scenario not in SCENARIOS+('HALF',):
        raise ValueError('unsupported borrowing scenario')
    columns = ['date','arm','side','symbol','target']
    if (positions.duplicated(columns[:-1]).any() or not positions.side.isin([1,-1]).all()
          or not np.isfinite(positions.target).all() or not positions.target.gt(0).all()):
        raise ValueError('invalid proposed weights')
    base = positions[columns].copy().reset_index(drop=True)
    short = base.side.eq(-1)
    primary = base.pivot_table(index=['date','arm'], columns='side', values='target', aggfunc='sum',
                               fill_value=0.).reindex(columns=[1,-1], fill_value=0.)
    np.testing.assert_allclose(primary.sum(axis=1), 1., atol=1.e-12, rtol=0.)
    total = primary.rename(columns={1:'buy',-1:'sell'})
    names = base.copy()
    if scenario == 'HALF':
        names.loc[short, 'target'] *= .5
    else:
        code = ['date','symbol']
        known = table.set_index(code)[scenario]
        idx = pd.MultiIndex.from_frame(base.loc[short, code])
        allowed = known.reindex(idx)
        if not known.index.is_unique or allowed.isna().any() or not known.isin([True,False]).all():
            raise ValueError('missing locate decision')
        names.loc[short, 'target'] *= allowed.to_numpy(dtype=float)
    amount = names.loc[short].groupby(['date','arm']).target.sum().reindex(total.index, fill_value=0.)
    buy, sell = total.buy, total.sell
    part = amount.div(sell.where(sell.gt(0.))).fillna(1.)
    remaining = (buy - (sell - amount)).where(buy.ge(sell), buy * part)
    ratio = remaining.div(buy.where(buy.gt(0.))).fillna(1.)
    def broadcast(weight):
        return weight.reindex(pd.MultiIndex.from_frame(base[['date','arm']])).to_numpy()
    names.loc[~short,'target'] *= broadcast(ratio)[~short]
    uniform = names.copy()
    uniform.loc[short, 'target'] = base.loc[short, 'target'] * broadcast(part)[short]
    checks = total.assign(after_buy=remaining,after_sell=amount,fraction=part)
    if ((remaining-amount)*(buy-sell) < -1.e-12).any():
        raise ValueError('unintended reversal')
    for frame in (names, uniform):
        if not np.isfinite(frame.target).all() or (frame.target < 0.).any() or (frame.target-base.target > 1.e-12).any():
            raise ValueError('capacity increased an order')
        actual = frame.groupby(['date','arm','side']).target.sum().unstack().reindex(
            index=checks.index, columns=[1,-1],fill_value=0.).fillna(0.)
        np.testing.assert_allclose(actual.to_numpy(), checks[['after_buy','after_sell']].to_numpy(),
                                   atol=1.e-12, rtol=0.)
    return names, uniform, checks.reset_index()
