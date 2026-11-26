"""Weekly long-only prototype; scores never use forward returns for selection."""
import numpy as np
import pandas as pd


def prepare_groups(pred):
    """Sort each period once so repeated Top-N backtests reuse the same ordering.

    Returns ``(date, symbols, log_returns)`` with symbols ordered by score
    descending (ties broken by symbol) and periods without any realised return
    dropped.  Pure memoisation of the per-date work in the backtests.
    """
    groups = []
    for date, group in pred.groupby('date', sort=True):
        g = group[np.isfinite(group.score)].sort_values(['score', 'symbol'], ascending=[False, True])
        if g.empty or not np.isfinite(g.realized_return).any():
            continue
        groups.append((date, g.symbol.tolist(), g.realized_return.to_numpy(dtype=float)))
    return groups


def performance(returns, periods_per_year=52):
    r = np.asarray(returns, dtype=float)
    if not len(r):
        return dict(final_equity=1., total_return=0., annualized_return=0., sharpe=0., max_drawdown=0.)
    equity = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.r_[1., equity])[1:]
    std = np.std(r, ddof=1) if len(r) > 1 else 0.
    return dict(final_equity=float(equity[-1]), total_return=float(equity[-1]-1),
                annualized_return=float(equity[-1]**(periods_per_year/len(r))-1),
                sharpe=float(np.mean(r)/std*np.sqrt(periods_per_year)) if std > 1e-12 else 0.,
                max_drawdown=float(np.min(equity/peak-1)))


def long_only_backtest(pred, top_n=20, cost_bps=10., periods_per_year=52, groups=None,
                       execution='close_to_close_proxy'):
    """Equal-weight Top-N vs universe. Rebalance cost uses buy+sell notional.

    Input returns are logs; convert to simple returns before aggregation.
    Missing returns are marked flat, counted and disclosed (no filtering of
    candidates by future return availability). No terminal liquidation.
    Close-to-close accounting is a research proxy, not next-open execution.
    ``groups`` may carry the output of :func:`prepare_groups` to skip the
    per-period sort when sweeping many N on the same predictions.

    When ``pred`` carries a boolean ``tradable`` column (Monday-open label
    mode), names not fillable at the entry open — suspended or gapping to
    limit-up — are excluded from both the Top-N book and the equal-weight
    benchmark for that period, i.e. the benchmark is the investable universe.
    """
    top_n = int(top_n)
    if top_n < 1 or cost_bps < 0:
        raise ValueError('top_n must be positive and costs nonnegative')
    entry_filter = None
    if groups is None and 'tradable' in pred.columns:
        pred = pred[pred.tradable.fillna(False)]
        entry_filter = 'entries require a fillable open (present, gap below board limit-up)'
    previous, previous_benchmark = {}, {}
    rows = []
    for date, names_all, logret in (groups if groups is not None else prepare_groups(pred)):
        ret = np.expm1(logret)
        returns = {s: (float(r) if np.isfinite(r) else 0.) for s, r in zip(names_all, ret)}
        names = names_all[:top_n]
        weights = {s: 1/len(names) for s in names}
        bench = {s: 1/len(names_all) for s in names_all}
        def step(target, prev):
            buys = sum(max(target.get(s,0)-prev.get(s,0),0) for s in set(target)|set(prev))
            sells = sum(max(prev.get(s,0)-target.get(s,0),0) for s in set(target)|set(prev))
            turnover = buys+sells
            gross = sum(w*returns.get(s,0) for s,w in target.items())
            cost = turnover*cost_bps/10000
            net = (1-cost)*(1+gross)-1
            drift = {s: w*(1+returns.get(s,0))/(1+gross) for s,w in target.items()}
            return gross, net, turnover, drift
        gross,net,turnover,previous = step(weights,previous)
        b_gross,benchmark,_,previous_benchmark = step(bench,previous_benchmark)
        missing = int(np.sum(~np.isfinite(ret[:len(names)])))
        rows.append(dict(date=date,long_gross_return=gross,long_net_return=net,
                         benchmark_gross_return=b_gross,benchmark_net_return=benchmark,
                         long_turnover=turnover,
                         long_missing_returns=missing,long_holdings=len(names)))
    curve = pd.DataFrame(rows)
    if curve.empty:
        raise ValueError('No valid periods for long-only evaluation')
    curve['long_gross_equity']=(1+curve.long_gross_return).cumprod()
    curve['long_net_equity']=(1+curve.long_net_return).cumprod()
    curve['benchmark_gross_equity']=(1+curve.benchmark_gross_return).cumprod()
    curve['benchmark_net_equity']=(1+curve.benchmark_net_return).cumprod()
    curve['long_relative_equity']=curve.long_net_equity/curve.benchmark_net_equity
    excess = curve.long_net_return-curve.benchmark_net_return
    metrics = dict(top_n=top_n, net=performance(curve.long_net_return,periods_per_year),
                   benchmark=performance(curve.benchmark_net_return,periods_per_year),
                   relative_return=float(curve.long_relative_equity.iloc[-1]-1),
                   excess_mean=float(excess.mean()),
                   mean_turnover=float(curve.long_turnover.mean()),
                   missing_held_returns=int(curve.long_missing_returns.sum()),
                   periods=len(curve),cost_bps=float(cost_bps),
                   execution=execution,
                   **(dict(entry_filter=entry_filter) if entry_filter else {}),
                   missing_policy='mark_flat_and_count', terminal_liquidation=False)
    return curve,metrics


def hold_target_backtest(pred, target_n=20, top_k=150, cost_bps=10., periods_per_year=52, groups=None):
    """Fixed-size long hold: exactly ``target_n`` names, sell only when dropped
    out of the universe Top-``top_k``.

    The book is bought equal-weight at the first period.  Afterwards a name is
    kept (weights drift with its own return, no re-equal-weighting) while it
    stays inside the Top-``top_k`` pool; names leaving the pool are sold and the
    proceeds buy the highest-scored not-yet-held names until the book is back to
    ``target_n``.  Turnover therefore only reflects pool exits, not mechanical
    rebalancing.  Same accounting conventions as ``long_only_backtest`` (log
    inputs -> simple returns, missing returns flat and counted, close-to-close
    proxy, no terminal liquidation).  ``groups`` may carry the output of
    :func:`prepare_groups` to skip the per-period sort when sweeping many K.
    """
    target_n, top_k = int(target_n), int(top_k)
    if target_n < 1 or top_k < target_n or cost_bps < 0:
        raise ValueError('need 1 <= target_n <= top_k and nonnegative costs')
    holdings, cash = {}, 1.
    previous_benchmark = {}
    rows = []
    for date, names_all, logret in (groups if groups is not None else prepare_groups(pred)):
        pool = names_all[:top_k]
        pool_set = set(pool)
        observed = dict(zip(names_all, np.expm1(logret)))
        returns = {s: float(r) if np.isfinite(r) else 0. for s, r in observed.items()}
        # Sell names that left the Top-K pool; keep everything else untouched.
        exits = [s for s in holdings if s not in pool_set]
        sold = sum(holdings.pop(s) for s in exits)
        cash += sold
        # Refill to exactly target_n, best-scored pool names first.
        slots = target_n - len(holdings)
        entries = [s for s in pool if s not in holdings][:max(slots, 0)]
        bought = 0.
        if entries:
            alloc = cash/len(entries)
            for s in entries:
                holdings[s] = alloc
            bought, cash = cash, 0.
        turnover = sold + bought
        gross = sum(w*returns.get(s, 0.) for s, w in holdings.items())
        cost = turnover*cost_bps/10000
        net = (1-cost)*(1+gross)-1
        scale = 1+gross
        holdings = {s: w*(1+returns.get(s, 0.))/scale for s, w in holdings.items()}
        cash = cash/scale
        # Benchmark: equal-weight universe, rebalanced weekly with drift.
        bench = {s: 1/len(names_all) for s in names_all}
        b_turn = sum(max(bench.get(s, 0)-previous_benchmark.get(s, 0), 0)
                     for s in set(bench) | set(previous_benchmark))
        b_turn += sum(max(previous_benchmark.get(s, 0)-bench.get(s, 0), 0)
                      for s in set(bench) | set(previous_benchmark))
        b_gross = sum(w*returns.get(s, 0) for s, w in bench.items())
        benchmark = (1-b_turn*cost_bps/10000)*(1+b_gross)-1
        previous_benchmark = {s: w*(1+returns.get(s, 0))/(1+b_gross) for s, w in bench.items()}
        missing = sum(not np.isfinite(observed.get(s, np.nan)) for s in holdings)
        rows.append(dict(date=date, long_gross_return=gross, long_net_return=net,
                         benchmark_gross_return=b_gross, benchmark_net_return=benchmark,
                         long_turnover=turnover,
                         long_missing_returns=missing, long_holdings=len(holdings),
                         long_cash=cash))
    curve = pd.DataFrame(rows)
    if curve.empty:
        raise ValueError('No valid periods for hold-target evaluation')
    curve['long_gross_equity'] = (1+curve.long_gross_return).cumprod()
    curve['long_net_equity'] = (1+curve.long_net_return).cumprod()
    curve['benchmark_gross_equity'] = (1+curve.benchmark_gross_return).cumprod()
    curve['benchmark_net_equity'] = (1+curve.benchmark_net_return).cumprod()
    curve['long_relative_equity'] = curve.long_net_equity/curve.benchmark_net_equity
    excess = curve.long_net_return-curve.benchmark_net_return
    metrics = dict(target_n=target_n, top_k=top_k, net=performance(curve.long_net_return, periods_per_year),
                   benchmark=performance(curve.benchmark_net_return, periods_per_year),
                   relative_return=float(curve.long_relative_equity.iloc[-1]-1),
                   excess_mean=float(excess.mean()),
                   mean_turnover=float(curve.long_turnover.mean()),
                   mean_holdings=float(curve.long_holdings.mean()),
                   mean_cash=float(curve.long_cash.mean()),
                   missing_held_returns=int(curve.long_missing_returns.sum()),
                   periods=len(curve), cost_bps=float(cost_bps),
                   execution='close_to_close_proxy',
                   missing_policy='mark_flat_and_count', terminal_liquidation=False)
    return curve, metrics


def hold_short_target_backtest(pred, target_n=20, top_k=150, cost_bps=10., periods_per_year=52, groups=None):
    """Fixed-size short hold: short exactly ``target_n`` worst-scored names,
    cover only when a name rises out of the Bottom-``top_k`` pool.

    Mirror of :func:`hold_target_backtest` on the losing end of the ranking.
    The book is shorted equal-weight at the first period; a name is kept
    while it stays inside the Bottom-``top_k`` pool; names leaving the pool
    are covered and the proceeds short the worst-scored not-yet-held names
    until the book is back to ``target_n``.  Same accounting conventions as
    ``hold_target_backtest`` (log inputs -> simple returns, missing returns
    flat and counted, close-to-close proxy, no terminal liquidation).

    NOTE (2026-11-08, ledger 26.11): the ``1 - r`` drift on line 229 is NOT
    the physical drift of a short notional (that would be ``1 + r``).  It is
    abstract bookkeeping that keeps ``sum(holdings) + cash == 1`` given
    ``gross = -sum(w*r)``, and it *implicitly* re-levers the short book back
    to full notional each week.  This function does use ``np.expm1`` (line
    209), so it does NOT have the log/simple bug found in
    ``scripts/skipfill_short.py``.  Verified on the frozen 3seed ledger:
    replacing ``1-r`` with the physically correct ``1+r`` PLUS an explicit
    weekly re-lever PLUS full L1 turnover moves short-only annualised return
    by <0.3pp and combo Sharpe by <0.04 at 10/20/30bps
    (``outputs/overnight_20261108/z15_fix_design.json``).  Simply flipping
    the sign WITHOUT the re-lever is wrong: the book auto-delevers to ~8%
    notional.  Kept as-is to preserve historical comparability of the many
    dashboards/scripts that import this function.
    """
    target_n, top_k = int(target_n), int(top_k)
    if target_n < 1 or top_k < target_n or cost_bps < 0:
        raise ValueError('need 1 <= target_n <= top_k and nonnegative costs')
    holdings, cash = {}, 1.
    rows = []
    for date, names_all, logret in (groups if groups is not None else prepare_groups(pred)):
        worst_first = names_all[::-1]            # names_all sorted best-first
        pool = worst_first[:top_k]
        pool_set = set(pool)
        observed = dict(zip(names_all, np.expm1(logret)))
        returns = {s: float(r) if np.isfinite(r) else 0. for s, r in observed.items()}
        # Cover names that left the Bottom-K pool; keep everything else.
        exits = [s for s in holdings if s not in pool_set]
        sold = sum(holdings.pop(s) for s in exits)
        cash += sold
        # Refill to exactly target_n, worst-scored pool names first.
        slots = target_n - len(holdings)
        entries = [s for s in pool if s not in holdings][:max(slots, 0)]
        bought = 0.
        if entries:
            alloc = cash/len(entries)
            for s in entries:
                holdings[s] = alloc
            bought, cash = cash, 0.
        turnover = sold + bought
        gross = -sum(w*returns.get(s, 0.) for s, w in holdings.items())
        cost = turnover*cost_bps/10000
        net = (1-cost)*(1+gross)-1
        scale = 1+gross
        holdings = {s: w*(1-returns.get(s, 0.))/scale for s, w in holdings.items()}
        cash = cash/scale
        missing = sum(not np.isfinite(observed.get(s, np.nan)) for s in holdings)
        rows.append(dict(date=date, short_gross_return=gross, short_net_return=net,
                         short_turnover=turnover, short_missing_returns=missing,
                         short_holdings=len(holdings), short_cash=cash))
    curve = pd.DataFrame(rows)
    if curve.empty:
        raise ValueError('No valid periods for short hold-target evaluation')
    curve['short_gross_equity'] = (1+curve.short_gross_return).cumprod()
    curve['short_net_equity'] = (1+curve.short_net_return).cumprod()
    metrics = dict(target_n=target_n, top_k=top_k,
                   net=performance(curve.short_net_return, periods_per_year),
                   mean_turnover=float(curve.short_turnover.mean()),
                   mean_holdings=float(curve.short_holdings.mean()),
                   missing_held_returns=int(curve.short_missing_returns.sum()),
                   periods=len(curve), cost_bps=float(cost_bps),
                   execution='close_to_close_proxy',
                   missing_policy='mark_flat_and_count', terminal_liquidation=False)
    return curve, metrics


def hold_topk_backtest(pred, top_k=70, cost_bps=10., periods_per_year=52, groups=None):
    """Hold-while-ranked Top-K: keep a name while it stays in the universe Top-K.

    Names still inside the Top-K are left untouched (weights drift with their own
    returns, no re-equal-weighting); names dropping out are sold and the proceeds
    are split equally among the new entrants. Turnover therefore only reflects
    ranking-driven replacements, not mechanical rebalancing. Same accounting
    conventions as ``long_only_backtest`` (log inputs -> simple returns, missing
    returns flat and counted, close-to-close proxy, no terminal liquidation).
    ``groups`` may carry the output of :func:`prepare_groups` to skip the
    per-period sort when sweeping many K on the same predictions.
    """
    top_k = int(top_k)
    if top_k < 1 or cost_bps < 0:
        raise ValueError('top_k must be positive and costs nonnegative')
    holdings, cash = {}, 1.
    previous_benchmark = {}
    rows = []
    for date, names_all, logret in (groups if groups is not None else prepare_groups(pred)):
        pool = names_all[:top_k]
        pool_set = set(pool)
        observed = dict(zip(names_all, np.expm1(logret)))
        returns = {s: float(r) if np.isfinite(r) else 0. for s,r in observed.items()}
        # Drop names that left the Top-K, keep the rest exactly as they are.
        exits = [s for s in holdings if s not in pool_set]
        sold = sum(holdings.pop(s) for s in exits)
        cash += sold
        entries = [s for s in pool if s not in holdings]
        bought = 0.
        if entries:
            alloc = cash/len(entries)
            for s in entries:
                holdings[s] = alloc
            bought, cash = cash, 0.
        turnover = sold + bought
        gross = sum(w*returns.get(s, 0.) for s, w in holdings.items())
        cost = turnover*cost_bps/10000
        net = (1-cost)*(1+gross)-1
        scale = 1+gross
        holdings = {s: w*(1+returns.get(s, 0.))/scale for s, w in holdings.items()}
        cash = cash/scale
        # Benchmark: equal-weight universe, rebalanced weekly with drift.
        bench = {s: 1/len(names_all) for s in names_all}
        b_turn = sum(max(bench.get(s, 0)-previous_benchmark.get(s, 0), 0)
                     for s in set(bench) | set(previous_benchmark))
        b_turn += sum(max(previous_benchmark.get(s, 0)-bench.get(s, 0), 0)
                      for s in set(bench) | set(previous_benchmark))
        b_gross = sum(w*returns.get(s, 0) for s, w in bench.items())
        benchmark = (1-b_turn*cost_bps/10000)*(1+b_gross)-1
        previous_benchmark = {s: w*(1+returns.get(s, 0))/(1+b_gross) for s, w in bench.items()}
        missing = sum(not np.isfinite(observed.get(s, np.nan)) for s in holdings)
        rows.append(dict(date=date, long_gross_return=gross, long_net_return=net,
                         benchmark_gross_return=b_gross, benchmark_net_return=benchmark,
                         long_turnover=turnover,
                         long_missing_returns=missing, long_holdings=len(holdings),
                         long_cash=cash))
    curve = pd.DataFrame(rows)
    if curve.empty:
        raise ValueError('No valid periods for hold-TopK evaluation')
    curve['long_gross_equity'] = (1+curve.long_gross_return).cumprod()
    curve['long_net_equity'] = (1+curve.long_net_return).cumprod()
    curve['benchmark_gross_equity'] = (1+curve.benchmark_gross_return).cumprod()
    curve['benchmark_net_equity'] = (1+curve.benchmark_net_return).cumprod()
    curve['long_relative_equity'] = curve.long_net_equity/curve.benchmark_net_equity
    excess = curve.long_net_return-curve.benchmark_net_return
    metrics = dict(top_k=top_k, net=performance(curve.long_net_return, periods_per_year),
                   benchmark=performance(curve.benchmark_net_return, periods_per_year),
                   relative_return=float(curve.long_relative_equity.iloc[-1]-1),
                   excess_mean=float(excess.mean()),
                   mean_turnover=float(curve.long_turnover.mean()),
                   mean_holdings=float(curve.long_holdings.mean()),
                   mean_cash=float(curve.long_cash.mean()),
                   missing_held_returns=int(curve.long_missing_returns.sum()),
                   periods=len(curve), cost_bps=float(cost_bps),
                   execution='close_to_close_proxy',
                   missing_policy='mark_flat_and_count', terminal_liquidation=False)
    return curve, metrics
