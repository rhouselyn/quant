"""Weekly live pipeline: refresh data -> build cache -> fused score -> buffered book.

Run it after Friday's close (or over the weekend).  Steps:

  1. anchor = the most recent Friday on/before today.
  2. Yahoo refresh of the 580 universe into data/sw_file_20/raw_2004
     (skips files already reaching the anchor).
  3. Completeness gate: >=95% of names must have a bar on the anchor Friday;
     otherwise the pipeline stops without predicting.
  4. Rebuild the weekly cache into data/_live_build_<anchor> with the recorded
     prepare_command (n_weeks = #Fridays from 2004-01-02 to anchor), verify
     against the previous live cache when one exists, then swap it in
     as data/live_580_fri_path30 (previous copy kept as *_prev).
  5. Score the newest bar with the fused ensemble (N runs x best+/-1 epochs,
     per-bar cross-sectional z at both layers).  Every z is computed within one
     bar across stocks, so nothing from a future bar can enter it.
  6. Long side: buffered Top-20 within Top-100 (deploy buffer per §21.7).
     Short side: §21.8 skip-and-fill — pool = two most-liquid amount quintiles
     (q4+q5), entries ranked by score ascending and filtered by the quarter's
     margin-eligibility list (data/margin_eligibility/<Q>.json), exit circle =
     pool bottom-30 or losing eligibility.  Holdings persist until a rule
     breaks; freed cash is spread over the new entries (顺延补位).
  7. Size both legs to equal weight in tradable lots (100 shares, 200 for
     STAR) against the account in outputs/live_sizing.json (default ¥500k,
     dollar-neutral legs, margin_rate 0.8 — see quant_mvp/sizing.py), and
     write
       live_book_<anchor>.csv        keep/buy/sell actions + weights + lots
       live_book_<anchor>.json       same as JSON + fusion + sizing diagnostics
       live_state.json               holdings carried into the next week

Weekend gate: outside Sat/Sun the run only reports what it would do; pass
--force to run anyway (a Friday-evening run needs the anchor bar to be published).

Usage:
  python scripts/live_pipeline.py                 # weekend run
  python scripts/live_pipeline.py --force         # run any day
  python scripts/live_pipeline.py --no-download   # reuse existing raw/cache
"""
import argparse
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from quant_mvp.live_score import score_fused, score_fused_multi  # noqa: E402

LIVE_CACHE = Path('data/live_580_fri_path30')
RAW_DIR = Path('data/sw_file_20/raw_2004')
DEFAULT_RUNS = [
    'outputs/real_hierarchical_580_monopen_attnenc_d128h4_livev',
    'outputs/real_hierarchical_580_monopen_attnenc_d128h4_livev_s43',
    'outputs/real_hierarchical_580_monopen_attnenc_d128h4_livev_s44',
    'outputs/real_hierarchical_580_monopen_attnenc_d128h4_livev_s45',
    'outputs/real_hierarchical_580_monopen_attnenc_d128h4_livev_s46',
]
STATE = Path('outputs/live_state.json')


def last_friday(today: pd.Timestamp) -> pd.Timestamp:
    return today - pd.Timedelta(days=(today.dayofweek - 4) % 7)


def set_opt(cmd: list[str], key: str, value) -> list[str]:
    out = list(cmd)
    if key in out:
        out[out.index(key) + 1] = str(value)
    else:
        out += [key, str(value)]
    return out


def raw_coverage(anchor: pd.Timestamp) -> tuple[int, int]:
    files = sorted(RAW_DIR.glob('*.parquet'))
    ok = 0
    for f in files:
        try:
            last = pd.to_datetime(pd.read_parquet(f, columns=['date'])['date']).max()
            ok += last >= anchor
        except Exception:
            pass
    return ok, len(files)


def build_cache(anchor: pd.Timestamp, runs: list[Path], refresh: bool,
                cache_dir: Path = LIVE_CACHE) -> Path:
    if cache_dir.exists() and not refresh:
        last = pd.to_datetime(pd.read_parquet(cache_dir / 'weekly.parquet',
                                              columns=['date'])['date']).max()
        if last >= anchor:
            print(f'[cache] reuse {cache_dir} (last bar {last.date()})')
            return cache_dir
    build = Path(f'data/_live_build_{anchor.date()}')
    if build.exists():
        shutil.rmtree(build)
    cfg = yaml.safe_load((runs[0] / 'config.yaml').read_text(encoding='utf-8'))
    cmd = shlex.split(cfg['prepare_command'])
    if cmd and Path(cmd[0]).name in ('python', 'python.exe', 'python3', 'python3.exe'):
        cmd = cmd[1:]  # the recorded command carries its own interpreter prefix
    # strip a trailing "(...)" comment block some prepare_command entries carry
    if '--cutoff' in cmd and cmd.index('--cutoff') + 1 < len(cmd) \
            and not cmd[cmd.index('--cutoff') + 1].replace('-', '').isdigit():
        cmd = cmd[:cmd.index('--cutoff') + 2]
    cal_start = cmd[cmd.index('--start') + 1] if '--start' in cmd else '2004-01-02'
    n_weeks = len(pd.date_range(cal_start, anchor, freq='W-FRI'))
    cmd = set_opt(cmd, '--n-weeks', n_weeks)
    cmd = set_opt(cmd, '--cutoff', anchor.date())
    cmd = set_opt(cmd, '--out', str(build))
    if cache_dir.exists():
        cmd = set_opt(cmd, '--verify-against', str(cache_dir))
    print(f'[cache] building {build} (n_weeks={n_weeks}, cutoff={anchor.date()})', flush=True)
    r = subprocess.run([sys.executable] + cmd, cwd=ROOT)
    if r.returncode != 0 or not (build / 'weekly.parquet').exists():
        raise SystemExit('cache build failed')
    # PIT fundamental features: the fin-model caches carry fin_npgr/fin_ocfy/fin_bp
    if 'fin_npgr' in cfg.get('feature_names', []):
        cols = pd.read_parquet(build / 'weekly.parquet').columns
        if 'fin_npgr' not in cols:
            te = str(cfg.get('fin_train_end', '2018-01-05'))
            r = subprocess.run([sys.executable, 'scripts/add_fin_features.py',
                                str(build), te], cwd=ROOT)
            if r.returncode != 0:
                raise SystemExit('fin feature merge failed')
            print(f'[cache] applied add_fin_features.py (train end {te})', flush=True)
    if cache_dir.exists():
        prev = cache_dir.with_name(cache_dir.name + '_prev')
        if prev.exists():
            shutil.rmtree(prev)
        cache_dir.rename(prev)
    build.rename(cache_dir)
    print(f'[cache] swapped in {cache_dir} (previous kept as {cache_dir.name}_prev)')
    return cache_dir


def mark_to_market(holdings: dict, cash: float, bars: pd.DataFrame, side: str):
    """Apply the realized weekly returns of bars already elapsed since the last
    decision, exactly as the buffered backtest does (weights drift, no re-equal)."""
    for _, g in bars.groupby('date', sort=True):
        # missing / suspended names are marked flat, as the backtest does
        r = {sym: (float(x) if np.isfinite(x) else 0.)
             for sym, x in zip(g.symbol, np.expm1(g.realized_return))}
        if side == 'long':
            gross = sum(w * r.get(s, 0.) for s, w in holdings.items())
            grid = 1 + gross
            holdings = {s: w * (1 + r.get(s, 0.)) / grid for s, w in holdings.items()}
        else:
            gross = -sum(w * r.get(s, 0.) for s, w in holdings.items())
            grid = 1 + gross
            holdings = {s: w * (1 - r.get(s, 0.)) / grid for s, w in holdings.items()}
        cash = cash / grid
    return holdings, cash


def decide(ranking: list[str], holdings: dict, cash: float, action: dict,
           target_n: int, pool_k: int, tradable: set | None, side: str,
           exclude: set | None = None):
    pool = ranking[:pool_k]
    pool_set = set(pool)
    exits = [s for s in holdings if s not in pool_set]
    sold = sum(holdings.pop(s) for s in exits)
    cash += sold
    for s in exits:
        action[s] = 'SELL' if side == 'long' else 'COVER'
    slots = max(target_n - len(holdings), 0)
    exclude = exclude or set()
    entries = [s for s in pool if s not in holdings and s not in exclude
               and (tradable is None or s in tradable)][:slots]
    if entries:
        alloc = cash / len(entries)
        for s in entries:
            holdings[s] = alloc
            action[s] = 'BUY' if side == 'long' else 'SHORT'
        cash = 0.
    for s in holdings:
        action.setdefault(s, 'HOLD')
    return holdings, cash


def decide_short(circle: set, ranking: list, holdings: dict, cash: float,
                 action: dict, target_n: int, elig: dict, tradable: set | None,
                 exclude: set | None = None):
    """§21.8 skip-and-fill short rule.  Exit when a name leaves the exit
    circle (drawn on the whole liquid pool, not the eligible subset) or loses
    margin eligibility; entries take the worst-scoring eligible names until
    target_n, splitting the freed cash equally (顺延补位)."""
    exits = [s for s in holdings if s not in circle or not elig.get(s, False)]
    sold = sum(holdings.pop(s) for s in exits)
    cash += sold
    for s in exits:
        action[s] = 'COVER'
    slots = max(target_n - len(holdings), 0)
    exclude = exclude or set()
    if slots > 0:
        cands = [s for s in ranking if s not in holdings and s not in exclude
                 and elig.get(s, False)
                 and (tradable is None or s in tradable)][:slots]
        if cands:
            alloc = cash / len(cands)
            for s in cands:
                holdings[s] = alloc
                action[s] = 'SHORT'
            cash = 0.
    for s in holdings:
        action.setdefault(s, 'HOLD')
    return holdings, cash


def main():
    global RAW_DIR
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--runs', nargs='+', default=DEFAULT_RUNS)
    ap.add_argument('--prev-runs', nargs='+', default=None,
                    help='previous-vintage runs; when given, scores are the equal-weight '
                         'mean of the two vintages (bi-cadence blend, 2026-11-05)')
    ap.add_argument('--cache-dir', default=str(LIVE_CACHE),
                    help='live weekly cache dir (default data/live_580_fri_path30; '
                         'akshare chain uses data/live_580_fri_ak2000)')
    ap.add_argument('--raw-dir', default=str(RAW_DIR),
                    help='raw parquet dir for the coverage gate (default yahoo '
                         'raw_2004; akshare chain passes data/sw_file_20/raw_ak2000)')
    ap.add_argument('--force', action='store_true', help='run outside Sat/Sun')
    ap.add_argument('--now', default=None, help='override today (YYYY-MM-DD), for testing')
    ap.add_argument('--no-download', action='store_true', help='skip the raw refresh')
    ap.add_argument('--refresh-cmd', default=None,
                    help="refresh command template with {end}/{anchor} placeholders "
                         "(default: the yahoo extend_raw_2004 chain; for the akshare "
                         "pipeline pass 'python scripts/update_akshare_data.py "
                         "--now {anchor}' -- it refreshes raw_ak2000 + fin tables)")
    ap.add_argument('--refresh', action='store_true', help='rebuild the cache even if current')
    ap.add_argument('--top-n', type=int, default=20)
    ap.add_argument('--short-n', type=int, default=10)
    ap.add_argument('--pool-k', type=int, default=100,
                    help='long buffer circle (§21.7 deploy default 100)')
    ap.add_argument('--short-exit-k', type=int, default=30,
                    help='short exit circle drawn on the whole liquid pool (§21.8)')
    ap.add_argument('--bars', type=int, default=8, help='bars to score (gap coverage)')
    ap.add_argument('--state', default=str(STATE), help='holdings state json')
    ap.add_argument('--out-dir', default='outputs/live', help='where to write the book')
    a = ap.parse_args()

    today = pd.Timestamp(a.now).normalize() if a.now else pd.Timestamp.today().normalize()
    anchor = last_friday(today)
    print(f'today={today.date()} (weekday {today.dayofweek}) anchor Friday={anchor.date()}')
    if today.dayofweek < 5 and not a.force:
        print('not a weekend yet - data may not be published. Re-run Sat/Sun or pass --force.')
        return

    runs = [ROOT / r for r in a.runs]
    prev_runs = [ROOT / r for r in a.prev_runs] if a.prev_runs else []
    missing = [str(r) for r in runs + prev_runs if not (r / 'metrics.json').exists()]
    if missing:
        raise SystemExit(f'missing runs: {missing}')

    if not a.no_download:
        if a.refresh_cmd:
            cmd = shlex.split(a.refresh_cmd.format(
                end=str((anchor + pd.Timedelta(days=1)).date()),
                anchor=str(anchor.date())))
        else:
            cmd = [sys.executable, 'scripts/extend_raw_2004.py',
                   '--end', str((anchor + pd.Timedelta(days=1)).date()),
                   '--cutoff', str(anchor.date()),
                   '--complete-through', str(anchor.date())]
        print('[data] refreshing raw bars ...', flush=True)
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode != 0:
            raise SystemExit('raw refresh failed')

    RAW_DIR = Path(a.raw_dir)
    ok, total = raw_coverage(anchor)
    print(f'[data] names with a bar on {anchor.date()}: {ok}/{total}')
    if ok < 0.95 * total:
        raise SystemExit(f'insufficient data ({ok}/{total}) - not predicting')

    cache = build_cache(anchor, runs, a.refresh, cache_dir=Path(a.cache_dir))
    panel = pd.read_parquet(cache / 'weekly.parquet', columns=['date', 'symbol', 'observed'])
    last = pd.to_datetime(panel.date).max()
    observed = int(panel[panel.observed.astype(bool) & (pd.to_datetime(panel.date) == last)].shape[0])
    print(f'[cache] last bar {last.date()} with {observed} observed names')
    if last != anchor or observed < 480:
        raise SystemExit(f'cache gate failed: last={last.date()} observed={observed}')

    if prev_runs:
        print(f'[score] vintage blend: {len(runs)} current + {len(prev_runs)} previous runs',
              flush=True)
        pred, diag = score_fused_multi(
            [runs, prev_runs], cache_path=cache / 'weekly.parquet', bars=a.bars)
    else:
        pred, diag = score_fused(runs, cache_path=cache / 'weekly.parquet', bars=a.bars)
    pred['date'] = pd.to_datetime(pred.date)
    live_date = pred.date.max()

    # mark-to-market: apply realized returns of bars strictly after the last
    # decision and up to (but excluding) the new signal bar.
    state_path = Path(a.state)
    state = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {}
    prev_date = pd.Timestamp(state['signal_date']) if state.get('signal_date') else None
    hold = {k: ({s: float(w) for s, w in state.get(k + '_weights', {}).items()})
            for k in ('long', 'short')} if state else {'long': {}, 'short': {}}
    cash = {k: float(state.get(k + '_cash', 1.0)) for k in ('long', 'short')} \
        if state else {'long': 1.0, 'short': 1.0}

    # equity carried in state grows with realized P&L (50/50 legs)
    equity_prev = state.get('equity')
    if equity_prev is None:
        equity_prev = None
    period_growth = {'long': 1.0, 'short': 1.0}

    if prev_date is not None and prev_date < live_date:
        # a book decided at bar d earns realized_return[d] (the following
        # week's open-to-open move), so d itself belongs to the elapsed set
        elapsed = pred[(pred.date >= prev_date) & (pred.date < live_date)]
        if len(elapsed):
            for side in ('long', 'short'):
                if hold[side]:
                    v0 = sum(hold[side].values()) + cash[side]
                    hold[side], cash[side] = mark_to_market(
                        hold[side], cash[side], elapsed, side)
                    v1 = sum(hold[side].values()) + cash[side]
                    period_growth[side] = (v1 / v0) if v0 else 1.0
        print(f'[state] marked to market over {sorted(str(d)[:10] for d in elapsed.date.unique())}')

    latest = pred[pred.date == live_date].dropna(subset=['score'])
    tradable = set(latest[latest.tradable.fillna(True)].symbol) if 'tradable' in latest else None
    best_first = latest.sort_values('score', ascending=False).symbol.tolist()
    worst_first = list(reversed(best_first))

    # --- short side per §21.8: skip-and-fill on the two most-liquid amount
    # quintiles; entry资格 = 当季两融名单, exit circle = 整体活跃池 bottom-K ---
    wk = pd.read_parquet(cache / 'weekly.parquet', columns=['date', 'symbol',
                                                            'amount'])
    wk['date'] = pd.to_datetime(wk['date'])
    bar = wk[wk.date == live_date].dropna(subset=['amount']).copy()
    bar['q'] = np.ceil(bar.amount.rank(pct=True) * 5).clip(1, 5).astype(int)
    liquid = bar[bar.q.isin([4, 5])].merge(
        pred[pred.date == live_date][['symbol', 'score']], on='symbol',
        how='left')
    qkey = f'{live_date.year}Q{(live_date.month - 1) // 3 + 1}'
    mlist = ROOT / f'data/margin_eligibility/{qkey}.json'
    if not mlist.exists():
        raise SystemExit(f'margin-eligibility list missing: {mlist} — run '
                         'scripts/fetch_margin_lists.py')
    rz = set(json.loads(mlist.read_text(encoding='utf-8'))['rz'])
    elig = {s: s.split('.')[0] in rz for s in liquid.symbol}
    short_rank = liquid.dropna(subset=['score']).sort_values('score').symbol.tolist()
    circle = set(liquid.nsmallest(a.short_exit_k, 'score').symbol)
    print(f'[short] liquid q4+q5={len(liquid)} | exit_circle={len(circle)} | '
          f'eligible {sum(elig.values())}/{len(liquid)} (list {qkey}.json)')

    # live equity: base capital compounded by the paper track (before the first
    # real week) and by every realised week since; sizing always uses it.
    import sys as _sys
    _sys.path.insert(0, str(ROOT / 'scripts'))
    base_cap = None
    try:
        from quant_mvp.sizing import load_config as _load_cfg
        base_cap = float(_load_cfg(ROOT)['capital'])
    except Exception:
        base_cap = 500000.0
    if equity_prev is None:
        pcurve = ROOT / 'outputs' / 'paper_track' / 'paper_curve.csv'
        paper_mult = 1.0
        if pcurve.exists():
            _pt = pd.read_csv(pcurve)
            _pt = _pt[pd.to_datetime(_pt.date) < prev_date] if prev_date is not None else _pt
            if len(_pt):
                paper_mult = float(np.prod(1 + _pt.ls_deploy.to_numpy()))
        equity_prev = base_cap * paper_mult
    equity_now = equity_prev * (0.5 * period_growth['long'] + 0.5 * period_growth['short'])
    print(f'[equity] {equity_prev:,.0f} -> {equity_now:,.0f} '
          f'(long x{period_growth["long"]:.4f}, short x{period_growth["short"]:.4f})', flush=True)

    # assemble the deliverable: per-side 1.0 gross, combined 50/50
    uni = pd.read_csv(ROOT / yaml.safe_load((runs[0] / 'config.yaml')
                                           .read_text(encoding='utf-8'))['universe_path'])
    uni = uni[['symbol', 'code', 'name', 'industry_l1']].set_index('symbol')
    scores = dict(zip(latest.symbol, latest.score))
    rank_long = {s: i + 1 for i, s in enumerate(best_first)}
    rank_short = {s: i + 1 for i, s in enumerate(worst_first)}

    def assemble(exclude_l, exclude_s):
        acts = {'long': {}, 'short': {}}
        hold['long'], cash['long'] = decide(best_first, hold['long'], cash['long'],
                                            acts['long'], a.top_n, a.pool_k,
                                            tradable, 'long',
                                            exclude=set(hold['short']) | exclude_l)
        long_side = set(hold['long'])
        hold['short'], cash['short'] = decide_short(circle, short_rank,
                                                    hold['short'], cash['short'],
                                                    acts['short'], a.short_n,
                                                    elig, tradable,
                                                    exclude=long_side | exclude_s)
        rows = []
        for side, sign in (('long', 1.0), ('short', -1.0)):
            gross = sum(hold[side].values())
            for sym, w in sorted(hold[side].items(), key=lambda kv: -kv[1]):
                info = uni.loc[sym] if sym in uni.index else {}
                rows.append(dict(
                    side=side.upper(), action=acts[side].get(sym, 'HOLD'),
                    weight_side=round(w / gross, 4) if gross else np.nan,
                    weight_portfolio=round(sign * 0.5 * w / gross, 4) if gross else np.nan,
                    rank=rank_long.get(sym) if side == 'long' else rank_short.get(sym),
                    symbol=sym, code=str(info.get('code')).zfill(6), name=info.get('name'),
                    industry_l1=info.get('industry_l1'),
                    score=round(float(scores.get(sym, np.nan)), 4)))
        return acts, rows

    # A name whose 1 lot exceeds the per-name budget cannot be held at all.
    # Skip it and back-fill from the ranking (顺延), so the leg keeps its size
    # instead of silently holding fewer names or piling the cash on the rest.
    exclude_l, exclude_s = set(), set()
    sizing = None
    for _attempt in range(8):
        actions, rows = assemble(exclude_l, exclude_s)
        payload = dict(signal_date=str(live_date.date()), anchor=str(anchor.date()),
                       members=diag['runs'], fusion=diag['fusion'], lookahead=diag['lookahead'],
                       long_holdings=int(len(hold['long'])),
                       short_holdings=int(len(hold['short'])),
                       long_cash=round(cash['long'], 6), short_cash=round(cash['short'], 6),
                       short_rule=dict(pool='amount q4+q5', exit_circle=a.short_exit_k,
                                       list=qkey + '.json'),
                       vintages=diag.get('vintages'), book=rows)
        try:
            from quant_mvp.sizing import apply_sizing
            sizing = apply_sizing(payload, ROOT, capital=equity_now)
        except Exception as e:
            sizing = None
            print(f'[sizing] skipped ({type(e).__name__}: {e})')
            break
        zero = [r for r in rows if not (r.get('lots') or 0)]
        if not zero:
            break
        print('[sizing] unaffordable at 1 lot, back-filling: '
              + ', '.join(f"{r['name']}({r['code']})" for r in zero), flush=True)
        for r in zero:
            hold['long'].pop(r['symbol'], None)
            hold['short'].pop(r['symbol'], None)
        exclude_l |= {r['symbol'] for r in zero}
        exclude_s |= {r['symbol'] for r in zero}

    if sizing:
        print(f"[sizing] capital {sizing['capital']:,.0f} | long {sizing['long_cost']:,.0f} "
              f"| short MV {sizing['short_notional']:,.0f} | margin "
              f"{sizing['margin_req']:,.0f} | cash used {sizing['cash_used']:,.0f} "
              f"| leftover {sizing['leftover']:,.0f} | maint {sizing['maint_ratio']}")
        if sizing['missing_prices']:
            print(f"[sizing] no cached raw close for: {sizing['missing_prices']}")

    out_dir = Path(a.out_dir) if a.out_dir else runs[-1]
    out_dir.mkdir(parents=True, exist_ok=True)
    # persist this week's fused scores so the whole chain (paper + live) can be
    # replayed later with identical logic
    try:
        score_path = out_dir / f'scores_{anchor.date()}.parquet'
        latest[['date', 'symbol', 'score', 'realized_return']].to_parquet(
            score_path, index=False)
        print(f'[scores] saved {score_path.name} ({len(latest)} rows)', flush=True)
    except Exception as e:
        print(f'[scores] not saved ({type(e).__name__}: {e})')
    book = pd.DataFrame(payload['book'])

    csv = out_dir / f'live_book_{anchor.date()}.csv'
    book.to_csv(csv, index=False, encoding='utf-8-sig')
    js = out_dir / f'live_book_{anchor.date()}.json'
    js.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(dict(
        signal_date=str(live_date.date()),
        long_weights=hold['long'], short_weights=hold['short'],
        long_cash=cash['long'], short_cash=cash['short'],
        equity=round(equity_now, 2)), indent=2), encoding='utf-8')

    print('\n=== LONG (Top-%d within Top-%d buffer) ===' % (a.top_n, a.pool_k))
    cols = ['action', 'rank', 'symbol', 'name', 'industry_l1', 'score',
            'weight_side', 'lots', 'price']
    cols = [c for c in cols if c in book.columns]
    print(book[book.side == 'LONG'][cols].to_string(index=False))
    print('\n=== SHORT (顺延补位 Bottom-%d, 池=成交额q4+q5, 出场圈=%d, 当季两融名单) ==='
          % (a.short_n, a.short_exit_k))
    print(book[book.side == 'SHORT'][cols].to_string(index=False))
    print(f'\nwrote {csv}\nwrote {js}\nstate -> {state_path}')
    print('execute at next Monday open; hold through the following Monday open.')


if __name__ == '__main__':
    main()
