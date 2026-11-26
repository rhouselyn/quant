"""Multi-book comparison dashboard: pure long / pure short / buffered long-short.

Serves a single-page tool on its own port (default 8502; the main dashboard
keeps 8501).  Pick any number of experiment books (run dirs use their best
model's test predictions; *_ens3 / merge_* dirs use their fused scores), click
compare once, and get:

  * pure-long Top-20 weekly rebalance (official monday_open accounting when the
    book's config says so, close-to-close otherwise): net excess vs the
    equal-weight universe, yearly + overall;
  * pure-short book: bottom-10 held within the bottom-100 buffer, net;
  * buffered long-short 50/50: long Top-20 within Top-150 + the short book;
  * signal statistics: RankIC / Pearson IC / ICIR / t / p / decile monotonicity
    / top-bottom spread, yearly and overall;
  * paired weekly tests of every book against one chosen baseline book
    (excess bps and RankIC), which is the ledger's standard quantification.

Results are cached per book keyed on the dir's file signature, so repeated
comparisons with different selections are cheap.  All books must share the
same label family to be comparable; the page states each book's execution
anchor and week count so mismatched selections are visible at a glance.

Usage: python dashboard/compare_app.py --port 8502
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from flask import Flask, jsonify, request, render_template_string, send_file

ROOT = Path(__file__).resolve().parents[1]
sys_path = str(ROOT / 'src')
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)
scripts_path = str(ROOT / 'scripts')
if scripts_path not in sys.path:
    sys.path.insert(0, scripts_path)

from quant_mvp.long_only import (hold_short_target_backtest, hold_target_backtest,
                                 long_only_backtest, prepare_groups, performance)

app = Flask(__name__)
PAYLOAD_CACHE = {}   # (name, signature) -> computed dict


def perf(x):
    p = performance(np.asarray(x, dtype=float))
    return p


def yearly_frame(curve, value_col, date_col='date'):
    df = curve.copy()
    df['year'] = pd.to_datetime(df[date_col]).dt.year
    return df


def per_date_ic(pred, method):
    ics = {}
    for date, g in pred.groupby('date'):
        v = g.dropna(subset=['realized_return'])
        ics[date] = float(v.score.corr(v.realized_return, method=method)) if len(v) > 2 else np.nan
    return pd.Series(ics)


def decile_stats(pred):
    """Mean weekly top-bottom spread (per week, fraction) and adjacent-decile
    monotonic share, averaged over dates."""
    spreads, monos = [], []
    for _, g in pred.groupby('date'):
        v = g.dropna(subset=['realized_return', 'score'])
        if len(v) < 20:
            continue
        v = v.copy()
        try:
            v['dec'] = pd.qcut(v.score.rank(method='first'), 10, labels=False)
        except Exception:   # noqa: BLE001 - degenerate cross-section (all-NaN etc.)
            continue
        means = v.groupby('dec').realized_return.mean()
        spreads.append(float(means.iloc[-1] - means.iloc[0]))
        monos.append(float(np.mean(np.diff(means.to_numpy()) > 0)))
    return (float(np.mean(spreads)) if spreads else float('nan'),
            float(np.mean(monos)) if monos else float('nan'))


def execution_of(name):
    cfg = ROOT / 'outputs' / name / 'config.yaml'
    try:
        return (yaml.safe_load(cfg.read_text(encoding='utf-8')) or {}).get('execution',
                                                                           'close_to_close_proxy')
    except Exception:
        return 'close_to_close_proxy'


def compute_book(name, short_k=100):
    d = ROOT / 'outputs' / name
    sig = tuple(sorted((f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in d.iterdir() if f.is_file()))
    key = (name, int(short_k), sig)
    if key in PAYLOAD_CACHE:
        return PAYLOAD_CACHE[key]

    pred = pd.read_parquet(d / 'predictions.parquet')
    keep = ['date', 'symbol', 'score', 'realized_return'] + (
        ['tradable'] if 'tradable' in pred.columns else [])
    panel = pred[keep].copy()
    execution = execution_of(name)

    # --- pure long: Top-20 weekly rebalance, official anchor ---
    lcurve, lmet = long_only_backtest(panel, 20, 10., 52, execution=execution)
    lcurve = yearly_frame(lcurve, 'long_net_return')
    lcurve['exc'] = lcurve.long_net_return - lcurve.benchmark_net_return

    # --- buffered books ---
    groups = prepare_groups(panel)
    lbc, lbm = hold_target_backtest(panel, target_n=20, top_k=150, cost_bps=10., groups=groups)
    sbc, sbm = hold_short_target_backtest(panel, target_n=10, top_k=int(short_k), cost_bps=10., groups=groups)
    sbc = yearly_frame(sbc, 'short_net_return')
    combo = lbc[['date', 'long_net_return']].merge(sbc[['date', 'short_net_return']], on='date')
    combo['ls'] = (combo.long_net_return + combo.short_net_return) / 2
    combo = yearly_frame(combo, 'ls')

    ric = per_date_ic(panel, 'spearman')
    nic = per_date_ic(panel, 'pearson')
    tb, mono = decile_stats(panel)

    def block(curve, val, bench_col=None):
        yrs = {}
        for y, sub in curve.groupby('year'):
            yrs[int(y)] = dict(weeks=int(len(sub)),
                               bps=float(sub[val].mean() * 1e4),
                               sharpe=round(perf(sub[val])['sharpe'], 2))
        return yrs

    exc_t = tstat(lcurve.exc)
    out = dict(
        execution=execution, short_k=int(short_k), weeks=int(lcurve.date.nunique()),
        dates=[str(x)[:10] for x in lcurve.date.unique()],
        long=dict(
            overall=dict(exc_bps=round(lcurve.exc.mean() * 1e4, 1),
                         exc_t=round(exc_t, 2),
                         win=round(float((lcurve.exc > 0).mean()), 3),
                         abs_bps=round(lcurve.long_net_return.mean() * 1e4, 1),
                         net_ann=round(perf(lcurve.long_net_return)['annualized_return'], 4),
                         sharpe=round(perf(lcurve.long_net_return)['sharpe'], 3),
                         maxdd=round(perf(lcurve.long_net_return)['max_drawdown'], 3),
                         turnover=round(float(lcurve.long_turnover.mean()), 3),
                         bench_ann=round(perf(lcurve.benchmark_net_return)['annualized_return'], 4)),
            yearly=block(lcurve, 'exc'),
            yearly_abs=block(lcurve, 'long_net_return'),
            dates=[str(x)[:10] for x in lcurve.date.unique()],
            equity=[float(x) for x in (1 + lcurve.long_net_return).cumprod()],
            bench_equity=[float(x) for x in (1 + lcurve.benchmark_net_return).cumprod()],
            weekly_exc=[float(x) for x in lcurve.exc]),
        short=dict(
            dates=[str(x)[:10] for x in sbc.date.unique()],
            overall=dict(bps=round(sbc.short_net_return.mean() * 1e4, 1),
                         sharpe=round(perf(sbc.short_net_return)['sharpe'], 2),
                         maxdd=round(perf(sbc.short_net_return)['max_drawdown'], 3),
                         turnover=round(float(sbc.short_turnover.mean()) if 'short_turnover' in sbc else float('nan'), 3)),
            yearly=block(sbc, 'short_net_return'),
            equity=[float(x) for x in (1 + sbc.short_net_return).cumprod()]),
        combo=dict(
            dates=[str(x)[:10] for x in combo.date.unique()],
            overall=dict(bps=round(combo.ls.mean() * 1e4, 1),
                         sharpe=round(perf(combo.ls)['sharpe'], 2),
                         maxdd=round(perf(combo.ls)['max_drawdown'], 3),
                         ann=round(perf(combo.ls)['annualized_return'], 4)),
            yearly=block(combo, 'ls'),
            equity=[float(x) for x in (1 + combo.ls).cumprod()]),
        signal=dict(
            rank_ic=round(float(ric.mean()), 4),
            norm_ic=round(float(nic.mean()), 4),
            icir=round(float(nic.mean() / nic.std(ddof=1)), 3),
            ic_t=round(float(nic.mean() / nic.std(ddof=1) * math.sqrt(nic.notna().sum())), 2),
            mono=round(mono, 3),
            tb_spread_week=round(tb * 1e4, 1),
            tb_spread_ann=round(tb * 52, 3),
            rank_ic_yearly={int(y): round(float(v.mean()), 4)
                            for y, v in ric.groupby(pd.to_datetime(ric.index).year)},
            weekly_ric={str(k)[:10]: float(v) for k, v in ric.items()}),
    )
    PAYLOAD_CACHE[key] = out
    return out


def _san(o):
    """NaN/Inf are invalid JSON literals; null them out recursively."""
    if isinstance(o, dict):
        return {k: _san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_san(v) for v in o]
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


def tstat(x):
    x = np.asarray([v for v in x if v == v], dtype=float)
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))) if len(x) > 2 else float('nan')


@app.get('/api/books')
def api_books():
    root = ROOT / 'outputs'
    books = []
    for p in sorted(root.iterdir()):
        if not (p.is_dir() and (p / 'metrics.json').exists() and (p / 'predictions.parquet').exists()):
            continue
        try:
            m = json.loads((p / 'metrics.json').read_text(encoding='utf-8'))
        except Exception:
            continue
        if m.get('status') != 'complete':
            continue
        kind = 'merge' if p.name.startswith('merge_') else ('ens3' if p.name.endswith('_ens3') else 'run')
        lo = m.get('long_only', {})
        books.append(dict(name=p.name, kind=kind,
                          execution=(lo.get('execution') or execution_of(p.name)),
                          weeks=lo.get('periods'),
                          excess_bps=(round(lo['excess_mean'] * 1e4, 1) if lo.get('excess_mean') is not None else None)))
    books.sort(key=lambda b: (b['kind'] != 'merge', b['kind'] != 'ens3', b['name']))
    return jsonify(books)


@app.post('/api/compare')
def api_compare():
    body = request.get_json(force=True)
    names = [n for n in body.get('books', [])]
    baseline = body.get('baseline')
    short_k = int(body.get('short_k', 100))
    if not names:
        return jsonify(dict(error='no books selected')), 400
    out = {}
    for n in names:
        try:
            out[n] = compute_book(n, short_k)
        except Exception as e:   # noqa: BLE001 - report per-book failure in-page
            out[n] = dict(error=f'{type(e).__name__}: {e}')

    paired = {}
    if baseline and baseline in out and 'error' not in out[baseline]:
        base_exc = pd.Series(out[baseline]['long']['weekly_exc'],
                             index=pd.to_datetime(out[baseline]['dates']))
        base_ric = pd.Series(out[baseline]['signal']['weekly_ric'])
        for n in names:
            if n == baseline or 'error' in out[n]:
                continue
            exc = pd.Series(out[n]['long']['weekly_exc'], index=pd.to_datetime(out[n]['dates']))
            ric = pd.Series(out[n]['signal']['weekly_ric'])
            d_exc = (exc - base_exc).dropna()
            d_ric = (ric - base_ric).dropna()
            paired[n] = dict(
                weeks=int(len(d_exc)),
                exc_bps=round(d_exc.mean() * 1e4, 1), exc_t=round(tstat(d_exc), 2),
                win=round(float((d_exc > 0).mean()), 3),
                ric=round(d_ric.mean(), 4), ric_t=round(tstat(d_ric), 2))
    return jsonify(_san(dict(books=out, paired=paired, baseline=baseline)))


@app.get('/vendor/plotly.min.js')
def plotly_js():
    try:
        import plotly
        return send_file(Path(plotly.__file__).parent / 'package_data' / 'plotly.min.js',
                         mimetype='application/javascript')
    except Exception:
        return 'plotly.min.js not available', 404


# ---------------------------------------------------------------------------
# Validation harness (priority-6): DSR / PBO / block bootstrap / vol-timing,
# exposed as /api/harness so the comparison page can gate books the same way
# the ledger does.  Functions come from scripts/validation_harness.py.
# ---------------------------------------------------------------------------
_amount_cache = {}


def _perf_net(r):
    from quant_mvp.long_only import performance
    p = performance(np.asarray(r, dtype=float))
    return dict(ann=round(p['annualized_return'], 4), sharpe=round(p['sharpe'], 3),
                mdd=round(p['max_drawdown'], 4))


def _vol_target_diff(net_ret, bench_ret, tgt=0.08, window=26):
    """timed-vs-static exposure timing check on the book's absolute return."""
    s = pd.concat([net_ret.rename('n'), bench_ret.rename('m')], axis=1).dropna()
    if len(s) < window + 5:
        return None
    tv = tgt / np.sqrt(52)
    rv = s.m.rolling(window).std().shift(1)
    beta = (tv / rv).clip(upper=1.0).fillna(1.0)
    timed = beta * s.n
    static = beta.mean() * s.n
    d = (timed - static).dropna()
    return dict(diff_bps=round(float(d.mean() * 1e4), 1), diff_t=round(tstat(d), 2),
                mean_beta=round(float(beta.mean()), 3))


def _head_liquidity(name, top_n=20):
    """Mean amount-percentile of the book's weekly Top-20 (needs cache_path)."""
    try:
        cfg = yaml.safe_load((ROOT / 'outputs' / name / 'config.yaml').read_text(
            encoding='utf-8'))
        cp = cfg.get('cache_path')
        if not cp or not (ROOT / cp).exists():
            return None
        if cp not in _amount_cache:
            _amount_cache[cp] = pd.read_parquet(ROOT / cp,
                                                columns=['date', 'symbol', 'amount'])
        w = _amount_cache[cp]
        pred = pd.read_parquet(ROOT / 'outputs' / name / 'predictions.parquet',
                               columns=['date', 'symbol', 'score'])
        pred['date'] = pd.to_datetime(pred['date'])
        m = pred.merge(w, on=['date', 'symbol'], how='left').dropna(subset=['amount'])
        m['pct'] = m.groupby('date').amount.rank(pct=True)
        vals = [float(g.nlargest(top_n, 'score').pct.mean())
                for _, g in m.groupby('date')]
        return round(float(np.mean(vals)), 3) if vals else None
    except Exception:
        return None


@app.post('/api/harness')
def api_harness():
    from validation_harness import (block_bootstrap, deflated_sharpe,  # noqa: E402
                                    load_curve, pbo_cscv, weekly_sharpe)
    body = request.get_json(force=True)
    names = [n for n in body.get('books', [])
             if (ROOT / 'outputs' / n / 'long_only_curve.csv').exists()]
    if not names:
        return jsonify(dict(error='no selected book has long_only_curve.csv')), 400
    curves = {n: load_curve(n) for n in names}
    dates = None
    for c in curves.values():
        dates = c.index if dates is None else dates.intersection(c.index)
    dates = dates.sort_values()
    if len(dates) < 30:
        return jsonify(dict(error=f'common window too small ({len(dates)} weeks)')), 400
    excess = pd.DataFrame({n: curves[n].loc[dates, 'excess'] for n in names})
    net = pd.DataFrame({n: curves[n].loc[dates, 'long_net_return'] for n in names})
    trial_sr = [weekly_sharpe(excess[n].to_numpy()) for n in names]
    books = {}
    for n in names:
        r = excess[n].to_numpy()
        d = deflated_sharpe(r, trial_sr, n_trials=len(trial_sr))
        d20 = deflated_sharpe(r, trial_sr, n_trials=20)
        boot = block_bootstrap(r, block=8, reps=2000)
        books[n] = dict(
            weeks=int(len(r)), **_perf_net(net[n].to_numpy()),
            exc_bps=round(float(r.mean() * 1e4), 1),
            exc_t=round(tstat(r), 2),
            psr=round(d['psr'], 3), dsr=round(d['dsr'], 3), dsr20=round(d20['dsr'], 3),
            skew=round(d['skew'], 2), kurt=round(d['kurt'], 2),
            boot_mean_ci=[round(x, 1) for x in boot['mean_ci']],
            boot_sharpe_ci=[round(x, 2) for x in boot['sharpe_ci']],
            vol_timing=_vol_target_diff(net[n], curves[n].loc[dates, 'benchmark_net_return']),
            head_apct=_head_liquidity(n))
    pbo = pbo_cscv(net.to_numpy(), n_blocks=16)
    return jsonify(_san(dict(window=[str(dates.min().date()), str(dates.max().date())],
                             weeks=int(len(dates)), books=books, pbo=pbo)))


PAGE = r"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>多权重对比台 · Monopen</title>
<script src="/vendor/plotly.min.js"></script>
<style>
:root{color-scheme:dark}
body{background:#0d1220;color:#d7dce6;font:14px/1.5 "Segoe UI",system-ui,sans-serif;margin:0;padding:18px 22px}
h1{font-size:20px;margin:0 0 4px} h2{font-size:16px;margin:22px 0 8px;color:#9fc1ff}
.sub{color:#8792a8;font-size:12px;margin-bottom:14px}
#layout{display:flex;gap:18px;align-items:flex-start}
#picker{width:330px;flex:none;background:#131a2c;border:1px solid #24304d;border-radius:10px;padding:10px}
#picker input[type=text]{width:100%;box-sizing:border-box;background:#0d1220;border:1px solid #24304d;color:#d7dce6;border-radius:6px;padding:6px 8px;margin:6px 0}
#list{height:52vh;overflow:auto;border:1px solid #1d2740;border-radius:8px;margin-top:6px}
label.bk{display:flex;gap:6px;align-items:center;padding:3px 8px;cursor:pointer;border-bottom:1px solid #10182b}
label.bk:hover{background:#182138}
.badge{font-size:10px;padding:1px 5px;border-radius:4px;flex:none}
.merge{background:#1d4ed8;color:#fff}.ens3{background:#0e7490;color:#fff}.run{background:#3f3f46;color:#cbd5e1}
#main{flex:1;min-width:0}
button{background:#2563eb;border:none;color:#fff;border-radius:8px;padding:9px 16px;font-size:14px;cursor:pointer}
button:disabled{background:#334155}
.preset{background:#1e293b;font-size:11px;padding:4px 8px;border-radius:5px;margin:2px 3px 2px 0}
table{border-collapse:collapse;width:100%;font-size:12.5px;background:#101830;border-radius:8px;overflow:hidden}
th,td{padding:5px 9px;border-bottom:1px solid #1d2740;text-align:right;white-space:nowrap}
th{background:#16203a;color:#9fc1ff;position:sticky;top:0}
td:first-child,th:first-child{text-align:left;max-width:280px;overflow:hidden;text-overflow:ellipsis}
tr:hover td{background:#182138}
.best{color:#4ade80;font-weight:600}
.worst{color:#f87171}
.paired td{text-align:right}.paired .win{color:#4ade80}.paired .lose{color:#f87171}
.note{color:#8792a8;font-size:11.5px;margin:4px 0 10px}
select{background:#0d1220;color:#d7dce6;border:1px solid #24304d;border-radius:6px;padding:5px}
.chart{background:#101830;border:1px solid #1d2740;border-radius:10px;padding:8px;margin-top:10px}
#status{color:#fbbf24;font-size:13px;margin:8px 0}
.tabs button{background:#16203a;font-size:12px;padding:5px 10px;margin-right:4px;border-radius:6px}
.tabs button.on{background:#2563eb}
</style></head><body>
<h1>多权重对比台</h1>
<div class="sub">books = outputs/ 下 complete 的实验目录:run=单一 best 模型测试段;*_ens3 / merge_* = 融合书。纯多=Top-20 周度再平衡(各书自己的执行锚点);纯空=Bottom-10/K 缓冲(K 可选);多空缓冲=多 20/150 + 空 10/K 各半,单边 10bps。跨家族(book 周数/锚点不同)的选择只做展示不做配对。</div>
<div id="layout">
<div id="picker">
  <b>选择 books</b>
  <input type="text" id="q" placeholder="过滤…(如 merge_monopen / d128 / baseline)">
  <div>
    <button class="preset" onclick="preset(['merge_monopen_attnenc_3seed','merge_monopen_attnenc_d128h4_3seed','merge_monopen_attnenc_d128_3seed','merge_monopen_attnenc_d112_3seed','merge_monopen_baseline_3seed'])">宽度×头数融合书</button>
    <button class="preset" onclick="preset(['merge_monopen_attnenc_d128h4_3seed','merge_monopen_baseline_3seed','merge_monopen_attnenc_3seed'])">三书精选</button>
    <button class="preset" onclick="presetMerge()">全部 merge_</button>
    <button class="preset" onclick="preset(['merge_abl2000_base_3seed','merge_m1_marketfilm_3seed','merge_f1_industryrel_3seed','merge_m1f1_combined_3seed','merge_m2_crossstock_3seed','merge_m2b_crossstock_open_3seed','bucket_book_barbell_15_5','bucket_book_all_thin'])">2026-11 结构臂+分桶书</button>
    <button class="preset" onclick="preset([])">清空</button>
  </div>
  <div id="list"></div>
  <div style="margin-top:8px">配对基准:
    <select id="baseline"><option value="">(不配对)</option></select>
  </div>
  <div style="margin-top:8px">空头缓冲 K:
    <select id="shortK"><option>30</option><option>50</option><option selected>100</option><option>150</option><option>200</option></select>
  </div>
  <button id="go" style="width:100%;margin-top:10px" onclick="runCompare()">开始对比</button>
</div>
<div id="main">
  <div id="status"></div>
  <div id="out"></div>
</div>
</div>
<script>
let BOOKS=[], SEL=new Set();
async function init(){
  BOOKS = await (await fetch('/api/books')).json();
  const list=document.getElementById('list');
  list.innerHTML = BOOKS.map(b=>`<label class="bk"><input type="checkbox" value="${b.name}" onchange="tog(this)">
    <span class="badge ${b.kind}">${b.kind}</span><span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${b.name}</span></label>`).join('');
  document.getElementById('q').oninput=e=>filter(e.target.value);
  const p=new URLSearchParams(location.search);
  const sk=(p.get('short_k')||'').trim();
  if(sk) document.getElementById('shortK').value=sk;
  const pre=(p.get('books')||'').split(',').map(s=>s.trim()).filter(Boolean);
  if(pre.length){
    preset(pre);
    const base=p.get('baseline')||'';
    if([...SEL].includes(base)) document.getElementById('baseline').value=base;
    runCompare();
  }
}
function tog(el){ el.checked?SEL.add(el.value):SEL.delete(el.value); syncBaseline(); }
function filter(q){ q=q.toLowerCase(); document.querySelectorAll('#list label.bk').forEach(l=>{
  l.style.display=l.textContent.toLowerCase().includes(q)?'':'none';});}
function preset(names){ SEL=new Set(names); document.querySelectorAll('#list input').forEach(i=>i.checked=SEL.has(i.value)); syncBaseline(); }
function presetMerge(){ preset(BOOKS.filter(b=>b.kind==='merge').map(b=>b.name)); }
function syncBaseline(){
  const s=document.getElementById('baseline');
  const cur=s.value; s.innerHTML='<option value="">(不配对)</option>'+
    [...SEL].map(n=>`<option ${n===cur?'selected':''}>${n}</option>`).join('');
}
async function runCompare(){
  if(!SEL.size){alert('先选择至少一个 book');return;}
  const st=document.getElementById('status'); const btn=document.getElementById('go');
  st.textContent=`计算中:${SEL.size} 本书(首次约 15~40 秒/本)…`; btn.disabled=true; document.getElementById('out').innerHTML='';
  try{
    const r=await fetch('/api/compare',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({books:[...SEL],baseline:document.getElementById('baseline').value,
        short_k:Number(document.getElementById('shortK').value||100)})});
    const data=await r.json();
    if(data.error){st.textContent='错误:'+data.error;}
    else{st.textContent='完成。'; render(data);}
  }catch(e){st.textContent='请求失败:'+e;}
  btn.disabled=false;
}
const fm=(v,d=1)=>(v==null||Number.isNaN(v))?'—':(+v).toFixed(d);
function render(data){
  const names=Object.keys(data.books).filter(n=>!data.books[n].error);
  const errs=Object.keys(data.books).filter(n=>data.books[n].error);
  let h='';
  if(errs.length) h+=`<div class="note">加载失败:${errs.join(', ')}</div>`;
  // ---- 综合对比 ----
  h+='<h2>综合对比</h2><table><tr><th>book</th><th>锚点</th><th>周数</th>'+
     '<th>纯多超额<br>bps/周</th><th>纯多t</th><th>纯多绝对<br>bps/周</th><th>纯多<br>Sharpe</th><th>纯多<br>回撤</th><th>换手</th>'+
     '<th>纯空<br>bps/周</th><th>纯空<br>Sharpe</th>'+
     '<th>缓冲组合<br>bps/周</th><th>组合<br>Sharpe</th><th>组合<br>回撤</th>'+
     '<th>RankIC</th><th>ICIR</th><th>IC t</th><th>单调性</th><th>头尾价差<br>年化</th></tr>';
  const cols=['exc_bps','sharpe_long','sharpe_short','ls_bps','ls_sharpe','rank_ic','mono','tb'];
  const pickv=(b,c)=>({exc_bps:b.long.overall.exc_bps,sharpe_long:b.long.overall.sharpe,
    sharpe_short:b.short.overall.sharpe,ls_bps:b.combo.overall.bps,ls_sharpe:b.combo.overall.sharpe,
    rank_ic:b.signal.rank_ic,mono:b.signal.mono,tb:b.signal.tb_spread_ann}[c]);
  const best={};
  cols.forEach(c=>{ const vs=names.map(n=>pickv(data.books[n],c)).filter(v=>v==v);
    best[c]=vs.length?Math.max(...vs):NaN; });
  names.forEach(n=>{ const b=data.books[n];
    const L=b.long.overall,S=b.short.overall,C=b.combo.overall,G=b.signal;
    h+=`<tr><td title="${n}">${n}</td><td>${b.execution==='monday_open'?'周一开盘':'c2c'}</td><td>${b.weeks}</td>`+
       td(L,L.exc_bps,'exc_bps',1)+`<td>${fm(L.exc_t,2)}</td><td>${fm(L.abs_bps)}</td><td class="${L.sharpe===best.sharpe_long?'best':''}">${fm(L.sharpe,3)}</td><td>${fm(L.maxdd*100,1)}%</td><td>${fm(L.turnover,2)}</td>`+
       `<td class="${S.bps==best.sharpe_short?'':''}">${fm(S.bps)}</td><td>${fm(S.sharpe,2)}</td>`+
       td(C,C.bps,'ls_bps',1)+`<td class="${C.sharpe===best.ls_sharpe?'best':''}">${fm(C.sharpe,2)}</td><td>${fm(C.maxdd*100,1)}%</td>`+
       `<td class="${G.rank_ic===best.rank_ic?'best':''}">${fm(G.rank_ic,4)}</td><td>${fm(G.icir,3)}</td><td>${fm(G.ic_t,2)}</td>`+
       `<td class="${G.mono===best.mono?'best':''}">${fm(G.mono,3)}</td><td class="${G.tb_spread_ann===best.tb?'best':''}">${fm(G.tb_spread_ann,3)}</td></tr>`;
  });
  h+='</table>';
  function td(o,v,col,d=1){ if(col&&v===best[col])return `<td class="best">${fm(v,d)}</td>`; return `<td>${fm(v,d)}</td>`; }
  // ---- 逐年 ----
  const years=[...new Set(names.flatMap(n=>Object.keys(data.books[n].long.yearly).map(Number)))].sort();
  const tabsDef=[['纯多超额 bps/周',n=>data.books[n].long.yearly],
                 ['纯多绝对 bps/周',n=>data.books[n].long.yearly_abs],
                 ['纯空 bps/周',n=>data.books[n].short.yearly],
                 ['缓冲组合 bps/周',n=>data.books[n].combo.yearly],
                 ['逐年RankIC(×1e-4)',n=>Object.fromEntries(Object.entries(data.books[n].signal.rank_ic_yearly).map(([k,v])=>[k,{bps:v*1e4}]))]];
  h+='<h2>逐年对比</h2><div class="tabs" id="tabs"></div><div id="ytab"></div>';
  h+=`<div class="chart"><div id="chartLong" style="height:340px"></div><div id="chartCombo" style="height:340px"></div></div>`;
  if(data.baseline){ h+=`<h2>配对检验 vs ${data.baseline}</h2><table class="paired"><tr><th>book</th><th>共同周</th><th>纯多超额差 bps/周</th><th>t</th><th>胜率</th><th>RankIC差</th><th>t</th></tr>`;
    names.forEach(n=>{ const p=data.paired[n]; if(!p)return;
      h+=`<tr><td>${n}</td><td>${p.weeks}</td><td class="${p.exc_bps>0?'win':'lose'}">${fm(p.exc_bps)}</td><td>${fm(p.exc_t,2)}</td><td class="${p.win>0.5?'win':'lose'}">${fm(p.win*100,0)}%</td><td class="${p.ric>0?'win':'lose'}">${fm(p.ric,4)}</td><td>${fm(p.ric_t,2)}</td></tr>`;});
    h+='</table><div class="note">配对差 = book − 基准,逐周对齐(不同锚点/周数的书只取共同日期)。</div>'; }
  document.getElementById('out').innerHTML=h;
  // tabs
  let cur=0; const tabsEl=document.getElementById('tabs');
  function drawTab(){
    const [label,fn]=tabsDef[cur];
    let t='<table><tr><th>book</th>'+years.map(y=>`<th>${y}</th>`).join('')+'<th>全期</th></tr>';
    names.forEach(n=>{ const ym=fn(n);
      t+=`<tr><td>${n}</td>`+years.map(y=>{ const e=ym[y];
        return `<td>${e?fm(e.bps):'—'}</td>`;}).join('')+
        `<td><b>${overallFor(cur,n)}</b></td></tr>`;});
    t+='</table>'; document.getElementById('ytab').innerHTML=t;
  }
  function overallFor(i,n){ const b=data.books[n];
    return [fm(b.long.overall.exc_bps), '—', fm(b.short.overall.bps), fm(b.combo.overall.bps), fm(b.signal.rank_ic,4)][i]; }
  tabsEl.innerHTML=tabsDef.map((t,i)=>`<button class="${i===cur?'on':''}" onclick="setTab(${i})">${t[0]}</button>`).join('');
  window.setTab=i=>{cur=i;tabsEl.innerHTML=tabsDef.map((t,j)=>`<button class="${j===i?'on':''}" onclick="setTab(${j})">${t[0]}</button>`).join('');drawTab();};
  drawTab();
  // charts
  const palette=['#4ade80','#60a5fa','#f472b6','#fbbf24','#a78bfa','#34d399','#fb923c','#38bdf8'];
  function line(div,title,names,extract,bench){
    const traces=names.map((n,i)=>({x:extract.x(data.books[n]),y:extract.y(data.books[n]),mode:'lines',
      name:n,line:{color:palette[i%palette.length],width:1.6}}));
    if(bench) traces.push({x:data.books[names[0]].dates,y:bench,mode:'lines',name:'等权基准',
      line:{color:'#94a3b8',width:1,dash:'dot'}});
    Plotly.newPlot(div,traces,{title,height:320,margin:{t:34,b:30},template:'none',
      paper_bgcolor:'#101830',plot_bgcolor:'#101830',font:{color:'#d7dce6',size:11},
      xaxis:{gridcolor:'#1d2740'},yaxis:{gridcolor:'#1d2740',title:'净值'},legend:{orientation:'h'}},{displayModeBar:false});
  }
  line('chartLong','纯多 Top-20 净值(各书自己的锚点)',names,
      {x:b=>b.long.dates,y:b=>b.long.equity},data.books[names[0]].long.bench_equity);
  line('chartCombo','缓冲多空 50/50 净值',names,{x:b=>b.combo.dates,y:b=>b.combo.equity},null);
  fetch('/api/harness',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({books:names})}).then(r=>r.json()).then(renderHarness).catch(()=>{});
}
function renderHarness(H){
  const el=document.createElement('div');
  if(H.error){ el.innerHTML=`<h2>稳健性 harness</h2><div class="note">${H.error}</div>`; }
  else{
    const fm=(v,d=1)=>Number.isFinite(v)?Number(v).toFixed(d):'—';
    const names=Object.keys(H.books);
    const bestD=Math.max(...names.map(n=>H.books[n].dsr));
    let h=`<h2>稳健性 harness · DSR / PBO / bootstrap / 择时</h2>
      <div class="note">公共窗 ${H.window[0]} → ${H.window[1]}（${H.weeks} 周）。DSR 按选中书数 N=${names.length} 打折（另列 N=20 保守档）；
      bootstrap = 周块 L=8、2000 次的 5–95% 置信区间；择时差 = 8% 波动目标 timed − 同平均暴露 static；头部流动性分位越低越薄。</div>
      <table><tr><th>book</th><th>周</th><th>年化</th><th>Sharpe</th><th>MDD</th>
      <th>超额bps</th><th>t</th><th>PSR</th><th>DSR(N)</th><th>DSR(20)</th>
      <th>超额CI</th><th>SharpeCI</th><th>择时差bps(t)</th><th>β</th><th>头部分位</th></tr>`;
    names.forEach(n=>{ const b=H.books[n]; const v=b.vol_timing||{};
      h+=`<tr><td title="${n}">${n}</td><td>${b.weeks}</td><td>${fm(b.ann*100)}</td>`+
         `<td class="${b.sharpe===Math.max(...names.map(x=>H.books[x].sharpe))?'best':''}">${fm(b.sharpe,3)}</td>`+
         `<td>${fm(b.mdd*100)}</td><td>${fm(b.exc_bps)}</td><td>${fm(b.exc_t,2)}</td>`+
         `<td>${fm(b.psr,3)}</td><td class="${b.dsr===bestD?'best':''}">${fm(b.dsr,3)}</td><td>${fm(b.dsr20,3)}</td>`+
         `<td>[${b.boot_mean_ci[0]},${b.boot_mean_ci[1]}]</td><td>[${b.boot_sharpe_ci[0]},${b.boot_sharpe_ci[1]}]</td>`+
         `<td>${v.diff_bps!==undefined?fm(v.diff_bps)+'('+fm(v.diff_t,2)+')':'—'}</td>`+
         `<td>${v.mean_beta!==undefined?fm(v.mean_beta,2):'—'}</td>`+
         `<td>${b.head_apct!==null&&b.head_apct!==undefined?fm(b.head_apct,3):'—'}</td></tr>`;});
    h+='</table>';
    h+=`<div class="note">PBO/CSCV = ${fm(H.pbo.pbo*100,1)}%（${H.pbo.n_combos} 组合，16 块）；IS 最优被选中次数：`+
       names.map(n=>`${n}=${H.pbo.selected_counts[names.indexOf(n)]||0}`).join('、')+
       `。经验法则：DSR(20)≥0.95 且 PBO&lt;50% 再看账本；bootstrap CI 跨 0 的超额不要当真。</div>`;
  }
  document.getElementById('out').appendChild(el);
}
init();
</script></body></html>"""

@app.get('/')
def index():
    return render_template_string(PAGE)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--port', type=int, default=8502)
    ap.add_argument('--host', default='127.0.0.1')
    a = ap.parse_args()
    print(f'compare app: http://{a.host}:{a.port}/  (root: {ROOT / "outputs"})')
    app.run(host=a.host, port=a.port, debug=False)
