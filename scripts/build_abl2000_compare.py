"""Build the ablation comparison webpage for the abl2000 experiment.

Collects the ens3 (or 3seed-merge) books of the three abl2000 arms plus the
frozen 2004 baselines, aligns them on the common test window, computes paired
weekly checks against the canonical reference, and writes a self-contained
HTML page (Plotly CDN + inline JSON) to outputs/abl2000_compare/compare.html.

Usage:  python scripts/build_abl2000_compare.py [--out outputs/abl2000_compare]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_monopen_baseline import load_curve, summarise, tstat  # noqa: E402

# run dir -> display name
RUNS = [
    ('merge_monopen_attnenc_d128h4_3seed',
     'Baseline (2004-2018 training, canonical d128h4 3seed fusion)', 'ref'),
    ('real_hierarchical_580_path30_2004_train0418_val1821_monopen_ep_e8_ens3',
     'Old 2004 baseline (mamba, historical reference 2026-10-24)', 'old'),
    ('abl2000_base_ens3',
     'abl2000_base · 30 features (2000-2026 akshare hfq dataset)', 'arm'),
    ('abl2000_fin2_ens3',
     'abl2000_fin2 · 32 features (+ net profit growth, + OCF yield)', 'arm'),
    ('abl2000_fin3_ens3',
     'abl2000_fin3 · 33 features (+ book-to-market ratio)', 'arm'),
]
ALSO = [  # appended when they exist (fusions built overnight)
    ('merge_abl2000_fin2_3seed', 'abl2000_fin2 3seed 融合', 'arm'),
    ('merge_abl2000_fin3_3seed', 'abl2000_fin3 3seed 融合', 'arm'),
    ('merge_abl2000_fin2_r2023_5seed',
     'abl2000_fin2 recency 5seed 融合（训练→2023-10，验证 2023-11 起）', 'arm'),
    ('merge_abl2000_fin2_r2023_5seed_val',
     'abl2000_fin2 recency 5seed · 验证窗书（2023-11→2026-08）', 'arm'),
]


def metrics_row(run, name):
    try:
        s, c = summarise(run)
    except Exception as e:
        return None, None, str(e)
    return dict(run=run, name=name, **s), c, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='outputs/abl2000_compare')
    a = ap.parse_args()
    out_dir = ROOT / a.out
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, curves, errors = [], {}, []
    for run, name, kind in RUNS + [x for x in ALSO if (ROOT / 'outputs' / x[0]).exists()]:
        row, curve, err = metrics_row(run, name)
        if row is None:
            errors.append(f'{run}: {err}')
            continue
        rows.append(dict(row, kind=kind))
        curves[run] = curve
    if not curves:
        raise SystemExit('no runnable books found')

    # ---- common test window: intersection of the CORE runs only ----------
    core = [r for r, n, k in RUNS]
    common = None
    for run in core:
        if run not in curves:
            continue
        c = curves[run]
        common = set(c.date) if common is None else (common & set(c.date))
    common = pd.DatetimeIndex(sorted(common))
    print(f'common test window: {common.min().date()} .. {common.max().date()} '
          f'({len(common)} weeks)')

    ref_run = 'merge_monopen_attnenc_d128h4_3seed'
    ref_curve = curves[ref_run].set_index('date').loc[common]

    # ---- per-run stats on the common window + paired checks ---------------
    stats = []
    for r in rows:
        c_all = curves[r['run']].set_index('date')
        idx = common.intersection(c_all.index)
        if len(idx) < 20:
            errors.append(f'{r["run"]}: only {len(idx)} weeks in common window, skipped')
            continue
        c = c_all.loc[idx]
        ex = c.excess.to_numpy(float)
        d = ex - ref_curve.loc[idx].excess.to_numpy(float)
        eq = (1 + c.long_net_return).cumprod()
        years = c.groupby(c.index.year).excess.apply(
            lambda s: (1 + s).prod() - 1).round(4)
        stats.append(dict(
            run=r['run'], name=r['name'], kind=r['kind'],
            rank_ic=r['rank_ic'], net_ann=r['net_ann'], sharpe=r['sharpe'],
            maxdd=r['maxdd'], turnover=r['turnover'],
            excess_bps=round(float(np.mean(ex) * 1e4), 1),
            excess_t=round(tstat(ex), 2),
            paired_bps=round(float(np.mean(d) * 1e4), 1),
            paired_t=round(tstat(d), 2),
            win_rate=round(float(np.mean(d > 0)), 3),
            curve_dates=[str(x.date()) for x in c.index],
            curve_eq=[round(float(x), 4) for x in eq],
            curve_bm=[round(float(x), 4) for x in
                      (1 + c.benchmark_net_return).cumprod()],
            yearly={str(k): float(v) for k, v in years.items()},
        ))
    order = {'arm': 0, 'ref': 1, 'old': 2}
    stats.sort(key=lambda s: (order[s['kind']], -s['sharpe']))

    cfg = yaml.safe_load((ROOT / 'configs/hierarchical_580_monopen_baseline.yaml')
                         .read_text(encoding='utf-8'))
    payload = dict(
        generated=str(pd.Timestamp.now()),
        common_window=[str(common.min().date()), str(common.max().date())],
        n_weeks=len(common),
        cost_bps=cfg.get('transaction_cost_bps'),
        top_n=cfg.get('long_top_n'),
        stats=stats, errors=errors,
    )
    (out_dir / 'compare_data.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')

    html = BUILD_TEMPLATE.replace('__DATA__', json.dumps(payload, ensure_ascii=False))
    page = out_dir / 'compare.html'
    page.write_text(html, encoding='utf-8')
    print(f'wrote {page}')

    tbl = pd.DataFrame(stats)[['name', 'rank_ic', 'net_ann', 'sharpe', 'maxdd',
                               'excess_bps', 'excess_t', 'paired_bps', 'paired_t']]
    with pd.option_context('display.width', 160):
        print(tbl.to_string(index=False))


BUILD_TEMPLATE = """<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>abl2000 特征消融对比</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
 body{margin:0;background:#0b1220;color:#dbe8f8;font-family:Inter,'Microsoft YaHei',sans-serif}
 .wrap{max-width:1180px;margin:0 auto;padding:24px 16px 60px}
 h1{font-size:22px;margin:8px 0 2px} .sub{color:#8aa2c2;font-size:13px;margin-bottom:18px}
 table{border-collapse:collapse;width:100%;font-size:13.5px;margin:10px 0 22px}
 th,td{padding:7px 10px;border-bottom:1px solid #22344d;text-align:right}
 th:first-child,td:first-child{text-align:left}
 th{color:#9fc3f0;font-weight:600;border-bottom:1.5px solid #3a567e}
 tr.ref td{color:#9fb0c5} tr.old td{color:#7d90aa;font-size:12.5px}
 tr.best td{background:#12233c}
 .good{color:#43d19e}.bad{color:#ff7882}.warn{color:#ffc857}
 .card{background:#101b2e;border:1px solid #22344d;border-radius:10px;padding:14px 16px;margin:14px 0}
 .meta{color:#8aa2c2;font-size:12px;line-height:1.7;margin-top:8px}
 a{color:#72b7ff}
</style></head><body><div class="wrap">
<h1>abl2000 特征消融对比 · 财务特征增量</h1>
<div class="sub" id="sub"></div>
<div class="card"><div id="eq"></div></div>
<div class="card"><div id="yearly"></div></div>
<div class="card"><table id="tbl"><thead><tr>
<th>组合</th><th>RankIC</th><th>净年化</th><th>净Sharpe</th><th>最大回撤</th>
<th>超额bps/周</th><th>超额t</th><th>vs 基准<br>bps/周</th><th>vs 基准<br>paired t</th><th>胜率</th>
</tr></thead><tbody></tbody></table>
<div class="meta" id="meta"></div></div>
<div class="card"><div class="meta" id="notes"></div></div>
</div>
<script>
const D = __DATA__;
const fmtPct=(v,d=1)=>Number.isFinite(v)?(v*100).toFixed(d)+'%':'—';
const num=(v,d=3)=>Number.isFinite(v)?Number(v).toFixed(d):'—';
document.getElementById('sub').textContent =
  `公共测试窗 ${D.common_window[0]} → ${D.common_window[1]}（${D.n_weeks} 周）· ` +
  `周一开盘执行 · 多头 Top-${D.top_n} 等权 · 单边 ${D.cost_bps}bps · 生成于 ${D.generated.slice(0,16)}`;
const layout={paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',
 font:{color:'#dbe8f8',size:12},margin:{l:56,r:16,t:12,b:44},hovermode:'x unified',
 xaxis:{gridcolor:'#22344d'},yaxis:{gridcolor:'#22344d',title:'累计净值'},legend:{orientation:'h',y:1.1}};
const COLORS=['#43d19e','#72b7ff','#ffc857','#ff7882','#c792ea','#4dd0c4','#8de8c0'];
// equity chart
{
 const arms=D.stats.filter(s=>s.kind==='arm'), others=D.stats.filter(s=>s.kind!=='arm');
 const traces=[];
 others.forEach((s,i)=>traces.push({x:s.curve_dates,y:s.curve_eq,name:s.name,
   line:{color:'#8aa2c2',width:1.6,dash:(s.kind==='ref'?'dot':'dash')},hovertemplate:'%{x}<br>%{y:.3f}<extra>'+s.run+'</extra>'}));
 arms.forEach((s,i)=>traces.push({x:s.curve_dates,y:s.curve_eq,name:s.name,
   line:{color:COLORS[i%COLORS.length],width:2.2},hovertemplate:'%{x}<br>%{y:.3f}<extra>'+s.run+'</extra>'}));
 traces.push({x:arms[0].curve_dates,y:arms[0].curve_bm,name:'基准（等权全池）',
   line:{color:'#5a6d88',width:1.2},hovertemplate:'%{x}<br>%{y:.3f}<extra>benchmark</extra>'});
 Plotly.newPlot('eq',traces,{...layout,title:{text:'多头净值（含成本）· 公共测试窗',font:{size:14}},...{}});
}
// yearly bars
{
 const years=[...new Set(D.stats.flatMap(s=>Object.keys(s.yearly)))].sort();
 const arms=D.stats.filter(s=>s.kind!=='old');
 const traces=arms.map((s,i)=>({x:years,y:years.map(y=>(s.yearly[y]??null)*100),
   name:s.name,type:'bar',marker:{color:COLORS[i%COLORS.length],opacity:s.kind==='ref'?0.55:0.9}}));
 Plotly.newPlot('yearly',traces,{...layout,barmode:'group',
   title:{text:'分年度超额收益 %（多头 - 等权基准）',font:{size:14}},
   yaxis:{gridcolor:'#22344d',title:'年度超额 %'},margin:{l:56,r:16,t:40,b:44}});
}
// table
{
 const bestArm=D.stats.filter(s=>s.kind==='arm').sort((a,b)=>b.sharpe-a.sharpe)[0];
 const tb=document.querySelector('#tbl tbody');
 D.stats.forEach(s=>{
  const tr=document.createElement('tr');
  if(s.kind==='ref')tr.className='ref';else if(s.kind==='old')tr.className='old';
  else if(s===bestArm)tr.className='best';
  const cls=v=>v>0?'good':(v<0?'bad':'');
  tr.innerHTML=`<td>${s.name}</td><td class="${cls(s.rank_ic)}">${num(s.rank_ic,4)}</td>
   <td>${fmtPct(s.net_ann)}</td><td class="${cls(s.sharpe)}">${num(s.sharpe,3)}</td>
   <td class="bad">${fmtPct(s.maxdd)}</td><td>${num(s.excess_bps,1)}</td>
   <td class="${cls(s.excess_t)}">${num(s.excess_t,2)}</td>
   <td class="${cls(s.paired_bps)}">${s.kind==='ref'?'—':num(s.paired_bps,1)}</td>
   <td class="${cls(s.paired_t)}">${s.kind==='ref'?'—':num(s.paired_t,2)}</td>
   <td>${s.kind==='ref'?'—':fmtPct(s.win_rate,0)}</td>`;
  tb.appendChild(tr);
 });
 const lines=[`口径：每个组合均为 z-score±1 融合书（ens3 = 验证最优 epoch ±1；3seed/5seed 版本为多 seed 融合书再融合）。`,
  `基准（paired 对照）= ${D.stats.find(s=>s.kind==='ref').run}，同为 2021-01-08 起的测试窗。`,
  `数据：abl2000 三臂用 2000-2026 全量 akshare 后复权数据集（单源、无拼接缝）；2004 baseline 用项目原有 yahoo 前复权数据集。`,
  `深链：实验页 <a href="http://127.0.0.1:8501/?experiment=NAME" target="_blank">127.0.0.1:8501/?experiment=NAME</a>（需先启动 dashboard/app.py）。`];
 if(D.errors.length)lines.push('<span class="warn">缺失：'+D.errors.join('；')+'</span>');
 document.getElementById('notes').innerHTML=lines.join('<br>');
}
</script></body></html>
"""

if __name__ == "__main__":
    main()
