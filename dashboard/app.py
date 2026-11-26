"""Interactive dashboard for quant MVP experiment outputs.

Run from the repository root with::

    python dashboard/app.py --output-root outputs

The app uses Plotly from its public CDN and Flask, so it needs no frontend
build step. It discovers every output directory containing metrics.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
import yaml
from flask import Flask, jsonify, render_template_string, send_file
try:
    from quant_mvp.engine import signal_quality_metrics
except Exception:
    # Running ``python dashboard/app.py`` from the repository root does not
    # automatically add ``src`` to sys.path; make the optional lazy metrics
    # calculation work in that invocation too.
    _src = str(Path(__file__).resolve().parents[1] / 'src')
    if _src not in sys.path:
        sys.path.insert(0, _src)
    try:
        from quant_mvp.engine import signal_quality_metrics
    except Exception:
        signal_quality_metrics = None

PAGE = r'''
<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Quant MVP · 回测监控台</title>
<script src="/vendor/plotly.min.js"></script><script>if(!window.Plotly){document.write('<scr'+'ipt src="https://cdn.plot.ly/plotly-2.35.2.min.js"><\/scr'+'ipt>')}</script>
<style>
:root{--bg:#0b1220;--panel:#111c2e;--muted:#9fb0c5;--text:#edf4ff;--line:#22344d;--accent:#4aa8ff;--good:#43d19e;--warn:#ffc857}
*{box-sizing:border-box}body{margin:0;background:linear-gradient(135deg,#09111e,#0d1728 60%,#101c30);color:var(--text);font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}.wrap{max-width:1500px;margin:0 auto;padding:26px 28px 40px}header{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;margin-bottom:22px}h1{margin:0 0 7px;font-size:29px;letter-spacing:.2px}.subtitle{color:var(--muted);font-size:14px}.toolbar{display:flex;align-items:center;gap:9px;color:var(--muted);font-size:13px}select,button{border:1px solid var(--line);border-radius:8px;background:#16253a;color:var(--text);padding:9px 11px;font-size:13px}button{cursor:pointer;background:#1c5487;border-color:#2b76b2}button:hover{background:#236ba7}.notice{display:none;border:1px solid #694e21;color:#ffd884;background:#3b2d14;border-radius:9px;padding:10px 13px;margin-bottom:16px;font-size:13px}.cards{display:grid;grid-template-columns:repeat(6,minmax(130px,1fr));gap:11px;margin:0 0 17px}.card{background:rgba(17,28,46,.93);border:1px solid var(--line);border-radius:11px;padding:14px 15px;min-height:78px}.label{color:var(--muted);font-size:12px;margin-bottom:8px}.value{color:var(--text);font-size:22px;font-weight:650;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.value.good{color:var(--good)}.value.warn{color:var(--warn)}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.panel{background:rgba(17,28,46,.94);border:1px solid var(--line);border-radius:11px;padding:15px 16px 10px;min-width:0}.panel h2{font-size:15px;margin:0 0 7px;font-weight:600}.plot{height:350px}.wide{grid-column:1/-1}.small{height:310px}.meta{margin-top:12px;color:var(--muted);font-size:12px;line-height:1.7}.tables{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}table{border-collapse:collapse;width:100%;font-size:12px}th,td{border-bottom:1px solid var(--line);padding:7px 6px;text-align:right}th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-weight:500}td.up{color:var(--good)}td.down{color:#ff7882}.empty{display:flex;align-items:center;justify-content:center;height:260px;color:var(--muted);font-size:13px}footer{color:#72849c;font-size:11px;padding:20px 2px 0}@media (max-width:950px){.cards{grid-template-columns:repeat(3,1fr)}.grid{grid-template-columns:1fr}.wide{grid-column:auto}.tables{grid-template-columns:1fr}header{align-items:flex-start;flex-direction:column}}@media (max-width:520px){.wrap{padding:18px 12px}.cards{grid-template-columns:repeat(2,1fr)}}
</style></head>
<body><main class="wrap">
<header><div><h1>Quant MVP · 回测监控台</h1><div class="subtitle">训练过程、横截面排序和样本外净值一览</div></div><div class="toolbar"><a href="/style-analysis" target="_blank" style="color:#72b7ff;white-space:nowrap">单头风格分析</a><label for="experiment">实验</label><select id="experiment"></select><label for="dateSelector">查看周期</label><select id="dateSelector" title="查看最近 10 个交易周期的预测"></select><button id="refresh">刷新</button></div></header>
<div id="notice" class="notice"></div>
<section id="longOnlySection" hidden>
<h2 id="longOnlyTitle">Top-20 纯多头</h2>
<div id="longCards" class="cards"></div>
<div class="grid"><div class="panel"><h2>做多净值与基准</h2><div id="longEquityPlot" class="plot"></div></div><div class="panel"><h2>相对基准表现</h2><div id="longExcessPlot" class="plot"></div></div><div class="panel"><h2>Top-20 每周超额收益</h2><div id="long20ExcessPlot" class="plot"></div></div></div>
<p id="longAssumptions" class="meta"></p><div class="panel"><h2>验证集选模</h2><p id="selectionMeta" class="meta"></p><div id="selectionTable"></div></div>
</section>
<h2 id="lsTitle">因子与多空辅助分析</h2><section class="cards"><div class="card"><div class="label">RankIC 均值</div><div id="rankic" class="value">—</div></div><div class="card"><div class="label">Normal IC</div><div id="normalIc" class="value">—</div></div><div class="card"><div class="label">ICIR</div><div id="icir" class="value">—</div></div><div class="card"><div class="label">IC t-stat / p</div><div id="icSig" class="value">—</div></div><div class="card"><div class="label">Top-Bottom Spread</div><div id="spread" class="value">—</div></div><div class="card"><div class="label">净多空最终净值</div><div id="equity" class="value good">—</div></div><div class="card"><div class="label">净 Sharpe</div><div id="sharpe" class="value">—</div></div><div class="card"><div class="label">最大回撤</div><div id="drawdown" class="value warn">—</div></div><div class="card"><div class="label">多空每边只数（10%）</div><div id="lsLegs" class="value">—</div></div><div class="card"><div id="universeLabel" class="label">股票 / 周数</div><div id="universe" class="value">—</div></div><div class="card"><div class="label">模型 / 设备</div><div id="backend" class="value" style="font-size:15px">—</div></div></section><section class="grid"><div class="panel wide"><h2>多空组合样本外净值（Gross / Net · 净按换手成本）</h2><div id="lsEquityPlot" class="plot"></div><div id="lsEquityMeta" class="meta"></div></div><div class="panel wide"><h2>多空每周净收益</h2><div id="lsRetPlot" class="plot"></div></div><div class="panel wide"><h2>多空（缓冲版）样本外净值：Top-20 做多 K=150 / Bottom-10 做空 K=100（Gross / Net）</h2><div id="lsBufPlot" class="plot"></div><div id="lsBufMeta" class="meta"></div></div><div class="panel"><h2>多空缓冲版 K 扫描：空头缓冲 K（多头固定 K=150）· 最终收益（验证集 + 测试集）</h2><div id="lsBufKReturnPlot" class="plot"></div></div><div class="panel"><h2>多空缓冲版 K 扫描：空头缓冲 K（多头固定 K=150）· 平均换手率</h2><div id="lsBufKTurnoverPlot" class="plot"></div><div id="lsBufKMeta" class="meta"></div></div><div class="panel wide"><h2>多空：做空数量扫描（空头无缓冲 N=0~100 · 多头固定 Top-20 缓冲 K=150）· 最终收益（验证集 + 测试集）</h2><div id="lsNReturnPlot" class="plot"></div><div id="lsNMeta" class="meta"></div></div></section>
<h2>因子与做多辅助分析（Top-10）</h2><section class="cards" id="long10Cards"></section><section class="grid"><div class="panel"><h2>Top-10 多头净值 vs 基准（毛/净）</h2><div id="long10EqPlot" class="plot"></div></div><div class="panel"><h2>Top-10 每周超额收益（低价一手 K=20 vs 基准）</h2><div id="long10ExcessPlot" class="plot"></div></div></section><p id="long10Meta" class="meta"></p>
<h2 id="holdTitle">长持策略：只要还在 Top-K 内就继续持有 · 默认 K=70</h2><section class="cards" id="hold70Cards"></section><section class="grid"><div class="panel"><h2>K 扫描（10~100，步长 5）：平均换手率</h2><div id="holdTurnoverPlot" class="plot"></div></div><div class="panel"><h2>K 扫描：最终收益（验证集 + 测试集）</h2><div id="holdReturnPlot" class="plot"></div></div><div class="panel wide"><h2>K 扫描明细（默认 K=70）</h2><div id="holdTable"></div></div><div class="panel"><h2>K=70 每周超额收益</h2><div id="hold70ExcessPlot" class="plot"></div></div></section><p id="holdMeta" class="meta"></p>
<h2 id="hold20Title">Top-20 长持策略：固定 20 只 · 跌出 Top-150 才换</h2><section class="cards" id="hold20Cards"></section><section class="grid"><div class="panel"><h2>K 扫描（20~200，步长 10）：平均换手率</h2><div id="hold20TurnoverPlot" class="plot"></div></div><div class="panel"><h2>K 扫描：最终收益（验证集 + 测试集）</h2><div id="hold20ReturnPlot" class="plot"></div></div><div class="panel wide"><h2>K 扫描明细（默认 K=150）</h2><div id="hold20Table"></div></div><div class="panel"><h2>K=150 每周超额收益</h2><div id="hold20ExcessPlot" class="plot"></div></div></section><p id="hold20Meta" class="meta"></p>
<section class="grid"><div class="panel wide"><h2>Top-10 / Top-20 / 基准 净值对比（无缓冲 vs 有缓冲，毛/净）</h2><div id="longComparePlot" class="plot"></div><div id="longCompareMeta" class="meta"></div></div><div class="panel wide"><h2>Top-1~30 策略收益率曲线</h2><div id="topnPlot" class="plot"></div><div id="topnMeta" class="meta"></div></div><div class="panel"><h2>Top-1~30：k 与总收益</h2><div id="kSweepPlot" class="plot"></div></div><div class="panel"><h2>动量回看 n 周：动态k总收益（测试 vs 验证）</h2><div id="lagSweepPlot" class="plot"></div><div id="lagSweepMeta" class="meta"></div></div><div class="panel"><h2>验证集最优动量：每周选取的 Top-k</h2><div id="kSeriesPlot" class="plot"></div></div><div class="panel wide"><h2>凯利仓位控制：Top-10 / Top-20（直接 vs 凯利）</h2><div id="kellyPlot" class="plot"></div><div id="kellyMeta" class="meta"></div></div><div class="panel" id="gatePanel" hidden><h2>关系层门控 tanh(θ) 与验证 ICIR</h2><div id="gatePlot" class="plot"></div></div><div class="panel" id="etaPanel" hidden><h2>分数的行业暴露 η² 与验证 RankIC</h2><div id="etaPlot" class="plot"></div></div><div class="panel"><h2 id="rankicTitle">每周 RankIC</h2><div id="rankicPlot" class="plot"></div></div><div class="panel"><h2>因子信号质量</h2><div id="qualityPlot" class="plot"></div><div id="qualityMeta" class="meta"></div></div><div class="panel wide"><h2 id="scatterTitle">最新交易周：模型分数与实际收益</h2><div id="scatterPlot" class="plot small"></div><div id="latestMeta" class="meta"></div></div><div class="panel wide"><h2 id="rankingTitle">最新交易周排名</h2><div class="tables"><div><div class="label">做多候选（分数最高）</div><div id="longTable"></div></div><div><div class="label">做空候选（分数最低）</div><div id="shortTable"></div></div></div></div></section>
<footer>数据由本地 outputs 目录自动发现；图表只展示实验产物，不代表未来收益。选择其他实验或重新运行训练后点击“刷新”。</footer>
</main>
<script>
const plotConfig={responsive:true,displaylogo:false,modeBarButtonsToRemove:['lasso2d','select2d']};const layoutBase={paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font:{color:'#dbe8f8',size:11},margin:{l:48,r:20,t:16,b:40},hovermode:'x unified',hoverlabel:{bgcolor:'#04080f',bordercolor:'#4aa8ff',font:{color:'#ffffff',size:12.5,family:'Inter,ui-sans-serif,system-ui,sans-serif'},namelength:-1},xaxis:{gridcolor:'#22344d',zerolinecolor:'#22344d'},yaxis:{gridcolor:'#22344d',zerolinecolor:'#22344d'}};const pct=(v,digits=2)=>Number.isFinite(v)?(v*100).toFixed(digits)+'%':'—';const num=(v,digits=3)=>Number.isFinite(v)?Number(v).toFixed(digits):'—';function setText(id,val,cls=''){const e=document.getElementById(id);e.textContent=val;e.className='value '+cls}function layout(extra={}){return Object.assign({},layoutBase,extra)}function table(rows){if(!rows||!rows.length)return '<div class="empty">暂无数据</div>';let h='<table><thead><tr><th>股票</th><th>模型分数</th><th>实际收益</th></tr></thead><tbody>';rows.forEach(r=>{const c=(r.realized_return||0)>=0?'up':'down';h+=`<tr><td>${r.symbol}</td><td>${num(r.score,4)}</td><td class="${c}">${pct(r.realized_return)}</td></tr>`});return h+'</tbody></table>'}async function api(url){const r=await fetch(url);if(!r.ok)throw new Error(await r.text());return await r.json()}let experimentData=null;let weeklyMode=true;function renderSnapshot(lp){if(!lp)return;drawScatter(lp);document.getElementById('longTable').innerHTML=table(lp.long);document.getElementById('shortTable').innerHTML=table(lp.short);document.getElementById('latestMeta').textContent=lp.date?`日期：${lp.date} · 股票数：${lp.count} · RankIC：${num(lp.rank_ic,3)}${((experimentData&&experimentData.unfinished_dates)||[]).length?` · 最新未实现周 ${experimentData.unfinished_dates.join('、')}（收盘价已有、T+2 开盘价未到，收益与 RankIC 待定），已改用最近完整周展示`:''}`:'暂无预测数据';document.getElementById('scatterTitle').textContent=weeklyMode?`${lp.date||'最新交易周'}：模型分数与实际收益`:`${lp.date||'最新交易日'}：模型分数与实际收益`;document.getElementById('rankingTitle').textContent=weeklyMode?`${lp.date||'最新交易周'}排名`:`${lp.date||'最新交易日'}排名`}function populateDateSelector(dates){const s=document.getElementById('dateSelector');const old=s.value;s.innerHTML='';(dates||[]).forEach(d=>{const o=document.createElement('option');o.value=d;o.textContent=d;s.appendChild(o)});if(old&&(dates||[]).includes(old))s.value=old;else if(s.options.length)s.value=s.options[0].value;s.disabled=!s.options.length}function clearDashboard(){const n=document.getElementById('notice');n.textContent='';n.style.display='none';document.querySelectorAll('.plot[id]').forEach(el=>{try{Plotly.purge(el.id)}catch(e){}el.innerHTML=''});document.querySelectorAll('.meta').forEach(el=>{el.textContent=''});['holdTable','hold20Table','longTable','shortTable','selectionTable','hold70Cards','hold20Cards','long10Cards','longCards'].forEach(id=>{const el=document.getElementById(id);if(el)el.innerHTML=''});document.querySelectorAll('.card .value').forEach(el=>{el.textContent='—';el.className='value'});const ds=document.getElementById('dateSelector');if(ds){ds.innerHTML='';ds.disabled=true}experimentData=null}async function loadExperiments(){const x=await api('/api/experiments');const s=document.getElementById('experiment');const old=s.value||new URLSearchParams(location.search).get('experiment');s.innerHTML='';x.experiments.forEach(e=>{const o=document.createElement('option');o.value=e.name;o.textContent=e.name;s.appendChild(o)});if(x.experiments.some(e=>e.name===old))s.value=old;else if(x.default)s.value=x.default;if(s.value)await loadExperiment(s.value)}async function loadExperiment(name){const n=document.getElementById('notice');clearDashboard();n.textContent='正在加载 '+name+' …（首次计算约 30~90 秒）';n.style.display='block';try{const d=await api('/api/experiment/'+encodeURIComponent(name));experimentData=d;const m=d.metrics||{};const net=m.net||{};weeklyMode=m.frequency==='weekly';document.getElementById('universeLabel').textContent=`股票 / ${weeklyMode?'周数':'交易日'}`;const q=m.signal_quality||{};setText('rankic',num(m.rank_ic_mean,3),m.rank_ic_mean>0?'good':'warn');setText('normalIc',num(q.normal_ic_mean,3),q.normal_ic_mean>0?'good':'warn');setText('icir',num(q.icir,2),q.icir>0.5?'good':'warn');setText('icSig',Number.isFinite(q.ic_tstat)?`${num(q.ic_tstat,2)} / ${Number.isFinite(q.ic_pvalue)?q.ic_pvalue.toFixed(3):'—'}`:'—',q.ic_tstat&&Math.abs(q.ic_tstat)>2?'good':'warn');setText('spread',pct(q.top_bottom_spread_mean),q.top_bottom_spread_mean>0?'good':'warn');setText('equity',num(net.final_equity,3),net.final_equity>=1?'good':'warn');setText('sharpe',num(net.sharpe,2),net.sharpe>0?'good':'warn');setText('drawdown',pct(net.max_drawdown),net.max_drawdown>=-0.1?'good':'warn');setText('universe',`${m.n_stocks??'—'} / ${m.n_days??'—'}`);setText('backend',`${m.backend??'—'} · ${m.device??'—'}`);setText('lsLegs',d.ls_legs??'—');document.getElementById('lsTitle').textContent=d.ls_legs?`因子与多空辅助分析（多空各 Top-${d.ls_legs} = 股票池 10%）`:'因子与多空辅助分析';document.getElementById('rankicTitle').textContent=weeklyMode?'每周 RankIC':'每日 RankIC';drawLongOnly(d);drawLongShortEquity(d.equity,net,d.ls_legs);drawKSeries(d.dynamic_k);drawGate(d.training);drawEta(d.training);drawRankic(d.rankic);drawQuality(q);drawLong10(d.long10,d.long10_lots);drawTopN(d.topn_curves,d.dynamic_k);drawKSweep(d.k_sweep);drawLagSweep(d.lag_sweep,d.val_lag_sweep,d.val_lag_source);drawKelly(d.kelly);drawHold(d.hold_k_sweep,d.hold70,d.val_hold_k_sweep);drawHold20(d.hold20_k_sweep,d.hold20,d.hold20_lots,d.val_hold20_k_sweep);drawLongCompare(d);drawLsBuffered(d.hold20,d.short10);drawLsBufKSweep(d.short10_k_sweep,d.short10&&d.short10.cost_bps,d.val_short_k_sweep,d.val_note);drawLsNSweep(d.short_n_sweep,d.short10&&d.short10.cost_bps,d.val_short_n_sweep,d.val_note);populateDateSelector(d.recent_dates||[]);const lp=(d.recent_predictions||[])[0]||d.latest_predictions;renderSnapshot(lp);n.textContent='';n.style.display='none';const source=m.data_source||m.source||'';if(String(source).toLowerCase().includes('synthetic')){n.textContent='当前实验标记为合成数据；收益仅用于验证训练与回测链路。';n.style.display='block'}}catch(e){n.textContent='加载实验失败：'+e.message;n.style.display='block'}}function drawLongShortEquity(rows,st,legs){const meta=document.getElementById('lsEquityMeta');const cv=(rows||[]).filter(r=>Number.isFinite(r.net_equity));if(!cv.length){Plotly.purge('lsEquityPlot');Plotly.purge('lsRetPlot');if(meta)meta.textContent='';return}const x=cv.map(r=>r.date);const tr=[{x,y:cv.map(r=>r.net_equity),name:'Net 多空（含成本）',line:{color:'#43d19e',width:2.2},hovertemplate:'%{x}<br>净净值=%{y:.3f}<extra></extra>'}];const hasG=cv.some(r=>Number.isFinite(r.gross_equity));if(hasG)tr.unshift({x,y:cv.map(r=>r.gross_equity),name:'Gross 多空（无成本）',line:{color:'#72b7ff',width:1.6,dash:'dash'},hovertemplate:'%{x}<br>毛净值=%{y:.3f}<extra></extra>'});Plotly.react('lsEquityPlot',tr,layout({yaxis:{title:'净值（初始=1）',gridcolor:'#22344d'},legend:{orientation:'h',y:1.14}}),plotConfig);Plotly.react('lsRetPlot',[{x,y:cv.map(r=>r.net_return),type:'bar',name:'多空每周净收益',marker:{color:cv.map(r=>r.net_return>=0?'#43d19e':'#ff7882')},hovertemplate:'%{x}<br>净收益=%{y:.2%}<extra></extra>'}],layout({yaxis:{title:'每周净收益',tickformat:'.1%',gridcolor:'#22344d'},showlegend:false}),plotConfig);if(meta){const n=st||{};const cb=experimentData&&experimentData.metrics?(experimentData.metrics.transaction_cost_bps??experimentData.metrics.cost_bps):NaN;const g=hasG?cv[cv.length-1].gross_equity-1:null;meta.textContent=`口径：每周按模型分数重排，多空各 ${legs??'—'} 只（股票池 10%）、等权，单边 ${num(cb,0)}bps 成本、收盘价成交；净=按成分更替换手扣成本（买卖双边合计，平均换手 ${num(n.mean_turnover,2)}/期），毛=不计成本。净累计 ${pct(n.final_equity-1)}（净值 ${num(n.final_equity,3)}）${Number.isFinite(g)?`、毛累计 ${pct(g)}（成本拖累 ${pct((n.final_equity-1)-g)}）`:''}、每期均值 ${pct(n.mean_period)}、Sharpe ${num(n.sharpe,2)}、最大回撤 ${pct(n.max_drawdown)}、${cv.length} 期。蓝虚线=毛净值，绿实线=净净值。`}}function drawLsBuffered(hold20,short20){const meta=document.getElementById('lsBufMeta');const L=(hold20&&hold20.curve)||[],S=(short20&&short20.curve)||[];if(!L.length||!S.length){Plotly.purge('lsBufPlot');if(meta)meta.textContent='';return}const sm={};S.forEach(r=>{sm[r.date]=r});const rows=[];L.forEach(r=>{const s=sm[r.date];if(s&&Number.isFinite(r.long_net_return)&&Number.isFinite(s.short_net_return))rows.push({d:r.date,n:0.5*(r.long_net_return+s.short_net_return),g:0.5*(r.long_gross_return+s.short_gross_return)})});if(!rows.length){Plotly.purge('lsBufPlot');if(meta)meta.textContent='';return}let en=1,eg=1;const x=[],yn=[],yg=[],rn=[];rows.forEach(r=>{en*=1+r.n;eg*=1+r.g;x.push(r.d);yn.push(en);yg.push(eg);rn.push(r.n)});Plotly.react('lsBufPlot',[{x,y:yg,name:'Gross 多空（无成本）',line:{color:'#72b7ff',width:1.6,dash:'dash'},hovertemplate:'%{x}<br>毛净值=%{y:.3f}<extra></extra>'},{x,y:yn,name:'Net 多空（含成本）',line:{color:'#43d19e',width:2.2},hovertemplate:'%{x}<br>净净值=%{y:.3f}<extra></extra>'}],layout({yaxis:{title:'净值（初始=1）',gridcolor:'#22344d'},legend:{orientation:'h',y:1.14}}),plotConfig);if(meta){const n=rows.length;const mean=rn.reduce((a,b)=>a+b,0)/n;const sd=Math.sqrt(rn.reduce((a,b)=>a+(b-mean)*(b-mean),0)/Math.max(n-1,1));const sharpe=sd>0?mean/sd*Math.sqrt(52):0;let peak=1,mdd=0;yn.forEach(v=>{peak=Math.max(peak,v);mdd=Math.min(mdd,v/peak-1)});const ann=Math.pow(en,52/n)-1;meta.textContent=`口径：多头 Top-20、空头 Bottom-10（多头 20 只、空头 10 只、等权，各半资金 0.5×(多+空)），缓冲：多头 K=150（跌出前 150 名才卖）、空头 K=100（升出后 100 名才平），补入当前最强/最弱者；单边 ${num(hold20.cost_bps,0)}bps 成本、收盘价成交、停牌按 0 收益计数、不做期末清仓。净累计 ${pct(en-1)}（净值 ${num(en,3)}）、毛累计 ${pct(eg-1)}（成本拖累 ${pct((en-1)-(eg-1))}）、年化 ${pct(ann)}、Sharpe ${num(sharpe,2)}、最大回撤 ${pct(mdd)}、${n} 期。蓝虚线=毛净值，绿实线=净净值。`}}function drawLsBufKSweep(rows,costBps,valRows,valNote){const meta=document.getElementById('lsBufKMeta');const rs=(rows||[]).filter(r=>Number.isFinite(r.total_return));if(!rs.length){['lsBufKReturnPlot','lsBufKTurnoverPlot'].forEach(p=>Plotly.purge(p));if(meta)meta.textContent='';return}const x=rs.map(r=>r.k);const mk={size:7,color:rs.map(r=>r.k===100?'#ffc857':'#72b7ff'),line:{color:'#0b1220',width:1}};const vline={type:'line',x0:100,x1:100,y0:0,y1:1,yref:'paper',line:{color:'#ffc857',width:1,dash:'dot'}};const vr=(valRows||[]).filter(r=>Number.isFinite(r.total_return));const valTr=vr.length?{x:vr.map(r=>r.k),y:vr.map(r=>r.total_return),mode:'lines+markers',name:'验证集净累计（含成本）',line:{color:'#c792ea',width:2,dash:'dot'},marker:{size:6,color:'#c792ea',symbol:'diamond',line:{color:'#0b1220',width:1}},hovertemplate:'空头K=%{x}<br>验证集净累计=%{y:.1%}<extra></extra>'}:null;Plotly.react('lsBufKReturnPlot',[{x,y:rs.map(r=>r.total_return),mode:'lines+markers',name:'测试集净累计（含成本）',line:{color:'#43d19e',width:2},marker:mk,hovertemplate:'空头K=%{x}<br>测试集净累计=%{y:.1%}<extra></extra>'},{x,y:rs.map(r=>r.gross_total_return),mode:'lines',name:'测试集毛累计（无成本）',line:{color:'#9fb0c5',width:1.5,dash:'dash'},hovertemplate:'空头K=%{x}<br>测试集毛累计=%{y:.1%}<extra></extra>'}].concat(valTr?[valTr]:[]),layout({xaxis:{title:'空头缓冲 K（升出后 K 名才平仓）',dtick:10,gridcolor:'#22344d'},yaxis:{title:'多空最终累计收益',tickformat:'.0%',gridcolor:'#22344d'},legend:{orientation:'h',y:1.18},shapes:[vline]}),plotConfig);Plotly.react('lsBufKTurnoverPlot',[{x,y:rs.map(r=>r.mean_turnover),mode:'lines+markers',name:'多空组合',line:{color:'#72b7ff',width:2},marker:mk,hovertemplate:'空头K=%{x}<br>组合换手=%{y:.1%}<extra></extra>'},{x,y:rs.map(r=>r.short_mean_turnover),mode:'lines',name:'空头腿',line:{color:'#ff7882',width:1.5,dash:'dash'},hovertemplate:'空头K=%{x}<br>空头换手=%{y:.1%}<extra></extra>'}],layout({xaxis:{title:'空头缓冲 K',dtick:10,gridcolor:'#22344d'},yaxis:{title:'平均周换手率',tickformat:'.0%',gridcolor:'#22344d'},legend:{orientation:'h',y:1.18},shapes:[vline]}),plotConfig);if(meta){const d100=rs.find(r=>r.k===100);const best=rs.reduce((a,b)=>(b.total_return>a.total_return?b:a),rs[0]);meta.textContent=`口径：多头固定 Top-20 做多、缓冲 K=150 不变；空头 Bottom-10 做空，缓冲 K 从 10 扫到 200（步长 10）——K 越小平仓越勤（K=10 等同每周重排），K 越大拿得越久。多空组合=0.5×多头+0.5×空头周收益，组合换手=0.5×(多头+空头换手)；多头腿不随 K 变化，曲线差异全部来自空头缓冲。黄色标记=默认 K=100：净累计 ${pct(d100&&d100.total_return)}、毛累计 ${pct(d100&&d100.gross_total_return)}、组合平均换手 ${pct(d100&&d100.mean_turnover)}（空头腿 ${pct(d100&&d100.short_mean_turnover)}）；扫描最优 K=${best.k}（净累计 ${pct(best.total_return)}）。单边成本 ${num(costBps,0)}bps。`+(vr.length?` 验证集同区间扫描（${vr.length} 点）：默认 K=100 净累计 ${pct((vr.find(r=>r.k===100)||{}).total_return)}、最优 K=${vr.reduce((a,b)=>(b.total_return>a.total_return?b:a),vr[0]).k}（净累计 ${pct(vr.reduce((a,b)=>(b.total_return>a.total_return?b:a),vr[0]).total_return)}）。${valNote||''}`:'')}}function drawLsNSweep(rows,costBps,valRows,valNote){const meta=document.getElementById('lsNMeta');const rs=(rows||[]).filter(r=>Number.isFinite(r.total_return));if(!rs.length){Plotly.purge('lsNReturnPlot');if(meta)meta.textContent='';return}const x=rs.map(r=>r.n);const mk={size:7,color:rs.map(r=>r.n===10?'#ffc857':'#72b7ff'),line:{color:'#0b1220',width:1}};const vline={type:'line',x0:10,x1:10,y0:0,y1:1,yref:'paper',line:{color:'#ffc857',width:1,dash:'dot'}};const vr=(valRows||[]).filter(r=>Number.isFinite(r.total_return));const valTr=vr.length?{x:vr.map(r=>r.n),y:vr.map(r=>r.total_return),mode:'lines+markers',name:'验证集净累计（含成本）',line:{color:'#c792ea',width:2,dash:'dot'},marker:{size:6,color:'#c792ea',symbol:'diamond',line:{color:'#0b1220',width:1}},hovertemplate:'空头N=%{x}<br>验证集净累计=%{y:.1%}<extra></extra>'}:null;Plotly.react('lsNReturnPlot',[{x,y:rs.map(r=>r.total_return),mode:'lines+markers',name:'测试集净累计（含成本）',line:{color:'#43d19e',width:2},marker:mk,hovertemplate:'空头N=%{x}<br>测试集净累计=%{y:.1%}<extra></extra>'},{x,y:rs.map(r=>r.gross_total_return),mode:'lines',name:'测试集毛累计（无成本）',line:{color:'#9fb0c5',width:1.5,dash:'dash'},hovertemplate:'空头N=%{x}<br>测试集毛累计=%{y:.1%}<extra></extra>'}].concat(valTr?[valTr]:[]),layout({xaxis:{title:'空头只数 N（无缓冲，每周重排最弱 N 只）',dtick:10,gridcolor:'#22344d'},yaxis:{title:'多空最终累计收益',tickformat:'.0%',gridcolor:'#22344d'},legend:{orientation:'h',y:1.18},shapes:[vline]}),plotConfig);if(meta){const d10=rs.find(r=>r.n===10);const best=rs.reduce((a,b)=>(b.total_return>a.total_return?b:a),rs[0]);meta.textContent=`口径：多头固定 Top-20 做多、缓冲 K=150（跌出前 150 名才卖）；空头 Bottom-N 做空、无缓冲（池子=Bottom-N，升出即平，等同每周按最弱 N 只重排），N 从 0 扫到 100（步长 10；N=0＝不做空，空头收益与换手均为 0，组合=0.5×多头，与其余 N 同口径）。多空组合=0.5×多头+0.5×空头周收益，组合换手=0.5×(多头+空头换手)。黄色标记=默认空头只数 N=10：净累计 ${pct(d10&&d10.total_return)}、毛累计 ${pct(d10&&d10.gross_total_return)}、组合平均换手 ${pct(d10&&d10.mean_turnover)}（空头腿 ${pct(d10&&d10.short_mean_turnover)}）；扫描最优 N=${best.n}（净累计 ${pct(best.total_return)}）。单边成本 ${num(costBps,0)}bps。`+(vr.length?` 验证集同区间扫描（${vr.length} 点）：默认 N=10 净累计 ${pct((vr.find(r=>r.n===10)||{}).total_return)}、最优 N=${vr.reduce((a,b)=>(b.total_return>a.total_return?b:a),vr[0]).n}（净累计 ${pct(vr.reduce((a,b)=>(b.total_return>a.total_return?b:a),vr[0]).total_return)}）。${valNote||''}`:'')}}function drawKSeries(dyn){const el='kSeriesPlot';const v=(dyn&&(dyn.val_best||dyn.test_best))||null;if(!v||!v.dates||!v.dates.length){Plotly.purge(el);return}Plotly.react(el,[{x:v.dates,y:v.k,mode:'lines',name:v.label||'每周选取的 k',line:{color:'#4dd0c4',width:1.8,shape:'hv'},hovertemplate:'%{x}<br>k=%{y}<extra></extra>'}],layout({yaxis:{title:'每周持有的 Top-k',dtick:2,range:[0,31],gridcolor:'#22344d'},xaxis:{gridcolor:'#22344d'},showlegend:false}),plotConfig)}function drawGate(a){const p=document.getElementById('gatePanel');if(!a||!a.length||!a.some(r=>Number.isFinite(r.gate_mean))){p.hidden=true;Plotly.purge('gatePlot');return}p.hidden=false;const x=a.map(r=>r.epoch);const l=layout({yaxis:{title:'tanh(θ) 门控',gridcolor:'#22344d'},xaxis:{title:'epoch',gridcolor:'#22344d'},legend:{orientation:'h',y:1.12}});l.yaxis2={title:'Val ICIR',overlaying:'y',side:'right',gridcolor:'#22344d'};const traces=[{x,y:a.map(r=>r.gate_mean),name:'门均值',line:{color:'#43d19e',width:2}},{x,y:a.map(r=>r.gate_max),name:'门最大值',line:{color:'#72b7ff',dash:'dot'}},{x,y:a.map(r=>r.gate_min),name:'门最小值',line:{color:'#ff9f68',dash:'dot'}}];if(a.some(r=>Number.isFinite(r.val_icir)))traces.push({x,y:a.map(r=>r.val_icir),name:'Val ICIR',yaxis:'y2',line:{color:'#c45cff',width:2}});if(a.some(r=>Number.isFinite(r.val_industry_ic)))traces.push({x,y:a.map(r=>r.val_industry_ic),name:'Val 行业超额 IC',yaxis:'y2',line:{color:'#8de8c0',width:2,dash:'dashdot'}});Plotly.react('gatePlot',traces,l,plotConfig)}function drawEta(a){const p=document.getElementById('etaPanel');if(!a||!a.length||!a.some(r=>Number.isFinite(r.val_score_eta2_industry))){p.hidden=true;Plotly.purge('etaPlot');return}p.hidden=false;const x=a.map(r=>r.epoch);const l=layout({yaxis:{title:'η²（分数被行业解释的方差占比）',gridcolor:'#22344d'},xaxis:{title:'epoch',gridcolor:'#22344d'},legend:{orientation:'h',y:1.12}});l.yaxis2={title:'Val RankIC',overlaying:'y',side:'right',gridcolor:'#22344d'};const traces=[{x,y:a.map(r=>r.val_score_eta2_industry),name:'验证分数 η²',line:{color:'#ff5c8d',width:2}}];if(a.some(r=>Number.isFinite(r.val_score_eta2_neutral)))traces.push({x,y:a.map(r=>r.val_score_eta2_neutral),name:'中性分数期望值',line:{color:'#8899aa',width:1.6,dash:'dash'}});if(a.some(r=>Number.isFinite(r.exposure_loss)))traces.push({x,y:a.map(r=>r.exposure_loss),name:'训练周 η²',line:{color:'#b08cff',width:1.6,dash:'dot'}});if(a.some(r=>Number.isFinite(r.val_rank_ic)))traces.push({x,y:a.map(r=>r.val_rank_ic),name:'Val RankIC',yaxis:'y2',line:{color:'#43d19e',width:2}});Plotly.react('etaPlot',traces,l,plotConfig)}
function drawRankic(a){if(!a||!a.length){Plotly.purge('rankicPlot');return}Plotly.react('rankicPlot',[{x:a.map(r=>r.date),y:a.map(r=>r.rank_ic),name:'RankIC',mode:'lines+markers',line:{color:'#43d19e',width:1.4},marker:{size:4}}],layout({yaxis:{title:'RankIC',gridcolor:'#22344d'},xaxis:{gridcolor:'#22344d'}}),plotConfig)}function drawQuality(q){if(!q||!q.group_returns||!q.group_returns.length){Plotly.purge('qualityPlot');return}const labels=q.group_returns.map((_,i)=>'G'+(i+1));const tr=[{x:labels,y:q.group_returns,name:'分组平均收益',type:'bar',marker:{color:q.group_returns,colorscale:'RdYlGn',cmid:0}}];Plotly.react('qualityPlot',tr,layout({yaxis:{title:'下一期收益',tickformat:'.1%',gridcolor:'#22344d'},xaxis:{title:'因子分组（低→高）',gridcolor:'#22344d'},showlegend:false}),plotConfig);document.getElementById('qualityMeta').textContent=`单调性相关：${num(q.monotonicity,3)} · 上升比例：${pct(q.monotonicity_ratio)} · 年化 Top-Bottom：${pct(q.top_bottom_spread_annualized)}`;}function drawScatter(p){if(!p||!p.rows||!p.rows.length){Plotly.purge('scatterPlot');return}Plotly.react('scatterPlot',[{x:p.rows.map(r=>r.score),y:p.rows.map(r=>r.realized_return),mode:'markers',text:p.rows.map(r=>r.symbol),hovertemplate:'%{text}<br>score=%{x:.4f}<br>收益=%{y:.2%}<extra></extra>',marker:{color:p.rows.map(r=>r.realized_return),colorscale:'RdYlGn',showscale:true,colorbar:{title:'收益'},size:7,opacity:.8}}],layout({xaxis:{title:'模型分数',gridcolor:'#22344d'},yaxis:{title:'下一周期实际收益',tickformat:'.1%',gridcolor:'#22344d'},hovermode:'closest'}),plotConfig)}function drawLong10(s,lots){const meta=document.getElementById('long10Meta');if(!s||!s.top_n){document.getElementById('long10Cards').innerHTML='';Plotly.purge('long10EqPlot');Plotly.purge('long10ExcessPlot');if(meta)meta.textContent='';return}const cards=[['Top-10 净累计',pct(s.net.total_return)],['多头平均超额 (bps/周)',num(1e4*s.excess_mean,1)],['超额 t 值',num(s.excess_t,2)],['多头周胜率',pct(s.hit_rate)],['多头净 Sharpe',num(s.net.sharpe,2)],['多头最大回撤',pct(s.net.max_drawdown)],['平均换手',pct(s.mean_turnover)],['相对基准累计',pct(s.relative_return)]];if(lots&&lots.stats){cards.push(['低价K20一手总收益',pct(lots.stats.total_return)],['低价K20一手净Sharpe',num(lots.stats.sharpe,2)],['所需资金(万)',num(lots.mean_capital_cny/1e4,1)],['持有只数',num(lots.mean_holdings,1)])}document.getElementById('long10Cards').innerHTML=cards.map(([k,v])=>`<div class="card"><div class="label">${k}</div><div class="value">${v}</div></div>`).join('');const curve=s.curve||[];if(!curve.length){Plotly.purge('long10EqPlot');Plotly.purge('long10ExcessPlot');if(meta)meta.textContent='';return}const x=curve.map(r=>r.date);const hasG=curve.some(r=>Number.isFinite(r.long_gross_equity));const eqTr=[{x,y:curve.map(r=>r.long_net_equity),name:'Top-10 等权净净值（含成本）',line:{color:'#43d19e',width:2.2}},{x,y:curve.map(r=>r.benchmark_net_equity),name:'基准净净值（含成本）',line:{color:'#9fb0c5',width:1.5,dash:'dash'}}];if(hasG){eqTr.push({x,y:curve.map(r=>r.long_gross_equity),name:'Top-10 等权毛净值（无成本）',line:{color:'#2f8f6d',width:1.4,dash:'dash'}});eqTr.push({x,y:curve.map(r=>r.benchmark_gross_equity),name:'基准毛净值（无成本）',line:{color:'#7f8ea1',width:1.1,dash:'dot'}})}if(lots&&lots.equity&&lots.equity.length){eqTr.unshift({x:lots.dates,y:lots.equity,name:'Top-10 低价一手（K=20）',line:{color:'#ffc857',width:2.6}})}Plotly.react('long10EqPlot',eqTr,layout({yaxis:{title:'净值',gridcolor:'#22344d'},legend:{orientation:'h',y:1.12}}),plotConfig);let exX=x,exY=curve.map(r=>r.long_net_return-r.benchmark_net_return),exName='等权版每周超额';if(lots&&lots.excess&&lots.excess.length){exX=lots.excess_dates;exY=lots.excess;exName='低价一手每周超额'}Plotly.react('long10ExcessPlot',[{x:exX,y:exY,type:'bar',name:exName,marker:{color:exY.map(e=>e>=0?'#43d19e':'#ff7882')}}],layout({yaxis:{title:'超额收益',tickformat:'.1%',gridcolor:'#22344d'},xaxis:{gridcolor:'#22344d'}}),plotConfig);if(meta)meta.textContent=lots&&lots.stats?`低价一手版规则（两段式）：每周五收盘按分数取前 ${lots.tier_k} 名候选池 → 池内选价格最便宜的 ${lots.top_n} 只 → 每只固定持有 1 手（100股），不管股价高低——组合收益按价格加权；卖出跌出目标者、买入新入选者，目标内不动；单边成本 ${lots.cost_bps}bps 按当周组合市值归一；停牌周无法卖出、顺延估值。所需资金=Σ100×股价：均值 ${num(lots.mean_capital_cny/1e4,1)} 万、区间 ${num(lots.min_capital_cny/1e4,1)}~${num(lots.max_capital_cny/1e4,1)} 万（${lots.weeks} 周，平均持有 ${num(lots.mean_holdings,1)} 只）。黄线=低价一手版，绿实线=分数等权净净值（含成本），绿虚线=分数等权毛净值（无成本），灰虚线=同池等权基准净，灰点线=基准毛；超额柱=低价一手周收益−基准。注：低价股的实际成交冲击与退市风险未建模，K=20 为事后参数。`:''}function drawTopN(c,dyn){const meta=document.getElementById('topnMeta');if(!c||!c.length){Plotly.purge('topnPlot');if(meta)meta.textContent='';return}const ns=Object.keys(c[0]).filter(k=>k.startsWith('rel_')).map(k=>parseInt(k.slice(4))).sort((a,b)=>a-b);const traces=[];if(ns.includes(10))traces.push({x:c.map(r=>r.date),y:c.map(r=>r.rel_10),name:'Top-10（0基准）',mode:'lines',hoverinfo:'skip',line:{color:'#9fb0c5',width:1.5}});ns.filter(n=>n!==10).forEach(n=>traces.push({x:c.map(r=>r.date),y:c.map(r=>r['rel_'+n]),name:'Top-'+n,mode:'lines',hoverinfo:'skip',line:{width:1}}));const styles=[{color:'#ffc857',dash:'dash'},{color:'#ff7f50',dash:'dot'},{color:'#b08cff',dash:'dashdot'}];const variants=Object.keys(dyn||{}).map(key=>dyn[key]).filter(s=>s&&(s.rel_equity||s.equity));variants.forEach((s,i)=>{traces.push({x:s.dates,y:s.rel_equity||s.equity,name:s.label,mode:'lines',line:Object.assign({width:2.8},styles[i%styles.length])})});Plotly.react('topnPlot',traces,layout({yaxis:{title:'相对 Top-10 累计超额',tickformat:'.0%',gridcolor:'#22344d'},legend:{orientation:'h',y:1.12}}),plotConfig);let text=`以 Top-10 为 0 基准：每条线 = (1+Top-k周收益)累计 ÷ (1+Top-10周收益)累计 − 1，衡量其它 k 相对 Top-10 的累计超额，0 线上方=优于 Top-10。悬停仅显示动态线（其余 Top-N 已隐藏以免气泡溢出）。`;if(variants.length)text+=' '+variants.map(s=>`${s.label}（绝对口径）：总收益 ${pct(s.total_return)}、Sharpe ${num(s.sharpe)}、k 切换 ${s.switches} 次`).join('；')+'。每期用“该期之前已实现”的各 k 净收益挑选本期 k，无前视；自适应启发式，样本内偏乐观。';if(meta)meta.textContent=text}
function drawKSweep(rows){if(!rows||!rows.length){Plotly.purge('kSweepPlot');return}Plotly.react('kSweepPlot',[{x:rows.map(r=>r.k),y:rows.map(r=>r.total_return),mode:'lines+markers',name:'测试期总收益',line:{color:'#72b7ff',width:2},marker:{size:8,color:rows.map(r=>r.total_return),colorscale:'RdYlGn',cmid:0,showscale:false,line:{color:'#0b1220',width:1}},hovertemplate:'k=%{x}<br>总收益=%{y:.2%}<extra></extra>'}],layout({xaxis:{title:'k（每周持有股票数）',dtick:1,gridcolor:'#22344d'},yaxis:{title:'测试期总收益',tickformat:'.1%',gridcolor:'#22344d'},showlegend:false}),plotConfig)}
function drawLagSweep(rows,vrows,source){const meta=document.getElementById('lagSweepMeta');if(!rows||!rows.length){Plotly.purge('lagSweepPlot');if(meta)meta.textContent='';return}const tr=[{x:rows.map(r=>r.lag),y:rows.map(r=>r.total_return),mode:'lines+markers',name:'测试集',line:{color:'#b08cff',width:2},marker:{size:7,color:'#b08cff',line:{color:'#0b1220',width:1}},hovertemplate:'测试集 n=%{x} 周<br>总收益=%{y:.2%}<extra></extra>'}];if(vrows&&vrows.length)tr.push({x:vrows.map(r=>r.lag),y:vrows.map(r=>r.total_return),mode:'lines+markers',name:'验证集',line:{color:'#4dd0c4',width:2},marker:{size:7,color:'#4dd0c4',line:{color:'#0b1220',width:1}},hovertemplate:'验证集 n=%{x} 周<br>总收益=%{y:.2%}<extra></extra>'});Plotly.react('lagSweepPlot',tr,layout({xaxis:{title:'动量回看 n（周）',dtick:1,gridcolor:'#22344d'},yaxis:{title:'动态k策略总收益',tickformat:'.1%',gridcolor:'#22344d'},legend:{orientation:'h',y:1.14}}),plotConfig);const bt=rows.reduce((a,b)=>((b.total_return??-1e9)>(a.total_return??-1e9))?b:a);let text=`测试集最优 n=${bt.lag} 周：总收益 ${pct(bt.total_return)}、Sharpe ${num(bt.sharpe)}、最大回撤 ${pct(bt.max_drawdown)}、k 切换 ${bt.switches} 次。`;if(vrows&&vrows.length){const bv=vrows.reduce((a,b)=>((b.total_return??-1e9)>(a.total_return??-1e9))?b:a);text+=`验证集最优 n=${bv.lag} 周：验证期总收益 ${pct(bv.total_return)}、Sharpe ${num(bv.sharpe)}、k 切换 ${bv.switches} 次。验证集选出的 n 才是可事前执行的规则，测试集最优只是乐观上界；两条曲线形状是否一致反映 n 的选择是否稳健。`;if(source)text+=` 注意：${source}。`}else{text+=' 验证集曲线不可用（该 run 未保存验证段预测）。'}if(meta)meta.textContent=text}
function drawKelly(s){const el='kellyPlot',meta=document.getElementById('kellyMeta');if(!s||!s.series){Plotly.purge(el);if(meta)meta.textContent='';return}const fam={10:{dir:'#ffc857',cont:'#ffd28a'},20:{dir:'#4aa8ff',cont:'#9fd8ff'}};const tr=[];Object.keys(s.series).map(Number).sort((a,b)=>a-b).forEach(k=>{const v=s.series[k],f=fam[k]||{dir:'#c9d6e8',cont:'#ffd28a'};tr.push({x:s.dates,y:v.direct_eq,name:'Top-'+k+' 直接满仓',line:{color:f.dir,width:2.2}});tr.push({x:s.dates,y:v.cont_eq,name:'Top-'+k+' 凯利·μ/σ²（均'+pct(v.avg_pos.cont,0)+'）',line:{color:f.cont,width:1.8,dash:'dot'}})});Plotly.react(el,tr,layout({yaxis:{title:'净值（初始=1）',gridcolor:'#22344d'},legend:{orientation:'h',y:1.14}}),plotConfig);if(meta)meta.textContent=`凯利仓位：连续法 f*=μ/σ²（用全分布、保留收益幅度信息）。用过去 ${s.window} 周滚动估计「下一周」的仓位（无前视），取半凯利（风险折半），截断到 [0,1]——不加杠杆、不做空、最低空仓；前 ${s.window} 周暖机期按满仓。图例括号内为各线的平均仓位；黄色系为 Top-10，蓝色系为 Top-20。`}
function drawHold(rows,s,valRows){const cards=document.getElementById('hold70Cards'),meta=document.getElementById('holdMeta'),tbl=document.getElementById('holdTable');if(!s||!s.net){if(cards)cards.innerHTML='';if(tbl)tbl.innerHTML='';['holdTurnoverPlot','holdReturnPlot','hold70ExcessPlot'].forEach(p=>Plotly.purge(p));if(meta)meta.textContent='';return}const n=s.net;const cds=[['K=70 净累计',pct(n.total_return)],['年化收益',pct(n.annualized_return)],['净 Sharpe',num(n.sharpe,2)],['最大回撤',pct(n.max_drawdown)],['平均换手',pct(s.mean_turnover)],['平均持有只数',num(s.mean_holdings,1)],['每周超额 (bps)',num(1e4*s.excess_mean,1)],['超额 t 值',num(s.excess_t,2)],['周胜率',pct(s.hit_rate)],['相对基准累计',pct(s.relative_return)]];cards.innerHTML=cds.map(([k,v])=>`<div class="card"><div class="label">${k}</div><div class="value">${v}</div></div>`).join('');const rs=rows||[];const mk={size:7,color:rs.map(r=>r.k===70?'#ffc857':'#72b7ff'),line:{color:'#0b1220',width:1}};const vline={type:'line',x0:70,x1:70,y0:0,y1:1,yref:'paper',line:{color:'#ffc857',width:1,dash:'dot'}};Plotly.react('holdTurnoverPlot',[{x:rs.map(r=>r.k),y:rs.map(r=>r.mean_turnover),mode:'lines+markers',name:'平均换手',line:{color:'#72b7ff',width:2},marker:mk,hovertemplate:'K=%{x}<br>平均换手=%{y:.1%}<extra></extra>'}],layout({xaxis:{title:'K（Top-K 持有上限）',dtick:5,gridcolor:'#22344d'},yaxis:{title:'平均换手率（卖出+买入）',tickformat:'.0%',gridcolor:'#22344d'},showlegend:false,shapes:[vline]}),plotConfig);const vr=(valRows||[]).filter(r=>Number.isFinite(r.total_return));const valTr=vr.length?{x:vr.map(r=>r.k),y:vr.map(r=>r.total_return),mode:'lines+markers',name:'验证集净累计（含成本）',line:{color:'#c792ea',width:2,dash:'dot'},marker:{size:6,color:'#c792ea',symbol:'diamond',line:{color:'#0b1220',width:1}},hovertemplate:'K=%{x}<br>验证集净累计=%{y:.1%}<extra></extra>'}:null;Plotly.react('holdReturnPlot',[{x:rs.map(r=>r.k),y:rs.map(r=>r.total_return),mode:'lines+markers',name:'净累计收益',line:{color:'#43d19e',width:2},marker:mk,hovertemplate:'K=%{x}<br>累计=%{y:.1%}<extra></extra>'},{x:rs.map(r=>r.k),y:rs.map(r=>r.annualized_return),mode:'lines',name:'年化',line:{color:'#9fb0c5',width:1.5,dash:'dash'},hovertemplate:'K=%{x}<br>年化=%{y:.1%}<extra></extra>'}].concat(valTr?[valTr]:[]),layout({xaxis:{title:'K（Top-K 持有上限）',dtick:5,gridcolor:'#22344d'},yaxis:{title:'收益',tickformat:'.0%',gridcolor:'#22344d'},legend:{orientation:'h',y:1.14},shapes:[vline]}),plotConfig);if(tbl){let h='<table><thead><tr><th>K</th><th>平均换手</th><th>平均持有</th><th>净累计</th><th>年化</th><th>Sharpe</th><th>最大回撤</th><th>相对基准</th></tr></thead><tbody>';rs.forEach(r=>{const d=r.k===70?' style="color:#ffc857;font-weight:600"':'';h+=`<tr${d}><td>${r.k}</td><td>${pct(r.mean_turnover)}</td><td>${num(r.mean_holdings,1)}</td><td>${pct(r.total_return)}</td><td>${pct(r.annualized_return)}</td><td>${num(r.sharpe,2)}</td><td>${pct(r.max_drawdown)}</td><td>${pct(r.relative_return)}</td></tr>`});tbl.innerHTML=h+'</tbody></table>'}const cv=s.curve||[];if(cv.length){const x=cv.map(r=>r.date);const ex=cv.map(r=>r.long_net_return-r.benchmark_net_return);Plotly.react('hold70ExcessPlot',[{x,y:ex,type:'bar',name:'每周超额',marker:{color:ex.map(e=>e>=0?'#43d19e':'#ff7882')}}],layout({yaxis:{title:'超额收益',tickformat:'.1%',gridcolor:'#22344d'},xaxis:{gridcolor:'#22344d'},showlegend:false}),plotConfig)}else{Plotly.purge('hold70ExcessPlot')}if(meta)meta.textContent=`长持规则：每周按分数排序，已在持仓且仍在 Top-K 内的股票不动（权重随价格漂移、不再等权重置）；跌出 Top-K 的卖出，卖出资金等额买入新进入者，因此换手只来自成分更替，K 越大换手越低。默认 K=70：净累计 ${pct(n.total_return)}、年化 ${pct(n.annualized_return)}、Sharpe ${num(n.sharpe,2)}、最大回撤 ${pct(n.max_drawdown)}、平均换手 ${pct(s.mean_turnover)}、平均持有 ${num(s.mean_holdings,1)} 只。成本口径单边 ${num(s.cost_bps,0)}bps，收盘价成交，停牌按 0 收益处理并计数，不做期末清仓。`}
function drawHold20(rows,s,lots,valRows){const cards=document.getElementById('hold20Cards'),meta=document.getElementById('hold20Meta'),tbl=document.getElementById('hold20Table');if(!s||!s.net){if(cards)cards.innerHTML='';if(tbl)tbl.innerHTML='';['hold20TurnoverPlot','hold20ReturnPlot','hold20ExcessPlot'].forEach(p=>Plotly.purge(p));if(meta)meta.textContent='';return}const n=s.net;const cds=[['Top-20 净累计',pct(n.total_return)],['多头平均超额 (bps/周)',num(1e4*s.excess_mean,1)],['超额 t 值',num(s.excess_t,2)],['多头周胜率',pct(s.hit_rate)],['多头净 Sharpe',num(n.sharpe,2)],['多头最大回撤',pct(n.max_drawdown)],['平均换手',pct(s.mean_turnover)],['相对基准累计',pct(s.relative_return)]];if(lots&&lots.stats){cds.push(['Top-20 一手总收益',pct(lots.stats.total_return)],['Top-20 一手净 Sharpe',num(lots.stats.sharpe,2)],['所需资金(万)',num(lots.mean_capital_cny/1e4,1)],['持有只数',num(lots.mean_holdings,1)])}cards.innerHTML=cds.map(([k,v])=>`<div class="card"><div class="label">${k}</div><div class="value">${v}</div></div>`).join('');const rs=rows||[];const mk={size:7,color:rs.map(r=>r.k===150?'#ffc857':'#72b7ff'),line:{color:'#0b1220',width:1}};const vline={type:'line',x0:150,x1:150,y0:0,y1:1,yref:'paper',line:{color:'#ffc857',width:1,dash:'dot'}};Plotly.react('hold20TurnoverPlot',[{x:rs.map(r=>r.k),y:rs.map(r=>r.mean_turnover),mode:'lines+markers',name:'平均换手',line:{color:'#72b7ff',width:2},marker:mk,hovertemplate:'K=%{x}<br>平均换手=%{y:.1%}<extra></extra>'}],layout({xaxis:{title:'K（跌出 Top-K 才卖出）',dtick:10,gridcolor:'#22344d'},yaxis:{title:'平均换手率（卖出+买入）',tickformat:'.0%',gridcolor:'#22344d'},showlegend:false,shapes:[vline]}),plotConfig);const vr=(valRows||[]).filter(r=>Number.isFinite(r.total_return));const valTr=vr.length?{x:vr.map(r=>r.k),y:vr.map(r=>r.total_return),mode:'lines+markers',name:'验证集净累计（含成本）',line:{color:'#c792ea',width:2,dash:'dot'},marker:{size:6,color:'#c792ea',symbol:'diamond',line:{color:'#0b1220',width:1}},hovertemplate:'K=%{x}<br>验证集净累计=%{y:.1%}<extra></extra>'}:null;Plotly.react('hold20ReturnPlot',[{x:rs.map(r=>r.k),y:rs.map(r=>r.total_return),mode:'lines+markers',name:'净累计收益',line:{color:'#43d19e',width:2},marker:mk,hovertemplate:'K=%{x}<br>累计=%{y:.1%}<extra></extra>'},{x:rs.map(r=>r.k),y:rs.map(r=>r.annualized_return),mode:'lines',name:'年化',line:{color:'#9fb0c5',width:1.5,dash:'dash'},hovertemplate:'K=%{x}<br>年化=%{y:.1%}<extra></extra>'}].concat(valTr?[valTr]:[]),layout({xaxis:{title:'K（跌出 Top-K 才卖出）',dtick:10,gridcolor:'#22344d'},yaxis:{title:'收益',tickformat:'.0%',gridcolor:'#22344d'},legend:{orientation:'h',y:1.14},shapes:[vline]}),plotConfig);if(tbl){let h='<table><thead><tr><th>K</th><th>平均换手</th><th>平均持有</th><th>净累计</th><th>年化</th><th>Sharpe</th><th>最大回撤</th><th>相对基准</th></tr></thead><tbody>';rs.forEach(r=>{const d=r.k===150?' style="color:#ffc857;font-weight:600"':'';h+=`<tr${d}><td>${r.k}</td><td>${pct(r.mean_turnover)}</td><td>${num(r.mean_holdings,1)}</td><td>${pct(r.total_return)}</td><td>${pct(r.annualized_return)}</td><td>${num(r.sharpe,2)}</td><td>${pct(r.max_drawdown)}</td><td>${pct(r.relative_return)}</td></tr>`});tbl.innerHTML=h+'</tbody></table>'}const cv=s.curve||[];if(cv.length){const x=cv.map(r=>r.date);const ex=cv.map(r=>r.long_net_return-r.benchmark_net_return);Plotly.react('hold20ExcessPlot',[{x,y:ex,type:'bar',name:'每周超额',marker:{color:ex.map(e=>e>=0?'#43d19e':'#ff7882')}}],layout({yaxis:{title:'超额收益',tickformat:'.1%',gridcolor:'#22344d'},xaxis:{gridcolor:'#22344d'},showlegend:false}),plotConfig)}else{Plotly.purge('hold20ExcessPlot')}const lotText=lots&&lots.stats?` Top-20 一手版：按分数各 1 手（100 股，不做低价筛选），组合收益按价格加权；净值图中黄线=一手版，超额柱=等权版周收益−基准；总收益 ${pct(lots.stats.total_return)}、净 Sharpe ${num(lots.stats.sharpe,2)}、所需资金均值 ${num(lots.mean_capital_cny/1e4,1)} 万（${num(lots.min_capital_cny/1e4,1)}~${num(lots.max_capital_cny/1e4,1)} 万）、平均持有 ${num(lots.mean_holdings,1)} 只（${lots.weeks} 周）。`:' ';if(meta)meta.textContent=`规则：起始买入分数前 ${s.target_n} 只等权；已持有且仍在 Top-${s.top_k} 内不动（权重随价格漂移）；跌出 Top-${s.top_k} 才卖出，并用池内分数最高且未持有的股票补足到 ${s.target_n} 只，因此换手只来自成分更替。默认 K=150：净累计 ${pct(n.total_return)}、年化 ${pct(n.annualized_return)}、Sharpe ${num(n.sharpe,2)}、最大回撤 ${pct(n.max_drawdown)}、平均换手 ${pct(s.mean_turnover)}、平均持有 ${num(s.mean_holdings,1)} 只、每周超额 ${num(1e4*s.excess_mean,1)}bps（t=${num(s.excess_t,2)}）、周胜率 ${pct(s.hit_rate)}。成本口径单边 ${num(s.cost_bps,0)}bps，收盘价成交，停牌按 0 收益处理并计数，不做期末清仓。`+lotText}
function drawLongCompare(d){const meta=document.getElementById('longCompareMeta');const a=(d&&d.long10&&d.long10.curve)||[],b=(d&&d.long20&&d.long20.curve)||[],g=(d&&d.hold10&&d.hold10.curve)||[],h=(d&&d.hold20&&d.hold20.curve)||[];if(!a.length&&!b.length&&!g.length&&!h.length){Plotly.purge('longComparePlot');if(meta)meta.textContent='';return}const tr=[];const mk=(x,y,c,w,dash,name)=>({x,y,name,line:{color:c,width:w,dash},hovertemplate:name+'<br>%{x}<br>净值=%{y:.3f}<extra></extra>'});const add=(c,cn,cg,gn,gg)=>{if(!c||!c.length)return;tr.push(mk(c.map(r=>r.date),c.map(r=>r.long_net_equity),cn,2.3,undefined,gn));if(c.some(r=>Number.isFinite(r.long_gross_equity)))tr.push(mk(c.map(r=>r.date),c.map(r=>r.long_gross_equity),cg,1.4,'dash',gg))};add(a,'#43d19e','#2f8f6d','Top-10 无缓冲 净（含成本）','Top-10 无缓冲 毛（无成本）');add(b,'#4aa8ff','#5cc8ff','Top-20 无缓冲 净（含成本）','Top-20 无缓冲 毛（无成本）');add(g,'#ffb257','#c98a3d','Top-10 有缓冲 K=150 净（含成本）','Top-10 有缓冲 K=150 毛（无成本）');add(h,'#b48cff','#9d7bdd','Top-20 有缓冲 K=150 净（含成本）','Top-20 有缓冲 K=150 毛（无成本）');const bc=a.length?a:(b.length?b:(g.length?g:h));if(bc.length){tr.push(mk(bc.map(r=>r.date),bc.map(r=>r.benchmark_net_equity),'#9fb0c5',1.6,'dash','基准净（含成本）'));if(bc.some(r=>Number.isFinite(r.benchmark_gross_equity)))tr.push(mk(bc.map(r=>r.date),bc.map(r=>r.benchmark_gross_equity),'#7f8ea1',1.1,'dot','基准毛（无成本）'))}Plotly.react('longComparePlot',tr,layout({yaxis:{title:'净值',gridcolor:'#22344d'},legend:{orientation:'h',y:1.14}}),plotConfig);if(meta){const f=(c,k)=>c&&c.length&&Number.isFinite(c[c.length-1][k])?c[c.length-1][k]-1:null;meta.textContent=`同一股票池、同一测试期、同图对比（初始净值=1）。无缓冲=每周按分数重排、等权买入前 N 名；有缓冲=固定 N 只，跌出前 150 名才换（不按周等权重置）。净=扣单边 ${num(d&&d.long10&&d.long10.cost_bps,0)}bps 成本，毛=完全不计成本。累计：Top-10 无缓冲 净 ${pct(f(a,'long_net_equity'))} / 毛 ${pct(f(a,'long_gross_equity'))}；Top-20 无缓冲 净 ${pct(f(b,'long_net_equity'))} / 毛 ${pct(f(b,'long_gross_equity'))}；Top-10 有缓冲 K=150 净 ${pct(f(g,'long_net_equity'))} / 毛 ${pct(f(g,'long_gross_equity'))}；Top-20 有缓冲 K=150 净 ${pct(f(h,'long_net_equity'))} / 毛 ${pct(f(h,'long_gross_equity'))}；基准净 ${pct(f(bc,'benchmark_net_equity'))} / 毛 ${pct(f(bc,'benchmark_gross_equity'))}。`}}
document.getElementById('experiment').addEventListener('change',e=>loadExperiment(e.target.value));document.getElementById('dateSelector').addEventListener('change',e=>{const p=(experimentData?.recent_predictions||[]).find(x=>x.date===e.target.value);if(p)renderSnapshot(p)});document.getElementById('refresh').addEventListener('click',()=>{const n=document.getElementById('notice');clearDashboard();n.textContent='正在刷新实验列表 …';n.style.display='block';document.getElementById('refresh').disabled=true;loadExperiments().catch(e=>{n.textContent='刷新失败：'+e.message;n.style.display='block'}).finally(()=>{document.getElementById('refresh').disabled=false})});loadExperiments();
</script></body></html>
'''

def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value,(str,bool,int)):return value
    if isinstance(value,float):return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value,dict):return {k:_json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_json_safe(v) for v in value]
    if hasattr(value,'item'):
        try:return _json_safe(value.item())
        except Exception:pass
    if hasattr(value,'isoformat'):return value.isoformat()
    return value

def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{k:_json_safe(v) for k,v in row.items()} for row in df.to_dict(orient='records')]

def _prediction_snapshot(frame: pd.DataFrame, date: str, top_n: int = 10) -> dict[str, Any]:
    """Build the rows shown for one cross-sectional prediction date."""
    g=frame[frame['date']==date].copy()
    # Only rows with a realised next-period return can be plotted against the
    # score; the newest week has scores but no label yet (open_open needs T+2).
    if 'score' in g.columns and 'realized_return' in g.columns:
        g=g.dropna(subset=['score','realized_return'])
    g=g.sort_values('score',ascending=False)
    return {'date':date,'count':int(len(g)),
            'rank_ic':_json_safe(g['rank_ic'].iloc[0]) if len(g) and 'rank_ic' in g else None,
            'rows':_records(g),'long':_records(g.head(top_n)),
            'short':_records(g.tail(top_n).sort_values('score'))}

def _add_top10_equity(equity: pd.DataFrame, pred: pd.DataFrame, cost_bps: float = 10.0) -> pd.DataFrame:
    """Reconstruct the top-ten equal-weight long-only curve for old runs."""
    if pred.empty:return equity
    rows=[]
    for date,g in pred.groupby('date',sort=True):
        g=g.dropna(subset=['score','realized_return']).sort_values('score',ascending=False)
        if not g.empty: rows.append({'date':str(date),'top10_return':float(g.head(10)['realized_return'].mean())})
    if not rows:return equity
    top=pd.DataFrame(rows).sort_values('date')
    equity=equity.copy()
    if 'top10_return' not in equity.columns:
        equity=top if equity.empty else equity.merge(top,on='date',how='outer').sort_values('date').reset_index(drop=True)
    # Long-only top-ten pays one side of the transaction cost.  The
    # long-short curve pays two sides in the engine, so do not reuse that
    # convention here.
    cost=float(cost_bps)/10000.0
    if 'top10_net_return' not in equity.columns:equity['top10_net_return']=equity['top10_return']-cost
    if 'top10_equity' not in equity.columns:equity['top10_equity']=(1+equity['top10_return'].fillna(0.0)).cumprod()
    if 'top10_net_equity' not in equity.columns:equity['top10_net_equity']=(1+equity['top10_net_return'].fillna(0.0)).cumprod()
    return equity


def _long_side(pred, top_n=10, cost_bps=10.0, groups=None):
    """Long-side diagnostics for Top-N: net equity, hit rate, excess t-stat."""
    if pred.empty: return {}
    try:
        from quant_mvp.long_only import long_only_backtest
        curve, m = long_only_backtest(pred, int(top_n), float(cost_bps), 52, groups=groups)
    except Exception:
        return {}
    excess = curve.long_net_return - curve.benchmark_net_return
    hit = float((excess > 0).mean())
    sd = excess.std(ddof=1)
    t = float(excess.mean() / (sd / np.sqrt(len(excess)))) if sd > 0 else 0.0
    m = dict(m)
    m['excess_t'] = t
    m['hit_rate'] = hit
    m['curve'] = _records(curve)
    return m


def _lot_backtest(pred, cache_path, top_n=10, cost_bps=10.0, tier_k=None):
    """每股固定一手（A股一手=100股）的 Top-N 多头，不按市值配权。

    tier_k=None：目标=分数前 N 且当周有价的股票，每只恰好持有 1 手。
    tier_k=K：先按分数取前 K 名候选池，再在池内选价格最便宜的 top_n 只（两段式）。
    每周五收盘调仓：卖出跌出目标者、买入新入选者，目标内持仓不动；组合收益
    天然按价格加权。单边 cost_bps 计在成交额上，以当周组合市值归一。
    停牌/缺价周无法卖出、按最近收盘价顺延估值。所需资金=Σ 100×股价。
    """
    if pred.empty or not cache_path or not Path(cache_path).exists():
        return {}
    try:
        from quant_mvp.long_only import performance
    except Exception:
        return {}
    panel = pd.read_parquet(cache_path, columns=['date', 'symbol', 'close'])
    close = panel.pivot(index='date', columns='symbol', values='close').sort_index()
    close.index = [str(d)[:10] for d in close.index]
    mark = close.ffill()
    pos = {d: i for i, d in enumerate(close.index)}
    sig = pred.copy()
    sig['date'] = [str(d)[:10] for d in sig.date]
    sig = sig[np.isfinite(sig.score)].sort_values(['score', 'symbol'], ascending=[False, True])
    lot, cost = 100, cost_bps / 1e4
    held, rows = [], []
    for d, g in sig.groupby('date', sort=True):
        i = pos.get(d)
        if i is None or i + 1 >= len(close.index):
            continue
        pt, mt, mn = close.iloc[i], mark.iloc[i], mark.iloc[i + 1]
        g = g.assign(px=[float(pt[s]) for s in g.symbol])
        if tier_k:
            pool = g[g.px.notna()].head(min(int(tier_k), len(g)))
            target = pool.nsmallest(top_n, 'px')
        else:
            target = g[g.px.notna()].head(top_n)
        tset = list(target.symbol)
        if not tset:
            continue
        stuck = [s for s in held if pd.isna(pt.get(s))]          # 停牌无法卖出
        sells = [s for s in held if s not in tset and pd.notna(pt.get(s))]
        buys = [s for s in tset if s not in held]
        held = tset + stuck
        turnover = sum(lot * float(pt[s]) for s in sells + buys)
        v_t = sum(lot * (float(pt[s]) if pd.notna(pt.get(s)) else float(mt[s])) for s in held)
        v_n = sum(lot * float(mn[s]) for s in held)
        if v_t <= 0:
            continue
        capital_req = sum(lot * float(pt[s]) for s in tset)
        rows.append(dict(date=d, ret=v_n / v_t - 1 - turnover * cost / v_t,
                         capital=capital_req, holdings=len(held)))
    if len(rows) < 3:
        return {}
    cur = pd.DataFrame(rows)
    stats = performance(cur.ret.tolist(), 52)
    return {'top_n': int(top_n), 'cost_bps': float(cost_bps), 'tier_k': (int(tier_k) if tier_k else None),
            'dates': cur.date.tolist(), 'returns': cur.ret.tolist(),
            'equity': (1 + cur.ret).cumprod().tolist(), 'stats': stats,
            'mean_capital_cny': float(cur.capital.mean()), 'min_capital_cny': float(cur.capital.min()),
            'max_capital_cny': float(cur.capital.max()), 'mean_holdings': float(cur.holdings.mean()),
            'weeks': int(len(cur))}


def _topn_curves(pred, cost_bps=10.0, ns=range(1, 31), groups=None):
    """Compute Top-N net equity and weekly net return for N=1..30."""
    if pred.empty: return pd.DataFrame()
    try:
        from quant_mvp.long_only import long_only_backtest
    except Exception:
        return pd.DataFrame()
    out = None
    for n in ns:
        try:
            curve, _ = long_only_backtest(pred, int(n), float(cost_bps), 52, groups=groups)
        except Exception:
            continue
        c = curve[['date', 'long_net_equity', 'long_net_return']].rename(
            columns={'long_net_equity': f'eq_{n}', 'long_net_return': f'ret_{n}'})
        out = c if out is None else out.merge(c, on='date', how='outer')
    if out is None:
        return pd.DataFrame()
    out = out.sort_values('date').reset_index(drop=True)
    if 'ret_10' in out.columns:
        base = (1.0 + out['ret_10'].fillna(0.0)).cumprod()
        for n in ns:
            if f'ret_{n}' in out.columns:
                out[f'rel_{n}'] = (1.0 + out[f'ret_{n}'].fillna(0.0)).cumprod() / base - 1.0
    return out


def _finite(value: Any) -> Any:
    """Return a JSON-safe float, or None when the input is not finite."""
    try: v = float(value)
    except Exception: return None
    return v if math.isfinite(v) else None


def _curve_stats(returns: 'np.ndarray', periods_per_year: int = 52) -> dict[str, Any]:
    """Total return, annualised return, Sharpe and max drawdown for a period return series."""
    r = np.asarray([float(x) for x in returns], dtype=float)
    r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
    equity = np.cumprod(1.0 + r)
    if not len(equity): return {'total_return': None, 'annualized': None, 'sharpe': None, 'max_drawdown': None}
    total = float(equity[-1] - 1.0)
    ann = float(equity[-1] ** (periods_per_year / len(equity)) - 1.0) if equity[-1] > 0 else None
    sd = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    sharpe = float(r.mean() / sd * math.sqrt(periods_per_year)) if sd > 0 else None
    peak = np.maximum.accumulate(equity)
    dd = float((equity / peak - 1.0).min())
    return {'total_return': _finite(total), 'annualized': _finite(ann), 'sharpe': _finite(sharpe), 'max_drawdown': _finite(dd)}


def _dynamic_topk(curves: pd.DataFrame, lookback: int = 1) -> dict[str, Any]:
    """Adaptive Top-k that holds whichever k performed best most recently.

    Each period's k is chosen from returns realised strictly before that period,
    so the curve is walk-forward and free of look-ahead.  ``lookback=1`` is the
    literal "last period's best k" rule; a longer window averages away
    single-period noise and is reported as the comparison arm.  This is an
    adaptive heuristic, not a validated alpha signal: with 30 candidate k and a
    few hundred periods, some in-sample advantage is expected by construction.
    """
    if curves.empty: return {}
    ks = sorted(int(c[3:]) for c in curves.columns if c.startswith('eq_'))
    cols = [f'ret_{k}' for k in ks]
    if not ks or not all(c in curves.columns for c in cols): return {}
    ret = curves[cols].astype(float)
    dates = [str(d) for d in curves['date']]
    # Neutral start: the middle bucket, not the extreme k=1 or k=20.
    default_k = 10 if 10 in ks else ks[len(ks) // 2]
    chosen, periods = [], []
    for i in range(len(dates)):
        if i == 0:
            k = default_k
        else:
            means = ret.iloc[max(0, i - lookback):i].mean()
            k = int(means.idxmax()[4:]) if means.notna().any() else (chosen[-1] if chosen else default_k)
        chosen.append(k)
        value = ret.iloc[i][f'ret_{k}']
        periods.append(float(value) if pd.notna(value) else 0.0)
    equity = list(np.cumprod(1.0 + np.array(periods, dtype=float)))
    rel = None
    if 'ret_10' in curves.columns:
        base = (1.0 + curves['ret_10'].fillna(0.0)).cumprod().to_numpy(dtype=float)
        if len(base) == len(equity) and (base > 0).all():
            rel = [_finite(v) for v in (np.asarray(equity) / base - 1.0)]
    counts = {int(k): int(chosen.count(k)) for k in sorted(set(chosen))}
    stats = _curve_stats(periods)
    return {'lookback': int(lookback), 'dates': dates, 'equity': [_finite(v) for v in equity], 'rel_equity': rel,
            'k': [int(v) for v in chosen], 'k_counts': counts,
            'switches': int(sum(1 for a, b in zip(chosen, chosen[1:]) if a != b)), **stats}


def _kelly_control(curves: pd.DataFrame, window: int = 26, ks=(10, 20), half: bool = True) -> dict[str, Any]:
    """Rolling continuous Kelly position sizing on Top-10/20 weekly net returns.

    Each week fits f* = mean / var on the trailing ``window`` weeks and applies
    it to the NEXT week (no look-ahead; warm-up weeks hold full size).  The
    fraction takes half-Kelly (standard risk haircut) and is clamped to [0, 1]:
    no leverage, no shorting, worst case all cash.
    """
    if curves.empty:
        return {}
    ks = [k for k in ks if f'ret_{k}' in curves.columns]
    if not ks:
        return {}
    dates = [str(d) for d in curves['date']]
    series: dict[str, Any] = {}
    for k in ks:
        r = curves[f'ret_{k}'].fillna(0.0).to_numpy(dtype=float)
        n = len(r)
        pos_cont = np.ones(n)
        for i in range(window, n):
            w = r[i - window:i]
            var = w.var(ddof=0)
            fc = w.mean() / var if var > 1e-12 else 0.0
            if half:
                fc *= 0.5
            pos_cont[i] = min(max(fc, 0.0), 1.0)
        eq = lambda pos: [_finite(v) for v in np.cumprod(1.0 + pos * r)]
        series[str(k)] = {
            'direct_eq': eq(np.ones(n)), 'cont_eq': eq(pos_cont),
            'pos_cont': [_finite(v) for v in pos_cont],
            'avg_pos': {'cont': _finite(float(pos_cont.mean()))},
            'stats': {'direct': _curve_stats(r), 'cont': _curve_stats(pos_cont * r)}}
    return {'window': int(window), 'half_kelly': bool(half), 'ks': ks, 'dates': dates, 'series': series}


def _lag_sweep(curves: pd.DataFrame, max_lag: int = 20) -> list[dict[str, Any]]:
    """Total return of the adaptive Top-k rule for each momentum lookback n.

    Each point re-runs :func:`_dynamic_topk` with ``lookback=n``: k is chosen
    from the mean realised return of the previous n periods.  All points share
    the same test window, so the best n is an in-sample optimum that only reads
    the rule's sensitivity to n, not a tradable choice.
    """
    rows = []
    for n in range(1, max_lag + 1):
        v = _dynamic_topk(curves, lookback=n)
        if v:
            rows.append({'lag': int(n), 'total_return': v['total_return'], 'sharpe': v['sharpe'],
                         'max_drawdown': v['max_drawdown'], 'switches': v['switches']})
    return rows


def _k_sweep(curves: pd.DataFrame) -> list[dict[str, Any]]:
    """Final total return of each fixed-k Top-N strategy, indexed by k."""
    if curves.empty: return []
    rows = []
    for name in sorted(curves.columns, key=lambda c: int(c[3:]) if c.startswith('eq_') and c[3:].isdigit() else 10 ** 6):
        if not name.startswith('eq_'): continue
        series = curves[name].dropna()
        if series.empty: continue
        rows.append({'k': int(name[3:]), 'total_return': _finite(series.iloc[-1] - 1.0)})
    return rows

def _hold_side(pred, top_k: int = 70, cost_bps: float = 10.0, groups=None) -> dict[str, Any]:
    """Hold-while-in-Top-K long side: net equity, hit rate, excess t-stat."""
    if pred.empty: return {}
    try:
        from quant_mvp.long_only import hold_topk_backtest
        curve, m = hold_topk_backtest(pred, int(top_k), float(cost_bps), 52, groups=groups)
    except Exception:
        return {}
    excess = curve.long_net_return - curve.benchmark_net_return
    hit = float((excess > 0).mean())
    sd = excess.std(ddof=1)
    t = float(excess.mean() / (sd / np.sqrt(len(excess)))) if sd > 0 else 0.0
    m = dict(m)
    m['excess_t'] = t
    m['hit_rate'] = hit
    m['curve'] = _records(curve)
    return m


def _hold_target_side(pred, target_n: int = 20, top_k: int = 150, cost_bps: float = 10.0, groups=None) -> dict[str, Any]:
    """Fixed-size hold (target_n names, sell only on Top-K exit): metrics + t-stat."""
    if pred.empty: return {}
    try:
        from quant_mvp.long_only import hold_target_backtest
        curve, m = hold_target_backtest(pred, int(target_n), int(top_k), float(cost_bps), 52, groups=groups)
    except Exception:
        return {}
    excess = curve.long_net_return - curve.benchmark_net_return
    hit = float((excess > 0).mean())
    sd = excess.std(ddof=1)
    t = float(excess.mean() / (sd / np.sqrt(len(excess)))) if sd > 0 else 0.0
    m = dict(m)
    m['excess_t'] = t
    m['hit_rate'] = hit
    m['curve'] = _records(curve)
    return m


def _ls_turnover_curve(pred, cost_bps: float = 10.0, groups=None) -> pd.DataFrame:
    """Long/short 10%-per-leg book charged on actual name turnover.

    The run-time ``equity_curve.csv`` deducts a flat ``2*bps`` per period; this
    rebuilds the same book (equal-weight Top-10% long vs Bottom-10% short,
    re-equal-weighted every period) and prices only the names that are really
    replaced: turnover = 2 * replaced share (buy + sell), the first period
    invests from cash so each leg turns over 1.0.
    """
    if pred.empty: return pd.DataFrame()
    if groups is None:
        from quant_mvp.long_only import prepare_groups
        groups = prepare_groups(pred)
    rows, prev_l, prev_s = [], None, None
    for date, names_all, logret in groups:
        n = max(1, int(len(names_all) * 0.1))
        # prepare_groups() sorts scores descending, so [:n] is the long leg and [-n:] the short leg
        longs, shorts = names_all[:n], names_all[-n:]
        ret = {s: (float(r) if np.isfinite(r) else 0.0) for s, r in zip(names_all, np.expm1(logret))}
        gross = float(np.mean([ret[s] for s in longs]) - np.mean([ret[s] for s in shorts]))
        if prev_l is None:
            to_l = to_s = 1.0
        else:
            to_l = 2.0 * len(set(longs) - prev_l) / n
            to_s = 2.0 * len(set(shorts) - prev_s) / n
        rows.append({'date': str(date), 'ls_gross_return': gross,
                     'ls_net_return': gross - float(cost_bps) / 10000.0 * (to_l + to_s),
                     'ls_turnover_long': to_l, 'ls_turnover_short': to_s})
        prev_l, prev_s = set(longs), set(shorts)
    return pd.DataFrame(rows)


def _short_target_side(pred, target_n: int = 20, top_k: int = 150, cost_bps: float = 10.0, groups=None) -> dict[str, Any]:
    """Fixed-size short hold (worst-scored names, cover on Bottom-K exit)."""
    if pred.empty: return {}
    try:
        from quant_mvp.long_only import hold_short_target_backtest
        curve, m = hold_short_target_backtest(pred, int(target_n), int(top_k), float(cost_bps), 52, groups=groups)
    except Exception:
        return {}
    m = dict(m)
    m['curve'] = _records(curve)
    return m


def _short_target_k_sweep(pred, cost_bps: float = 10.0, target_n: int = 20,
                          ks=range(20, 201, 10), long_curve=None, groups=None) -> list[dict[str, Any]]:
    """Sweep the short-side buffer K (long leg fixed): combined L/S final return + turnover per K."""
    if pred.empty: return []
    from quant_mvp.long_only import hold_short_target_backtest
    ldf = None
    if long_curve:
        ldf = pd.DataFrame(long_curve)[['date', 'long_net_return', 'long_gross_return', 'long_turnover']].copy()
        ldf['date'] = ldf['date'].astype(str)
    rows = []
    for k in ks:
        try:
            curve, m = hold_short_target_backtest(pred, int(target_n), int(k), float(cost_bps), 52, groups=groups)
        except Exception:
            continue
        row = {'k': int(k),
               'short_mean_turnover': m.get('mean_turnover'),
               'short_total_return': (m.get('net') or {}).get('total_return'),
               'short_gross_total_return': float((1 + curve['short_gross_return']).prod() - 1)}
        if ldf is not None:
            sdf = curve[['date', 'short_net_return', 'short_gross_return', 'short_turnover']].copy()
            sdf['date'] = sdf['date'].astype(str)
            mg = ldf.merge(sdf, on='date', how='inner')
            if len(mg):
                row['total_return'] = float((1 + 0.5*(mg.long_net_return + mg.short_net_return)).prod() - 1)
                row['gross_total_return'] = float((1 + 0.5*(mg.long_gross_return + mg.short_gross_return)).prod() - 1)
                row['mean_turnover'] = float((0.5*(mg.long_turnover + mg.short_turnover)).mean())
        rows.append(row)
    return rows


def _short_target_n_sweep(pred, cost_bps: float = 10.0, ns=range(0, 101, 10),
                          long_curve=None, groups=None) -> list[dict[str, Any]]:
    """Sweep the short-side count N with NO buffer (pool size == N), long leg fixed.

    ``N=0`` means no short book at all: the short leg earns nothing and pays no
    cost, so the combined portfolio is 0.5 * long (same 0.5/0.5 convention as
    every other N).
    """
    if pred.empty: return []
    from quant_mvp.long_only import hold_short_target_backtest
    ldf = None
    if long_curve:
        ldf = pd.DataFrame(long_curve)[['date', 'long_net_return', 'long_gross_return', 'long_turnover']].copy()
        ldf['date'] = ldf['date'].astype(str)
    rows = []
    for n in ns:
        if int(n) == 0:
            row = {'n': 0, 'short_mean_turnover': 0.0, 'short_total_return': 0.0}
            if ldf is not None:
                row['total_return'] = float((1 + 0.5*ldf.long_net_return).prod() - 1)
                row['gross_total_return'] = float((1 + 0.5*ldf.long_gross_return).prod() - 1)
                row['mean_turnover'] = float(0.5*ldf.long_turnover.mean())
            rows.append(row)
            continue
        try:
            curve, m = hold_short_target_backtest(pred, int(n), int(n), float(cost_bps), 52, groups=groups)
        except Exception:
            continue
        row = {'n': int(n),
               'short_mean_turnover': m.get('mean_turnover'),
               'short_total_return': (m.get('net') or {}).get('total_return')}
        if ldf is not None:
            sdf = curve[['date', 'short_net_return', 'short_gross_return', 'short_turnover']].copy()
            sdf['date'] = sdf['date'].astype(str)
            mg = ldf.merge(sdf, on='date', how='inner')
            if len(mg):
                row['total_return'] = float((1 + 0.5*(mg.long_net_return + mg.short_net_return)).prod() - 1)
                row['gross_total_return'] = float((1 + 0.5*(mg.long_gross_return + mg.short_gross_return)).prod() - 1)
                row['mean_turnover'] = float((0.5*(mg.long_turnover + mg.short_turnover)).mean())
        rows.append(row)
    return rows


def _k_sweep_curves(dates, series) -> dict[str, Any]:
    return {'dates': dates, 'series': series}


def _hold_target_k_sweep(pred, cost_bps: float = 10.0, target_n: int = 20,
                        ks=range(20, 151, 10), groups=None):
    """Average turnover / final return per K, plus gross & net equity curves per K."""
    if pred.empty: return [], {}
    from quant_mvp.long_only import hold_target_backtest
    rows, series, dates = [], [], []
    for k in ks:
        try:
            curve, m = hold_target_backtest(pred, int(target_n), int(k), float(cost_bps), 52, groups=groups)
        except Exception:
            continue
        rows.append({'k': int(k), 'mean_turnover': m.get('mean_turnover'),
                     'total_return': (m.get('net') or {}).get('total_return'),
                     'annualized_return': (m.get('net') or {}).get('annualized_return'),
                     'sharpe': (m.get('net') or {}).get('sharpe'),
                     'max_drawdown': (m.get('net') or {}).get('max_drawdown'),
                     'relative_return': m.get('relative_return'),
                     'mean_holdings': m.get('mean_holdings')})
        if not dates: dates = [str(d)[:10] for d in curve['date']]
        series.append({'k': int(k),
                       'net': [_json_safe(float(v)) for v in curve['long_net_equity']],
                       'gross': [_json_safe(float(v)) for v in curve['long_gross_equity']]})
    return rows, _k_sweep_curves(dates, series)


def _hold_k_sweep(pred, cost_bps: float = 10.0, ks=range(10, 101, 5), groups=None):
    """Average turnover / final return per K, plus gross & net equity curves per K."""
    if pred.empty: return [], {}
    from quant_mvp.long_only import hold_topk_backtest
    rows, series, dates = [], [], []
    for k in ks:
        try:
            curve, m = hold_topk_backtest(pred, int(k), float(cost_bps), 52, groups=groups)
        except Exception:
            continue
        rows.append({'k': int(k), 'mean_turnover': m.get('mean_turnover'),
                     'total_return': (m.get('net') or {}).get('total_return'),
                     'annualized_return': (m.get('net') or {}).get('annualized_return'),
                     'sharpe': (m.get('net') or {}).get('sharpe'),
                     'max_drawdown': (m.get('net') or {}).get('max_drawdown'),
                     'relative_return': m.get('relative_return'),
                     'mean_holdings': m.get('mean_holdings')})
        if not dates: dates = [str(d)[:10] for d in curve['date']]
        series.append({'k': int(k),
                       'net': [_json_safe(float(v)) for v in curve['long_net_equity']],
                       'gross': [_json_safe(float(v)) for v in curve['long_gross_equity']]})
    return rows, _k_sweep_curves(dates, series)


def _experiments(root: Path) -> list[dict[str,str]]:
    if not root.exists():return []
    return [{"name":p.name,"path":str(p)} for p in sorted(root.iterdir()) if p.is_dir() and (p/'metrics.json').exists()]

def create_app(output_root: str|Path='outputs') -> Flask:
    root=Path(output_root).resolve();app=Flask(__name__);app.config['OUTPUT_ROOT']=root
    payload_cache={}   # experiment name -> (file signature, response dict)
    @app.get('/')
    def index():return render_template_string(PAGE.replace('</script></body>', Path(__file__).with_name('long_only.js').read_text(encoding='utf-8') + '</script></body>'))
    @app.get('/vendor/plotly.min.js')
    def plotly_js():
        try:
            import plotly
            return send_file(Path(plotly.__file__).parent/'package_data'/'plotly.min.js', mimetype='application/javascript')
        except Exception:
            return 'plotly.min.js not available', 404
    @app.get('/style-analysis')
    def style_analysis():
        report = root/'single_score_500_style_analysis'/'report.html'
        if not report.exists():
            return 'Run scripts/analyze_single_score_style.py to generate the report.', 404
        return send_file(report)
    @app.get('/industry-analysis')
    def industry_analysis():
        report = root/'industry_580_future_analysis'/'report.html'
        if not report.exists():
            return 'Run scripts/analyze_industry_future.py to generate the report.', 404
        return send_file(report)
    @app.get('/api/hierarchy-progress')
    def hierarchy_progress():
        folder=root/'hierarchical_580_comparison'
        progress=json.loads((folder/'progress.json').read_text(encoding='utf-8')) if (folder/'progress.json').exists() else {'status':'not_started'}
        runs=[]
        for key in ['off','h2','h5']:
            p=root/f'real_hierarchical_580_{key}_10ep'
            if (p/'metrics.json').exists():
                m=json.loads((p/'metrics.json').read_text(encoding='utf-8'))
                history=_records(pd.read_csv(p/'training_metrics.csv')) if (p/'training_metrics.csv').exists() else []
                runs.append({'method':key,'status':m.get('status'),'best_epoch':m.get('best_epoch'),'validation_sharpe':m.get('selection_value'),'history':history})
        return jsonify(_json_safe({'progress':progress,'runs':runs}))
    @app.get('/hierarchy-comparison')
    def hierarchy_comparison():
        report=root/'hierarchical_580_comparison'/'report.html'
        if report.exists():return send_file(report)
        return Path(__file__).with_name('hierarchy_progress.html').read_text(encoding='utf-8')
    @app.get('/api/experiments')
    def list_experiments():
        exps=_experiments(root)
        # Default to the experiment whose metrics.json was written most
        # recently, so a fresh run becomes the landing page instead of a
        # hard-coded arm. A URL like /?experiment=<name> still wins over
        # this server-side default (handled by the frontend).
        default=None;latest=-1.
        for _p in root.iterdir():
            if _p.is_dir() and (_p/'metrics.json').exists():
                _t=(_p/'metrics.json').stat().st_mtime
                if _t>latest:latest=_t;default=_p.name
        return jsonify({'experiments':exps,'default':default})
    @app.get('/api/experiment/<name>')
    def experiment(name: str):
        p=root/name
        if not p.is_dir() or not (p/'metrics.json').exists():return jsonify({'error':'experiment not found'}),404
        # Cache the JSON per experiment, invalidated by any file's size/mtime,
        # so a re-run shows fresh numbers while a reload is near-instant.
        sig=tuple(sorted((f.name,f.stat().st_size,f.stat().st_mtime_ns) for f in p.iterdir() if f.is_file()))
        cached=payload_cache.get(name)
        if cached and cached[0]==sig:return jsonify(cached[1])
        with (p/'metrics.json').open('r',encoding='utf-8') as f:metrics=json.load(f)
        training=pd.read_csv(p/'training_metrics.csv') if (p/'training_metrics.csv').exists() else pd.DataFrame();equity=pd.read_csv(p/'equity_curve.csv') if (p/'equity_curve.csv').exists() else pd.DataFrame();pred=pd.read_parquet(p/'predictions.parquet') if (p/'predictions.parquet').exists() else pd.DataFrame()
        rankic=pd.DataFrame();latest={'date':None,'count':0,'rank_ic':None,'rows':[],'long':[],'short':[]};recent=[];recent_dates=[];pending_dates=[];unfinished_dates=[];groups=None
        execution=str((metrics.get('long_only') or {}).get('execution') or 'close_to_close_proxy')
        entry_filter=(metrics.get('long_only') or {}).get('entry_filter')
        if not pred.empty:
            pred['date']=pred['date'].astype(str)
            if 'tradable' in pred.columns:
                # Recompute every derived diagnostic on the same investable
                # universe the run's headline long-only metrics used: drop
                # entries without a fillable open or with a limit-up gap.
                pred=pred[pred.tradable.fillna(False)].reset_index(drop=True)
            rankic=pred.groupby('date',as_index=False)['rank_ic'].first();all_dates=sorted(pred['date'].unique())
            # The newest scoring week has no realised return yet (open_open
            # needs the T+2 open), so its RankIC and scatter are all NaN. Use
            # the latest COMPLETE week for the snapshot and date selector, and
            # keep unfinished weeks only as a notice.
            complete_dates=sorted(pred.loc[np.isfinite(pred['realized_return']),'date'].unique()) if 'realized_return' in pred.columns else list(all_dates)
            view_dates=complete_dates or list(all_dates)
            pending_dates=[d for d in all_dates if d not in set(view_dates)]
            # Only weeks AFTER the latest complete one are "not yet realised";
            # the rest are holiday gaps where the T+2 open simply does not exist.
            unfinished_dates=[d for d in pending_dates if view_dates and d>view_dates[-1]]
            recent_dates=list(reversed(view_dates[-10:]));latest_date=view_dates[-1];latest=_prediction_snapshot(pred,latest_date,int(metrics.get('long_only',{}).get('top_n',10)));recent=[_prediction_snapshot(pred,d,int(metrics.get('long_only',{}).get('top_n',10))) for d in recent_dates]
            rankic=rankic[np.isfinite(rankic['rank_ic'])].reset_index(drop=True) if 'rank_ic' in rankic.columns else rankic
            cost=metrics.get('transaction_cost_bps',metrics.get('cost_bps',10.0)) if isinstance(metrics,dict) else 10.0
            from quant_mvp.long_only import prepare_groups
            groups=prepare_groups(pred)   # sort each period once, reused by every Top-N / Top-K pass
            equity=_add_top10_equity(equity,pred,float(cost))
            # The training run charged the long/short book a flat 2*bps per
            # period.  Rebuild it on the investable universe with a turnover
            # cost model and re-level every equity point from those returns, so
            # the curve, the KPI cards and the footer text share one definition.
            ls_curve=_ls_turnover_curve(pred,float(cost),groups=groups)
            if not ls_curve.empty and not equity.empty:
                lsc=ls_curve.set_index('date')
                ed=equity.copy(); ed['date']=ed['date'].astype(str)
                for _c in ('ls_gross_return','ls_net_return','ls_turnover_long','ls_turnover_short'):
                    ed[_c]=ed['date'].map(lsc[_c])
                ed['gross_return']=ed['ls_gross_return'].fillna(ed['gross_return'])
                ed['net_return']=ed['ls_net_return'].fillna(ed['net_return'])
                ed['gross_equity']=(1+ed['gross_return']).cumprod()
                ed['net_equity']=(1+ed['net_return']).cumprod()
                equity=ed
                _ppy=52 if metrics.get('frequency')=='weekly' else 252
                def _ls_stats(x):
                    x=np.asarray(x,dtype=float)
                    if not len(x): return {'mean_period':0.0,'sharpe':0.0,'max_drawdown':0.0,'final_equity':1.0}
                    eq=np.cumprod(1+x); peak=np.maximum.accumulate(np.r_[1.,eq])[1:]
                    sd=float(np.std(x,ddof=1)) if len(x)>1 else 0.0
                    return {'mean_period':float(x.mean()),
                            'sharpe':float(x.mean()/sd*np.sqrt(_ppy)) if sd>1e-12 else 0.0,
                            'max_drawdown':float(np.min(eq/peak-1)),'final_equity':float(eq[-1])}
                metrics['gross']=_ls_stats(ed['ls_gross_return'].dropna())
                metrics['net']=dict(_ls_stats(ed['ls_net_return'].dropna()),cost_model='turnover',
                                    mean_turnover=float((ed['ls_turnover_long']+ed['ls_turnover_short']).mean()))
            # Older runs predate the quality report; calculate it lazily so
            # the dashboard presents a consistent set of diagnostics.
            if 'signal_quality' not in metrics and signal_quality_metrics is not None:
                ppy = 52 if metrics.get('frequency') == 'weekly' else 252
                metrics['signal_quality'] = signal_quality_metrics(
                    pred, n_groups=int(metrics.get('quality_groups', 10)),
                    periods_per_year=ppy)
        long_curve=pd.read_csv(p/'long_only_curve.csv') if (p/'long_only_curve.csv').exists() else pd.DataFrame()
        universe=pd.read_csv(p/'universe.csv',dtype=str).fillna('') if (p/'universe.csv').exists() else pd.DataFrame()
        manifest=json.loads((p/'manifest.json').read_text(encoding='utf-8')) if (p/'manifest.json').exists() else {}
        composition={'counts':universe['index_name'].value_counts().to_dict() if 'index_name' in universe else {}, 'classified':int(universe['citic_l1'].ne('').sum()) if 'citic_l1' in universe else 0, 'total':len(universe), 'manifest':manifest, 'industry_counts':universe['industry_l1'].value_counts().to_dict() if 'industry_l1' in universe else {}}
        comparison=json.loads((p/'rankic_selected_comparison.json').read_text()) if (p/'rankic_selected_comparison.json').exists() else None
        score_comparison=json.loads((p/'score_weight_comparison.json').read_text(encoding='utf-8')) if (p/'score_weight_comparison.json').exists() else None
        tail_comparison=json.loads((p/'tail_rankic_comparison.json').read_text(encoding='utf-8')) if (p/'tail_rankic_comparison.json').exists() else None
        experiment_comparison=json.loads((p/'comparison.json').read_text()) if (p/'comparison.json').exists() else []
        checkpoint_comparison=json.loads((p/'checkpoint_comparison.json').read_text()) if (p/'checkpoint_comparison.json').exists() else None
        reliability_report=json.loads((p/'reliability_report.json').read_text(encoding='utf-8')) if (p/'reliability_report.json').exists() else None
        reliability_curves=pd.read_csv(p/'reliability_curves.csv') if (p/'reliability_curves.csv').exists() else pd.DataFrame()
        reliability_ranking=pd.read_csv(p/'reliability_ranking.csv') if (p/'reliability_ranking.csv').exists() else pd.DataFrame()
        weight_sweep=json.loads((p/'weight_sweep_report.json').read_text(encoding='utf-8')) if (p/'weight_sweep_report.json').exists() else None
        weight_curves=pd.read_csv(p/'weight_sweep_curves.csv') if (p/'weight_sweep_curves.csv').exists() else pd.DataFrame()
        if (p/'stock_weights.csv').exists():
            weights=pd.read_csv(p/'stock_weights.csv')
            metrics['stock_weight_summary']=[{'weight':float(w),'stocks':int(n)} for w,n in weights.groupby('weight').size().items()]
        if (p/'stock_weight_evaluation.json').exists():
            metrics['stock_weight_evaluation']=json.loads((p/'stock_weight_evaluation.json').read_text(encoding='utf-8'))
        if (p/'head_comparison.json').exists():
            metrics['head_comparison']=json.loads((p/'head_comparison.json').read_text(encoding='utf-8'))
            metrics['head_comparison_curves']=_records(pd.read_csv(p/'head_comparison_curves.csv'))
        long10=_long_side(pred,10,float(cost),groups=groups) if not pred.empty else {}
        long20=_long_side(pred,20,float(cost),groups=groups) if not pred.empty else {}
        cfg_cache=(yaml.safe_load((p/'config.yaml').read_text(encoding='utf-8')) or {}).get('cache_path') if (p/'config.yaml').exists() else None
        long10_lots={}
        if not pred.empty and cfg_cache:
            try:
                lots_raw=_lot_backtest(pred,cfg_cache,10,float(cost),tier_k=20)
                if lots_raw and not long_curve.empty:
                    lc=long_curve[['date','benchmark_net_return']].copy()
                    lc['date']=lc['date'].astype(str).str[:10]
                    mg=lc.merge(pd.DataFrame({'date':lots_raw['dates'],'lot_ret':lots_raw['returns']}),on='date',how='inner')
                    if len(mg)>=3:
                        lots_raw['excess_dates']=mg.date.tolist()
                        lots_raw['excess']=(mg.lot_ret-mg.benchmark_net_return).tolist()
                long10_lots=lots_raw
            except Exception:
                long10_lots={}
        topn=_topn_curves(pred,float(cost),groups=groups) if not pred.empty else pd.DataFrame()
        dynamic_k={}
        lag_sweep=_lag_sweep(topn)
        n_test=max(lag_sweep,key=lambda r:r['total_return'] or -1.0)['lag'] if lag_sweep else None
        if n_test is not None:
            variant=_dynamic_topk(topn,n_test)
            if variant:
                variant['label']=f'测试集最优n={n_test}'
                dynamic_k['test_best']=variant
        val_lag_sweep,val_lag_source=[],''
        val_pred=None
        val_path=p/'validation_predictions.parquet'
        if not val_path.exists():
            # Ensemble and cross-seed runs keep only test scores; walk up the
            # parent_run chain until a run with best-epoch validation
            # predictions is found.
            seen=set()
            cur=p
            while not val_path.exists():
                cfg_path=cur/'config.yaml'
                if not cfg_path.exists() or cur in seen: break
                seen.add(cur)
                parent=(yaml.safe_load(cfg_path.read_text(encoding='utf-8')) or {}).get('parent_run')
                if not parent: break
                cur=root/str(parent)
                val_path=cur/'validation_predictions.parquet'
        if val_path.exists():
            val_lag_source='验证集曲线用 best epoch 单模验证分数（集成其余 epoch 的验证分数未落盘）'
            val_pred=pd.read_parquet(val_path)
            val_lag_sweep=_lag_sweep(_topn_curves(val_pred,float(cost)))
            if val_lag_sweep:
                n_val=max(val_lag_sweep,key=lambda r:r['total_return'] or -1.0)['lag']
                if n_val!=n_test:
                    variant=_dynamic_topk(topn,n_val)
                    if variant:
                        variant['label']=f'验证集最优n={n_val}'
                        dynamic_k['val_best']=variant
                elif 'test_best' in dynamic_k:
                    dynamic_k['test_best']['label']=f'验证集与测试集最优同为n={n_test}'
        k_sweep=_k_sweep(topn)
        kelly=_kelly_control(topn)
        hold70=_hold_side(pred,70,float(cost),groups=groups) if not pred.empty else {}
        hold_k_sweep,_=_hold_k_sweep(pred,float(cost),groups=groups) if not pred.empty else ([],{})
        hold20=_hold_target_side(pred,20,150,float(cost),groups=groups) if not pred.empty else {}
        hold10=_hold_target_side(pred,10,150,float(cost),groups=groups) if not pred.empty else {}
        short10=_short_target_side(pred,10,100,float(cost),groups=groups) if not pred.empty else {}
        short10_k_sweep=_short_target_k_sweep(pred,float(cost),10,range(10,201,10),long_curve=(hold20 or {}).get('curve'),groups=groups) if not pred.empty else []
        short_n_sweep=_short_target_n_sweep(pred,float(cost),range(0,101,10),long_curve=(hold20 or {}).get('curve'),groups=groups) if not pred.empty else []
        val_short_k_sweep,val_short_n_sweep=[],[]
        val_hold_k_sweep,val_hold20_k_sweep=[],[]
        if val_pred is not None and not val_pred.empty:
            try:
                from quant_mvp.long_only import prepare_groups as _val_prepare_groups
                val_groups=_val_prepare_groups(val_pred)
                val_hold20=_hold_target_side(val_pred,20,150,float(cost),groups=val_groups)
                val_short_k_sweep=_short_target_k_sweep(val_pred,float(cost),10,range(10,201,10),long_curve=(val_hold20 or {}).get('curve'),groups=val_groups)
                val_short_n_sweep=_short_target_n_sweep(val_pred,float(cost),range(0,101,10),long_curve=(val_hold20 or {}).get('curve'),groups=val_groups)
                val_hold_k_sweep,_=_hold_k_sweep(val_pred,float(cost),groups=val_groups)
                val_hold20_k_sweep,_=_hold_target_k_sweep(val_pred,float(cost),20,range(20,201,10),groups=val_groups)
            except Exception:
                val_short_k_sweep,val_short_n_sweep=[],[]
                val_hold_k_sweep,val_hold20_k_sweep=[],[]
        hold20_k_sweep,_=_hold_target_k_sweep(pred,float(cost),20,range(20,201,10),groups=groups) if not pred.empty else ([],{})
        hold20_lots={}
        if not pred.empty and cfg_cache:
            try: hold20_lots=_lot_backtest(pred,cfg_cache,20,float(cost))
            except Exception: hold20_lots={}
        ls_legs=max(1,int(round(float(metrics['n_stocks'])*0.1))) if isinstance(metrics,dict) and metrics.get('n_stocks') else None
        payload=_json_safe({'weight_sweep':weight_sweep,'weight_sweep_curves':_records(weight_curves),'reliability_report':reliability_report,'reliability_curves':_records(reliability_curves),'reliability_ranking':_records(reliability_ranking),'checkpoint_comparison':checkpoint_comparison,'experiment_comparison':experiment_comparison,'tail_rankic_comparison':tail_comparison,'score_weight_comparison':score_comparison,'universe_info':composition,'rankic_selected_comparison':comparison,'long_only_curve':_records(long_curve),'metrics':metrics,'training':_records(training),'equity':_records(equity),'rankic':_records(rankic),'latest_predictions':latest,'recent_dates':recent_dates,'recent_predictions':recent,'pending_dates':pending_dates,'unfinished_dates':unfinished_dates,'long10':long10,'long10_lots':long10_lots,'topn_curves':_records(topn),'dynamic_k':dynamic_k,'lag_sweep':lag_sweep,'val_lag_sweep':val_lag_sweep,'val_lag_source':val_lag_source,'k_sweep':k_sweep,'kelly':kelly,'hold70':hold70,'hold_k_sweep':hold_k_sweep,'hold20':hold20,'hold10':hold10,'short10':short10,'short10_k_sweep':short10_k_sweep,'short_n_sweep':short_n_sweep,'val_short_k_sweep':val_short_k_sweep,'val_short_n_sweep':val_short_n_sweep,'val_note':val_lag_source,'hold20_k_sweep':hold20_k_sweep,'val_hold_k_sweep':val_hold_k_sweep,'val_hold20_k_sweep':val_hold20_k_sweep,'hold20_lots':hold20_lots,'long20':long20,'ls_legs':ls_legs,'execution':execution,'entry_filter':entry_filter})
        payload_cache[name]=(sig,payload)
        return jsonify(payload)
    return app

def main() -> None:
    parser=argparse.ArgumentParser(description='Serve the quant MVP dashboard');parser.add_argument('--output-root',default='outputs');parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,default=8501);args=parser.parse_args();app=create_app(args.output_root);print(f'Dashboard: http://{args.host}:{args.port}/  (outputs: {Path(args.output_root).resolve()})');app.run(host=args.host,port=args.port,debug=False)

if __name__=='__main__':main()

