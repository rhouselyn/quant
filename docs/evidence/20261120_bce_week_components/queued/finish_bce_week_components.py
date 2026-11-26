"""Lock both budgets, fit the unchanged allocation heads, replay, and publish."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
from datetime import datetime,timezone,timedelta

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import yaml

from attention_followup import LegPool
from quant_mvp.hierarchy import HierarchicalRanker
from quant_mvp.hierarchy_engine import make_batch
from replay_equal_weight_model_books import legacy_inputs,locked_history
from replay_kit_risk import paired

ROOT=Path.cwd();PARENT=ROOT/'outputs/bce_backbone_factor_v1';TASK=ROOT/'outputs/bce_old_roster_vectors_v1';BEST=ROOT/'outputs/bce_b0_best_v1'
FIT=runpy.run_path(str(ROOT/'outputs/bce_freeze_steps_v1/run.py'))['fit']
REPLAY=runpy.run_path(str(ROOT/'outputs/bce_equiv_init_v1/run.py'))['replay']
DIAG=runpy.run_path(str(BEST/'report.py'))['diagnostic']
CASES={'NB':('BASE','native'),'ND':('DROP','native'),'NA':('ADD','native'),'NC':('BOTH','native'),'MB':('BASE','matched'),'MD':('DROP','matched'),'MA':('ADD','matched'),'MC':('BOTH','matched')}


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8');t.replace(p)


def verify(batch):
    m=read(batch/'input_manifest.json')
    for p,h in m['files'].items():assert sha(p)==h,('input changed',p)
    for p,h in m['source'].items():assert sha(batch/'source'/p)==h,('source changed',p)


def best_position(values):
    best=-np.inf;chosen=None
    for i,v in enumerate(values):
        assert np.isfinite(v)
        if v>best+1e-12:best=float(v);chosen=i
    return chosen


def policy_inventory(batch):
    inventory=[];points=[]
    for case,(kind,budget) in CASES.items():
        for seed in (42,43,44):
            if kind=='BASE':
                run=PARENT/f'runs/OO_s{seed}';t=pd.read_csv(run/'training_metrics.csv');steps=[48*k for k in range(1,9)];epochs=list(range(1,9));position=best_position(t.val_long_net_sharpe_selection.tolist());cfgpath=run/'config.yaml'
            else:
                run=batch/f'trajectories/{kind}_s{seed}';assert read(run/'trajectory_complete.json')['status']=='complete'
                t=pd.read_csv(run/'trajectory_metrics.csv');column='native_epoch' if budget=='native' else 'matched_stage';t=t.loc[t[column].notna()].sort_values(column);assert len(t)==8
                steps=t.global_step.astype(int).tolist();epochs=t.epoch.astype(int).tolist();position=best_position(t.val_long_net_sharpe_selection.tolist());cfgpath=run/'config.yaml'
            for phase,(step,epoch,value) in enumerate(zip(steps,epochs,t.val_long_net_sharpe_selection),1):points.append(dict(case=case,kind=kind,budget=budget,seed=seed,phase=phase,updates=step,checkpoint_probe=epoch,validation_sharpe=float(value),selected=phase==position+1))
            for policy,index in [('e3',2),('best',position)]:
                cp=run/f'epoch_{epochs[index]}.pt';path=None
                if kind=='BASE':path=PARENT/f'OO{policy}_s{seed}_data.npz'
                elif kind=='BOTH' and budget=='native':
                    ref=PARENT/f'runs/NO_s{seed}';old=3 if policy=='e3' else read(ref/'factor_complete.json')['best_epoch'];a=torch.load(cp,weights_only=True,map_location='cpu');b=torch.load(ref/f'epoch_{old}.pt',weights_only=True,map_location='cpu');assert all(torch.equal(a[k],b[k]) for k in a)
                    path=PARENT/f'NO{policy}_s{seed}_data.npz'
                inventory.append(dict(case=case,kind=kind,budget=budget,seed=seed,policy=policy,family=case+policy,phase=index+1,updates=steps[index],checkpoint=str(cp),checkpoint_sha256=sha(cp),model_config=str(cfgpath),data_path=str(path) if path else str(batch/f'{case}{policy}_s{seed}_data.npz'),reused_parent_vectors=path is not None))
    assert len(inventory)==48;pd.DataFrame(points).to_csv(batch/'policy_validation_points.csv',index=False);write(batch/'backbone_lock.json',dict(models=inventory,candidate_endpoints=8,selection='same old mature validation long netSharpe, earliest tie within 1e-12'))
    return inventory


def encode(batch):
    verify(batch);torch.set_num_threads(4);assert torch.cuda.is_available();inventory=policy_inventory(batch)
    days={k:pd.DatetimeIndex(v) for k,v in read(TASK/'dates.json').items()};roster=pd.read_csv(TASK/'common_baskets.csv',parse_dates=['date'])
    with np.load(PARENT/'shared_inputs.npz') as a:
        data=tuple(a[k].copy() for k in ['X','old_y','old_valid','M','available','observed'])+(a['dates'].astype('datetime64[ns]'),a['symbols'].tolist(),a['industry_ids'].copy(),read(PARENT/'preprocessing.json'),None,None,a['tradable'].copy())
    dates=pd.DatetimeIndex(data[6]);symbols=pd.Index(data[7]);d,dd,*_=legacy_inputs();assert list(symbols)==list(d['symbols'])
    positions={(r.phase,pd.Timestamp(r.date),int(r.variant)):symbols.get_indexer((r.longs+'|'+r.shorts).split('|')) for r in roster.itertuples()};assert len(positions)==1599
    with np.load(TASK/'old_s42_data.npz') as a:labels={k:a[k].copy() for k in ['y','vy','aug_y','aug_w']}
    checks=[];hashes={}
    for item in inventory:
        case,seed,policy=item['case'],item['seed'],item['policy'];p=Path(item['data_path']);stamp=batch/f"{item['family']}_s{seed}_cache.json"
        signature=dict(checkpoint_sha256=item['checkpoint_sha256'],data_sha256=sha(PARENT/'shared_inputs.npz'),roster_sha256=sha(TASK/'common_baskets.csv'),worker_sha256=sha(__file__))
        if stamp.exists():
            saved=read(stamp);assert saved['signature']==signature and sha(p)==saved['cache_sha256'];checks.extend(saved['checks']);hashes[str(p)]=sha(p);continue
        cfg=yaml.safe_load(Path(item['model_config']).read_text(encoding='utf8'));model=HierarchicalRanker(cfg,data[8]).cuda().eval();model.chunk_size=128;model.load_state_dict(torch.load(item['checkpoint'],weights_only=True,map_location='cpu'))
        assert model.cross_summary is model.market_film is model.cross_stock is None and model.conditional_score is None
        assert all(torch.count_nonzero(v)==0 for k,v in model.named_parameters() if k.endswith(('attn_gate','ffn_gate')))
        values={};extra=[];local=[]
        reference=np.load(p) if item['reused_parent_vectors'] else None
        for phase,phase_days in days.items():
            rows=[];key=dict(train='base',validation='vx',test='hx')[phase]
            for j,day in enumerate(phase_days):
                ids=positions[(phase,day,-1)];t=dates.get_loc(day)
                if reference is None:
                    names=set(ids)
                    if phase=='train':
                        for variant in range(3):names.update(positions.get(('augmentation',day,variant),[]))
                    names=np.array(sorted(names));window=data[0][t-39:t+1,names].transpose(1,0,2)
                    with torch.inference_mode():z=F.normalize(model.final_norm(model.encode(torch.from_numpy(window[None]).cuda())[0]),dim=-1).cpu().numpy()
                    def feature(ids):return np.column_stack((z[np.searchsorted(names,ids)],np.repeat([1.,-1.],[40,10]))).astype(np.float32)
                    rows.append(feature(ids))
                    if phase=='train':
                        for variant in range(3):
                            k=('augmentation',day,variant)
                            if k in positions:extra.append(feature(positions[k]))
                if j==len(phase_days)//2:
                    aa=list(data);aa[4]=data[4].copy();aa[4][t]=d['available'][dd.get_loc(day)]
                    with torch.inference_mode():full=model(*make_batch(tuple(aa),[t],cfg,'cuda'))[1][0,ids].cpu().numpy()
                    expected=reference[key][j,:,:128] if reference is not None else rows[-1][:,:128]
                    np.testing.assert_allclose(full,expected,atol=2e-6,rtol=2e-5);local.append(dict(family=item['family'],seed=seed,phase=phase,reused=item['reused_parent_vectors'],max_vector_error=float(np.abs(full-expected).max())))
                if reference is None and j%100==0:print('Encoded',case,policy,seed,phase,j,len(phase_days),flush=True)
            if reference is None:values[key]=np.stack(rows)
        if reference is None:
            assert len(extra)==708;values['aug_x']=np.concatenate([values['base'],np.stack(extra)])
            for v in values.values():assert np.isfinite(v).all() and (np.linalg.norm(v[...,:128],axis=-1)>.9).all()
            np.savez(p,**values,**labels)
        else:
            for k,v in labels.items():np.testing.assert_array_equal(reference[k],v)
            reference.close()
        hashes[str(p)]=sha(p);write(stamp,dict(signature=signature,cache_sha256=sha(p),checks=local));checks.extend(local);del model;torch.cuda.empty_cache()
    assert len(checks)==144;pd.DataFrame(checks).to_csv(batch/'full_forward_checks.csv',index=False);write(batch/'encoded.json',dict(status='complete',models=48,full_forward_checks=144,cache_hashes=hashes))


def train_heads(batch):
    if (batch/'validation_lock.json').exists():return
    torch.set_num_threads(4);hashes={};trace=[];snapshots=[];loss_checks=[];selected=[];ident=[];reproduced=[]
    FIT.__globals__['OUT']=batch;FIT.__globals__['HASHES']=hashes
    def record(p):hashes[str(Path(p).resolve())]=sha(p)
    FIT.__globals__['record']=record
    for item in read(batch/'backbone_lock.json')['models']:
        family,seed=item['family'],item['seed'];assert sha(item['data_path'])==read(batch/'encoded.json')['cache_hashes'][item['data_path']]
        with np.load(item['data_path']) as a:
            flat=a['base'].reshape(-1,129);mu,sd=flat.mean(0),flat.std(0)+1e-6
            for suffix in ('plain','fixed5'):
                x,y,w=(a['base'],a['y'],np.ones(473)) if suffix=='plain' else (a['aug_x'],a['aug_y'],a['aug_w'])
                digest=lambda v:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
                ident.append(dict(family=family,seed=seed,suffix=suffix,labels=digest(y),validation_labels=digest(a['vy']),weights=digest(w),normalization=digest(np.r_[mu,sd])))
                row=FIT(x,y,w,a['vx'],a['vy'],mu,sd,seed,family,suffix,'f10',item['checkpoint_sha256'],trace,snapshots,loss_checks);selected.append(row)
                if item['case'] in ('NB','MB','NC'):
                    old='NO' if item['case']=='NC' else 'OO';ref=torch.load(PARENT/f'{old}{item["policy"]}_{suffix}_f10_s{seed}.pt',weights_only=True,map_location='cpu');now=torch.load(row['path'],weights_only=True)
                    err=max(float((v-ref['state'][k]).abs().max()) for k,v in now['state'].items());assert err==0.;reproduced.append(dict(family=family,seed=seed,suffix=suffix,max_parameter_error=err))
    assert len(selected)==96 and len(trace)==9600
    q=pd.DataFrame(ident)
    for _,g in q.groupby('suffix'):assert g.labels.nunique()==g.validation_labels.nunique()==g.weights.nunique()==1
    for name,data in [('training_loss',trace),('parameter_snapshots',snapshots),('loss_checks',loss_checks),('head_identity',ident),('parent_head_reproduction',reproduced)]:pd.DataFrame(data).to_csv(batch/(name+'.csv'),index=False)
    write(batch/'validation_lock.json',dict(selections=selected,head_hashes=hashes,dates=read(TASK/'dates.json'),backbone_lock_sha256=sha(batch/'backbone_lock.json')));print('Locked all 96 heads before test prediction',flush=True)


def finish(batch):
    verify(batch)
    if (batch/'complete.json').exists():return
    train_heads(batch);torch.set_num_threads(4);lock=read(batch/'validation_lock.json');items=read(batch/'backbone_lock.json')['models'];lookup={(r['family'],r['seed']):r for r in items}
    days={k:pd.DatetimeIndex(v) for k,v in lock['dates'].items()};members={k:{} for k in days};targets={};steps=[]
    for row in lock['selections']:
        item=lookup[row['family'],row['encoder_seed']];cp=torch.load(row['path'],weights_only=True);assert sha(row['path'])==lock['head_hashes'][str(Path(row['path']).resolve())]
        h=LegPool(False).eval();h.load_state_dict(cp['state'])
        with np.load(item['data_path']) as a:
            flat=a['base'].reshape(-1,129);np.testing.assert_array_equal(cp['mu'],flat.mean(0));np.testing.assert_array_equal(cp['sd'],flat.std(0)+1e-6)
            targets['train']=a['y']>0;targets['validation']=a['vy']>0
            for phase,key in [('train','base'),('validation','vx'),('test','hx')]:
                with torch.no_grad():z=h((torch.from_numpy(a[key])-cp['mu'])/cp['sd']).flatten().numpy()
                members[phase][row['arm']+'_s'+str(row['encoder_seed'])]=z
                if phase=='validation':np.testing.assert_allclose(DIAG(z,targets[phase])['bce'],row['val_bce'],atol=2e-6,rtol=0)
        steps.append(dict(family=row['family'],suffix=row['suffix'],seed=row['encoder_seed'],step=row['step'],val_bce=row['val_bce']))
    signals={}
    for phase,parts in members.items():
        values={arm:np.mean([parts[arm+'_s'+str(seed)] for seed in (42,43,44)],axis=0) for arm in sorted({r['arm'] for r in lock['selections']})}
        ref=pd.read_csv(BEST/f'{phase}_logits.csv',parse_dates=['date']).set_index('date').reindex(days[phase])
        for prefix,source,ending in [('old','old_',''),('b0e3','e3_','_f10'),('b0best','best_','_f10')]:
            for suffix in ('plain','fixed5'):values['ref'+prefix+'_'+suffix]=ref[source+suffix+ending].to_numpy()
        signals[phase]=pd.DataFrame(values,index=days[phase]).rename_axis('date');assert signals[phase].shape==(len(days[phase]),38)
        signals[phase].to_csv(batch/f'{phase}_logits.csv');pd.DataFrame(parts,index=days[phase]).rename_axis('date').to_csv(batch/f'{phase}_member_logits.csv')
    d,dates,_,gaps,*_=legacy_inputs();targets['test']=gaps[dates.get_indexer(days['test'])]>0;diagnostics=[]
    for phase,frame in signals.items():
        for arm in frame:diagnostics.append(dict(phase=phase,arm=arm,**DIAG(frame[arm],targets[phase])))
    pd.DataFrame(diagnostics).to_csv(batch/'prediction_diagnostics.csv',index=False);pd.DataFrame(steps).to_csv(batch/'selected_steps.csv',index=False)
    frame,schedule,_=locked_history();schedule=schedule.loc[schedule.date.isin(days['test'])];assert len(schedule)==295
    scores=pd.concat([pd.DataFrame(dict(date=day,symbol=d['symbols'],score_long=d['score'][dates.get_loc(day)])) for day in days['test']],ignore_index=True)
    source=frame.loc[frame.date.isin(days['test'])].merge(scores,on=['date','symbol'],validate='one_to_one');source['score_short']=source.score_long
    m,w=REPLAY(source,schedule,signals['test']);assert len(m)==152 and len(w)==44840 and not w.duplicated(['arm','rule','fee','date']).any()
    np.testing.assert_allclose(w.net,w.long_net+w.short_net,atol=1e-12,rtol=0)
    original=pd.read_parquet(PARENT/'weekly.parquet');reproduction=[]
    for case,parent in [('NB','OO'),('MB','OO'),('NC','NO')]:
        for policy in ('e3','best'):
            for suffix in ('plain','fixed5'):
                a=w.loc[w.arm.eq(f'{case}{policy}_{suffix}_f10')];b=original.loc[original.arm.eq(f'{parent}{policy}_{suffix}_f10')];q=a.merge(b,on=['rule','fee','date'],validate='one_to_one');assert len(q)==1180
                for col in ['net','gross_ret','trading_cost','borrow_cost','long_net','short_net']:np.testing.assert_allclose(q[col+'_x'],q[col+'_y'],atol=1e-12,rtol=0)
                reproduction.append(dict(case=case,policy=policy,suffix=suffix,weekly_rows=1180,max_net_error=float((q.net_x-q.net_y).abs().max())))
    reference=pd.read_parquet(BEST/'weekly.parquet');mapping={f'ref{label}_{suffix}':prefix+suffix+ending for label,prefix,ending in [('old','old_',''),('b0e3','e3_','_f10'),('b0best','best_','_f10')] for suffix in ('plain','fixed5')}
    control=w.loc[w.arm.isin(mapping)].copy();control['arm']=control.arm.map(mapping);q=control.merge(reference,on=['arm','rule','fee','date'],validate='one_to_one');assert len(q)==7080
    for col in ('net','gross_ret','trading_cost','borrow_cost','long_net','short_net'):np.testing.assert_allclose(q[col+'_x'],q[col+'_y'],atol=1e-12,rtol=0)
    years=(pd.Timestamp('2026-10-19')-pd.Timestamp('2021-01-11')).days/365.2425
    for row in m.itertuples():
        q=w.loc[w.arm.eq(row.arm)&w.rule.eq(row.rule)&w.fee.eq(row.fee)].sort_values('date');r=q.net.to_numpy();nav=np.r_[1.,np.cumprod(1+r)]
        computed=[nav[-1]**(1/years)-1,np.max(1-nav/np.maximum.accumulate(nav)),r.mean()/r.std(ddof=1)*np.sqrt(52),np.sort(r)[:30].mean(),q.long_net.mean()*1e4,q.short_net.mean()*1e4]
        np.testing.assert_allclose(computed,[row.annual_calendar,row.max_drawdown,row.sharpe,row.worst10_avg,row.long_bp,row.short_bp],atol=1e-12,rtol=0)
    m.to_csv(batch/'metrics.csv',index=False);w.to_parquet(batch/'weekly.parquet',index=False);pd.DataFrame(reproduction).to_csv(batch/'parent_weekly_reproduction.csv',index=False)
    contrasts=[];directions=[]
    for policy in ('e3','best'):
        for suffix in ('plain','fixed5'):
            for rule in ('wide','full'):
                for fee in (10,30):
                    q=w.loc[w.rule.eq(rule)&w.fee.eq(fee)].pivot(index='date',columns='arm',values='net')
                    def cost_delta(candidate,control):
                        a=w.loc[w.arm.eq(candidate)&w.rule.eq(rule)&w.fee.eq(fee)].set_index('date');b=w.loc[w.arm.eq(control)&w.rule.eq(rule)&w.fee.eq(fee)].set_index('date')
                        gross=float((a.gross_ret-b.gross_ret).mean()*1e4);trade=float((a.trading_cost-b.trading_cost).mean()*1e4);borrow=float((a.borrow_cost-b.borrow_cost).mean()*1e4)
                        np.testing.assert_allclose((a.net-b.net).mean()*1e4,gross-trade-borrow,atol=1e-9,rtol=0)
                        return dict(gross_delta_bp=gross,extra_trading_bp=trade,extra_borrow_bp=borrow)
                    for prefix in ('N','M'):
                        name=lambda c:f'{prefix}{c}{policy}_{suffix}_f10'
                        for candidate,label in [('D','delete30'),('A','add46'),('C','both')]:contrasts.append(dict(policy=policy,suffix=suffix,rule=rule,fee=fee,budget=prefix,contrast=label,**cost_delta(name(candidate),name('B')),**paired(q[name(candidate)].to_numpy(),q[name('B')].to_numpy())))
                        interaction=q[name('C')]-q[name('D')]-q[name('A')]+q[name('B')];values=paired(interaction.to_numpy(),np.zeros(295));contrasts.append(dict(policy=policy,suffix=suffix,rule=rule,fee=fee,budget=prefix,contrast='delete_add_interaction',**{k:v for k,v in values.items() if k.startswith('mean_')}))
                    for c in ('B','D','A','C'):contrasts.append(dict(policy=policy,suffix=suffix,rule=rule,fee=fee,budget='M_minus_N',contrast=c,**cost_delta(f'M{c}{policy}_{suffix}_f10',f'N{c}{policy}_{suffix}_f10'),**paired(q[f'M{c}{policy}_{suffix}_f10'].to_numpy(),q[f'N{c}{policy}_{suffix}_f10'].to_numpy())))
    test=signals['test'];base=w.loc[w.arm.eq('refold_plain')&w.fee.eq(10)];ff=base.loc[base.rule.eq('full')].set_index('date').reindex(test.index);ww=base.loc[base.rule.eq('wide')].set_index('date').reindex(test.index);flag=test.refold_plain.gt(0)
    long=np.where(flag,ff.gross_ret,(ww.gross_ret-.6*ff.gross_ret)/.4);short=np.where(flag,(ww.gross_ret-.7*ff.gross_ret)/.3,ff.gross_ret);accuracy=[]
    for arm in test:
        prediction=test[arm].gt(0).to_numpy();accuracy.append(dict(arm=arm,accuracy20_gross=float((prediction==(long>short)).mean()),gross_regret_bp=float((np.where(prediction,long,short)-np.maximum(long,short)).mean()*1e4)))
        if not arm.startswith('ref'):
            control='refold_'+arm.split('_')[1];diff=test[arm].gt(0)!=test[control].gt(0);directions.append(dict(arm=arm,control=control,changed_weeks=int(diff.sum()),changed_dates='|'.join(test.index[diff].strftime('%Y-%m-%d'))))
    for name,data in [('contrasts',contrasts),('directions',directions),('actual20_diagnostics',accuracy)]:pd.DataFrame(data).to_csv(batch/(name+'.csv'),index=False)
    yearly=[]
    for key,q in w.assign(year=w.date.dt.year).groupby(['arm','rule','fee','year']):
        r=q.sort_values('date').net.to_numpy();nav=np.r_[1.,np.cumprod(1+r)];yearly.append(dict(zip(['arm','rule','fee','year'],key))|dict(weeks=len(q),total_return=float(nav[-1]-1),max_drawdown=float(np.max(1-nav/np.maximum.accumulate(nav))),sharpe=float(r.mean()/r.std(ddof=1)*np.sqrt(52))))
    pd.DataFrame(yearly).to_csv(batch/'yearly.csv',index=False)
    trace=pd.read_csv(batch/'training_loss.csv');assert len(trace)==9600
    for r in lock['selections']:
        q=trace.loc[trace.arm.eq(r['arm'])&trace.head_seed.eq(r['encoder_seed'])];assert len(q)==100 and int(q.loc[q.val_bce.idxmin(),'step'])==r['step']
    verify(batch);publish(batch,m,w)


def publish(batch,m,w):
    def table(frame):return '\n'.join(['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+['| '+' | '.join(map(str,r))+' |' for r in frame.itertuples(index=False,name=None)])
    rows=[]
    for q in read(batch/'backbone_lock.json')['models']:
        rows.append({k:q[k] for k in ['case','kind','budget','seed','policy','phase','updates','reused_parent_vectors']})
    pd.DataFrame(rows).to_csv(batch/'selected_backbone_checkpoints.csv',index=False)
    def metrics_table(budget,rule):
        records=[]
        names=[f'{case}{policy}_{suffix}_f10' for policy in ('e3','best') for case in CASES if case.startswith(budget) for suffix in ('plain','fixed5')] if budget!='R' else [f'ref{kind}_{suffix}' for kind in ('old','b0e3','b0best') for suffix in ('plain','fixed5')]
        for arm in names:
            q=m.loc[m.arm.eq(arm)&m.rule.eq(rule)].set_index('fee');cells=[]
            for col,mult,digits in [('annual_calendar',100,2),('worst10_avg',100,2),('long_bp',1,2),('short_bp',1,2),('sharpe',1,3),('max_drawdown',100,2)]:cells.append(' / '.join(f'{q.at[fee,col]*mult:.{digits}f}' for fee in (10,30)))
            records.append([arm,*cells])
        return table(pd.DataFrame(records,columns=['signal','CAGR %','tail10 %','long bp/week','short bp/week','Sharpe','MDD %']))
    doc=ROOT/'docs/research_20261120_bce_week_components_results.md';now=datetime.now(timezone(timedelta(hours=8))).isoformat()
    doc.write_text(f'''# 删除30周、增加46周与更新匹配：完整结果

{now}，complete。[冻结协议](research_20261120_bce_week_components_protocol.md)。9条新增真实训练轨迹、3552次主干更新；24套预算政策/48表示、96头9600步；152指标44840周。三seed42/43/44，旧标签/输入/覆盖/初始化与全部非预算参数固定。已读历史复检。

NB/MB=BASE763，ND/MD=仅删733，NA/MA=仅加809，NC/MC=删加779；N为各自8次原生遍历，M统一384更新。N的e3是真实第3遍末，M的e3是144更新的第3阶段，**不是3次完整数据遍历**。两预算best都只从各自8个注册端点按共同旧验证选择，不能按测试挑更好政策。BASE两预算权重相同、复用父批；BOTH原生八轮与父批NO逐张量复现后才复用其表示，不伪称24次独立训练。新增验证均验RNG/模型不变，CPU原训练器与分段轨迹参数/EMA/优化器及RNG完全复现。

下游旧40/10、473/123/295、0/5%与708变体、原f10 BCE、旧20/10及宽档/全切换固定。每格10/30bp，含8.35%/12%年券费；年化/尾部/回撤%，两腿净bp/周。最差10%是30周均值，回撤周估值。原生BASE、BOTH及参考同周复现，选中端点/更新数见selected_backbone_checkpoints.csv，96头选步见selected_steps.csv。

## 常规8遍历：全切换

{metrics_table('N','full')}

## 常规8遍历：宽档

{metrics_table('N','wide')}

## 匹配384更新：全切换

{metrics_table('M','full')}

## 匹配384更新：宽档

{metrics_table('M','wide')}

## 原旧BCE与当前B0参考

全切换：

{metrics_table('R','full')}

宽档：

{metrics_table('R','wide')}

## 因素分解与诊断

contrasts.csv分别列删−BASE、加−BASE、合并−BASE、合并−删−加+BASE及M−N。交互按同周净收益差计算，不能当CAGR可加贡献；匹配组改变实际访问次数/末尾小batch位置，不能宣称每个日期出现频率相同。原标签有效性固定，新46周无主收益监督不删除/不造有效0，辅助仍按固定输入规则执行。对照比较只隔离注册日期/原生批次流和所述更新/选择预算，不能唯一认定某段日期的经济机制。8周移动块5000次，多重探索，区间跨0不作确定性未来结论。

三阶段原40/10判向准确率/平衡准确率/BCE/Brier见prediction_diagnostics.csv，实际20/10毛胜负及错向幅度见actual20_diagnostics.csv（未含费用，非扣费oracle）；152完整含参考指标见metrics.csv，逐年见yearly.csv，换向日期见directions.csv。两腿和、均值logit、投影冻结、96头选步及152指标已独立核对。无需新增训练即可验收原始中间量。

完整证据[evidence](evidence/20261120_bce_week_components/README.md)，状态/日志/complete以outputs/bce_week_components_v1为准。全部任务已完成，没有本批待跑子任务。不部署或自动Git提交。原数据、向量、权重与完整账本仅本机，未核异地备份。仍有样本内主干/名单、历史修订/幸存池/回溯行业、原监督筛选和代理成交/券源未知限制，未全量PIT或独立未来验证。
''',encoding='utf8')
    evidence=ROOT/'docs/evidence/20261120_bce_week_components';evidence.mkdir(parents=True,exist_ok=True)
    verify_data=dict(status='complete',new_trajectories=9,total_backbone_updates=3552,policy_slots=24,representations=48,heads_trained=96,head_training_rows=9600,metric_rows=152,weekly_rows=44840,full_forward_checks=144,head_validation_and_metric_checks=True)
    write(batch/'verification.json',verify_data)
    names=['input_manifest.json','source_patch.json','cpu_selfcheck.json','schedule_selfcheck.csv','backbone_dates.json','date_differences.json','training_support.csv','planned_trajectories.csv','predecessors_finished.json','backbone_lock.json','policy_validation_points.csv','selected_backbone_checkpoints.csv','full_forward_checks.csv','validation_lock.json','training_loss.csv','loss_checks.csv','head_identity.csv','parent_head_reproduction.csv','parent_weekly_reproduction.csv','selected_steps.csv','prediction_diagnostics.csv','actual20_diagnostics.csv','contrasts.csv','directions.csv','yearly.csv','metrics.csv','verification.json']
    files=[(batch/n,n) for n in names]+[(ROOT/'docs/research_20261120_bce_week_components_protocol.md','protocol.md')]+[(batch/'source/scripts'/n,n) for n in ['run_bce_week_components.py','train_bce_week_components.py','finish_bce_week_components.py']]
    copies=[]
    for p,name in files:
        q=evidence/name;shutil.copyfile(p,q);assert sha(p)==sha(q);copies.append(dict(source=str(p.relative_to(ROOT)),copy=name,sha256=sha(q),bytes=q.stat().st_size))
    write(evidence/'manifest.json',copies);(evidence/'README.md').write_text(f'# 主干日期组成与更新匹配证据\n\n[结果](../../research_20261120_bce_week_components_results.md)。{len(copies)}份逐字节复制，manifest SHA256 `{sha(evidence/"manifest.json")}`。原数据、权重、完整账本仅本机，未核异地备份。\n',encoding='utf8')
    # Refresh the stable graph node and this batch's entry, keeping other batches unchanged.
    treepath=ROOT/'docs/experiment_tree.json';tree=read(treepath);node=next(n for n in tree['nodes'] if n['id']=='bce-week-components');node['status']='complete';node['status_as_of']=now;node['notes']['结果']='9轨迹/3552主干更新、24预算政策、96头及152指标44840周完成；普通8遍历与384更新阶段分列，详见原结果与对照。'
    for kind,path in [('report','docs/research_20261120_bce_week_components_results.md'),('metrics','outputs/bce_week_components_v1/metrics.csv'),('archive','docs/evidence/20261120_bce_week_components/README.md')]:
        if not any(s['path']==path for s in node['sources']):node['sources'].append(dict(kind=kind,path=path))
    write(treepath,tree)
    import subprocess,sys
    for args in [[],['--check']]:subprocess.run([sys.executable,'scripts/render_experiment_tree.py',*args],cwd=ROOT,check=True)
    path=ROOT/'docs/INDEX.md';text=path.read_text(encoding='utf8');line='主干删30/加46周与更新匹配（完成）：[协议](research_20261120_bce_week_components_protocol.md) · [全部结果](research_20261120_bce_week_components_results.md)。9条新增主干轨迹，原生8遍历和384更新对照，96头/152指标/44840周；阶段与真实epoch分开解释。'
    path.write_text('\n'.join(line if x.startswith('主干删30/加46周与更新匹配') else x for x in text.splitlines())+'\n',encoding='utf8')
    with (ROOT/'docs/experiment_ledger.md').open('a',encoding='utf8') as f:f.write('\n2026-11-20 主干删30/加46及更新匹配完成：[结果](research_20261120_bce_week_components_results.md)。9轨迹3552更新、96头、152指标44840周；同原生批次流，常规8遍历与384更新各8候选best，固定3原生轮/144更新阶段分列，不线性归因CAGR。\n')
    write(batch/'complete.json',dict(**verify_data,artifacts={str(p):sha(p) for p in [doc,batch/'metrics.csv',batch/'weekly.parquet',batch/'validation_lock.json',batch/'backbone_lock.json',evidence/'manifest.json']}))
    print('Completed date components and update-matching experiment.',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--encode',action='store_true');g.add_argument('--finish',action='store_true');a=p.parse_args()
    if a.encode:encode(a.batch)
    else:finish(a.batch)


if __name__=='__main__':main()
