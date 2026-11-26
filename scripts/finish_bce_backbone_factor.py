"""Encode the fixed old baskets, fit 48 heads, replay, verify, and publish."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil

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

ROOT=Path.cwd()
PARENT=ROOT/'outputs/bce_old_roster_vectors_v1'
BEST=ROOT/'outputs/bce_b0_best_v1'
ARMS=('OO','NO','ON','NN')
POLICIES=('e3','best')
SEEDS=(42,43,44)
FIT=runpy.run_path(str(ROOT/'outputs/bce_freeze_steps_v1/run.py'))['fit']
REPLAY=runpy.run_path(str(ROOT/'outputs/bce_equiv_init_v1/run.py'))['replay']
DIAGNOSTIC=runpy.run_path(str(BEST/'report.py'))['diagnostic']


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8');t.replace(p)


def tensor_sha(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def table(frame):
    return '\n'.join(['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+['| '+' | '.join(map(str,r))+' |' for r in frame.itertuples(index=False,name=None)])


def verify(batch):
    manifest=read(batch/'input_manifest.json')
    for p,h in manifest['files'].items():assert sha(p)==h,('changed input',p)
    for p,h in manifest['source'].items():assert sha(batch/'source'/p)==h,('changed frozen source',p)
    return manifest


def encode(batch):
    verify(batch);torch.set_num_threads(4);assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    days={k:pd.DatetimeIndex(v) for k,v in read(PARENT/'dates.json').items()};roster=pd.read_csv(PARENT/'common_baskets.csv',parse_dates=['date'])
    with np.load(batch/'shared_inputs.npz') as q:
        data=tuple(q[k].copy() for k in ['X','old_y','old_valid','M','available','observed'])+(q['dates'].astype('datetime64[ns]'),q['symbols'].tolist(),q['industry_ids'].copy(),read(batch/'preprocessing.json'),None,None,q['tradable'].copy())
    dates=pd.DatetimeIndex(data[6]);symbols=pd.Index(data[7]);d,legacy_dates,*_=legacy_inputs()
    assert list(symbols)==list(d['symbols'])
    positions={(r.phase,pd.Timestamp(r.date),int(r.variant)):symbols.get_indexer((r.longs+'|'+r.shorts).split('|')) for r in roster.itertuples()};assert len(positions)==1599
    with np.load(PARENT/'old_s42_data.npz') as q:reference={k:q[k].copy() for k in ['y','vy','aug_y','aug_w']}
    inventory=[];checks=[]
    for seed in SEEDS:
        for arm in ARMS:
            run=batch/f'runs/{arm}_s{seed}';meta=read(run/'factor_complete.json');assert meta['epochs']==8
            cfg=yaml.safe_load((run/'config.yaml').read_text(encoding='utf8'))
            for policy in POLICIES:
                epoch=3 if policy=='e3' else meta['best_epoch'];checkpoint=run/f'epoch_{epoch}.pt'
                family=arm+policy;p=batch/f'{family}_s{seed}_data.npz';stamp=p.with_suffix('.json')
                signature=dict(checkpoint_sha256=sha(checkpoint),shared_inputs_sha256=sha(batch/'shared_inputs.npz'),roster_sha256=sha(PARENT/'common_baskets.csv'),dates_sha256=sha(PARENT/'dates.json'),worker_sha256=sha(__file__))
                state=torch.load(checkpoint,weights_only=True,map_location='cpu');encsha=tensor_sha(state)
                inventory.append(dict(family=family,arm=arm,policy=policy,seed=seed,epoch=epoch,run=str(run),encoder_sha256=encsha,checkpoint_sha256=signature['checkpoint_sha256']))
                if stamp.exists():
                    saved=read(stamp);assert saved['signature']==signature and sha(p)==saved['data_sha256'];checks.extend(saved['full_forward_checks']);continue
                model=HierarchicalRanker(cfg,data[8]).cuda().eval();model.chunk_size=128;model.load_state_dict(state)
                assert model.cross_summary is model.market_film is model.cross_stock is None and model.conditional_score is None
                gates=[v for k,v in model.named_parameters() if k.endswith(('attn_gate','ffn_gate'))];assert gates and all(torch.count_nonzero(v)==0 for v in gates)
                values={};extra=[];local_checks=[]
                for phase,phase_days in days.items():
                    rows=[]
                    for j,day in enumerate(phase_days):
                        ids=positions[(phase,day,-1)];names=set(ids)
                        if phase=='train':
                            for variant in range(3):names.update(positions.get(('augmentation',day,variant),[]))
                        names=np.array(sorted(names));t=dates.get_loc(day)
                        window=data[0][t-39:t+1,names].transpose(1,0,2)
                        with torch.inference_mode():z=F.normalize(model.final_norm(model.encode(torch.from_numpy(window[None]).cuda())[0]),dim=-1).cpu().numpy()
                        def xrow(ids):return np.column_stack((z[np.searchsorted(names,ids)],np.repeat([1.,-1.],[40,10]))).astype(np.float32)
                        rows.append(xrow(ids))
                        if phase=='train':
                            for variant in range(3):
                                key=('augmentation',day,variant)
                                if key in positions:extra.append(xrow(positions[key]))
                        if j==len(phase_days)//2:
                            aa=list(data);aa[4]=data[4].copy();aa[4][t]=d['available'][legacy_dates.get_loc(day)];assert aa[4][t,names].all()
                            with torch.inference_mode():full=model(*make_batch(tuple(aa),[t],cfg,'cuda'))[1][0,names].cpu().numpy()
                            np.testing.assert_allclose(z,full,atol=2e-6,rtol=2e-5)
                            local_checks.append(dict(family=family,seed=seed,phase=phase,epoch=epoch,max_error=float(np.abs(z-full).max())))
                        if j%100==0:print('Encoding',family,seed,phase,j,len(phase_days),flush=True)
                    values[dict(train='base',validation='vx',test='hx')[phase]]=np.stack(rows)
                assert len(extra)==708
                values['aug_x']=np.concatenate([values['base'],np.stack(extra)])
                for key in ('base','vx','hx','aug_x'):assert np.isfinite(values[key]).all() and (np.linalg.norm(values[key][...,:128],axis=-1)>.9).all()
                np.savez(p,**values,**reference);write(stamp,dict(signature=signature,data_sha256=sha(p),full_forward_checks=local_checks));checks.extend(local_checks)
                del model,values;torch.cuda.empty_cache()
    assert len(inventory)==24 and len(checks)==72
    for seed in SEEDS:
        signatures=[read(batch/f'initialization_checks/{arm}_s{seed}.json')['initial_state_sha256'] for arm in ARMS];assert len(set(signatures))==1
    pd.DataFrame(checks).to_csv(batch/'full_forward_checks.csv',index=False)
    write(batch/'backbone_lock.json',dict(models=inventory,selection='fixed e3 primary; common legacy mature validation long netSharpe best secondary',source_sha256=read(batch/'input_manifest.json')['source']))
    write(batch/'encoded.json',dict(status='complete',models=24,full_forward_checks=72,cache_hashes={str(batch/f"{r['family']}_s{r['seed']}_data.npz"):sha(batch/f"{r['family']}_s{r['seed']}_data.npz") for r in inventory}))


def train_heads(batch):
    if (batch/'validation_lock.json').exists():return
    torch.set_num_threads(4);trace=[];snapshots=[];checks=[];selections=[];hashes={};identities=[]
    FIT.__globals__['OUT']=batch;FIT.__globals__['HASHES']=hashes
    def record(p):hashes[str(Path(p).resolve())]=sha(p)
    FIT.__globals__['record']=record
    for item in read(batch/'backbone_lock.json')['models']:
        family,seed=item['family'],item['seed'];p=batch/f'{family}_s{seed}_data.npz'
        assert sha(p)==read(batch/'encoded.json')['cache_hashes'][str(p)]
        with np.load(p) as a:
            flat=a['base'].reshape(-1,129);mu,sd=flat.mean(0),flat.std(0)+1e-6
            for suffix in ('plain','fixed5'):
                x,y,w=(a['base'],a['y'],np.ones(473)) if suffix=='plain' else (a['aug_x'],a['aug_y'],a['aug_w'])
                def digest(v):return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
                identities.append(dict(family=family,seed=seed,suffix=suffix,labels=digest(y),validation_labels=digest(a['vy']),weights=digest(w),inputs=digest(x),normalization=digest(np.r_[mu,sd])))
                row=FIT(x,y,w,a['vx'],a['vy'],mu,sd,seed,family,suffix,'f10',item['encoder_sha256'],trace,snapshots,checks);selections.append(row)
    assert len(selections)==48 and len(trace)==4800
    ident=pd.DataFrame(identities)
    for _,g in ident.groupby('suffix'):assert g.labels.nunique()==g.validation_labels.nunique()==g.weights.nunique()==1
    for name,rows in [('training_loss',trace),('parameter_snapshots',snapshots),('loss_checks',checks),('head_identity',identities)]:pd.DataFrame(rows).to_csv(batch/(name+'.csv'),index=False)
    write(batch/'validation_lock.json',dict(selections=selections,head_hashes=hashes,dates=read(PARENT/'dates.json'),backbone_lock_sha256=sha(batch/'backbone_lock.json')))
    print('All 48 head checkpoints locked before test head prediction.',flush=True)


def finish(batch):
    verify(batch)
    if (batch/'complete.json').exists():
        for p,h in read(batch/'complete.json')['artifacts'].items():assert sha(p)==h,p
        return
    train_heads(batch)
    lock=read(batch/'validation_lock.json');days={k:pd.DatetimeIndex(v) for k,v in lock['dates'].items()}
    pred={phase:{} for phase in days};member_predictions={phase:{} for phase in days};members=[];targets={};selection=[]
    for row in lock['selections']:
        family,seed=row['family'],row['encoder_seed'];cp=torch.load(row['path'],weights_only=True);model=LegPool(False).eval();model.load_state_dict(cp['state'])
        assert sha(row['path'])==lock['head_hashes'][str(Path(row['path']).resolve())]
        with np.load(batch/f'{family}_s{seed}_data.npz') as a:
            flat=a['base'].reshape(-1,129);np.testing.assert_array_equal(cp['mu'],flat.mean(0));np.testing.assert_array_equal(cp['sd'],flat.std(0)+1e-6)
            targets['train']=a['y']>0;targets['validation']=a['vy']>0
            for phase,key in [('train','base'),('validation','vx'),('test','hx')]:
                with torch.no_grad():z=model((torch.from_numpy(a[key])-cp['mu'])/cp['sd']).flatten().numpy()
                pred[phase].setdefault(row['arm'],[]).append(z)
                member_predictions[phase][row['arm']+'_s'+str(seed)]=z
                if phase!='test':members.append(dict(member=row['arm']+'_s'+str(seed),phase=phase,**DIAGNOSTIC(z,targets[phase])))
                if phase=='validation':np.testing.assert_allclose(DIAGNOSTIC(z,targets[phase])['bce'],row['val_bce'],atol=2e-6,rtol=0)
        selection.append(dict(family=family,suffix=row['suffix'],seed=seed,step=row['step'],past10=row['step']>10,val_bce=row['val_bce']))
    signals={k:pd.DataFrame({arm:np.mean(v,axis=0) for arm,v in values.items()},index=days[k]).rename_axis('date') for k,values in pred.items()}
    for phase,values in member_predictions.items():pd.DataFrame(values,index=days[phase]).rename_axis('date').to_csv(batch/f'{phase}_member_logits.csv')
    mapping={f'ref{label}_{suffix}':source+suffix+ending for label,source,ending in [('old','old_',''),('e3','e3_','_f10'),('best','best_','_f10')] for suffix in ('plain','fixed5')}
    for phase in signals:
        ref=pd.read_csv(BEST/f'{phase}_logits.csv',parse_dates=['date']).set_index('date').reindex(days[phase])
        for name,source in mapping.items():signals[phase][name]=ref[source]
        assert signals[phase].notna().all().all() and len(signals[phase].columns)==22
        signals[phase].to_csv(batch/f'{phase}_logits.csv')
    d,dates,_,gaps,*_=legacy_inputs();targets['test']=gaps[dates.get_indexer(days['test'])]>0
    diagnostics=[]
    for phase,frame in signals.items():
        for arm in frame:diagnostics.append(dict(phase=phase,arm=arm,**DIAGNOSTIC(frame[arm],targets[phase])))
    pd.DataFrame(diagnostics).to_csv(batch/'prediction_diagnostics.csv',index=False);pd.DataFrame(members).to_csv(batch/'member_diagnostics.csv',index=False);pd.DataFrame(selection).to_csv(batch/'selected_steps.csv',index=False)
    test=signals['test'];frame,schedule,_=locked_history();schedule=schedule.loc[schedule.date.isin(test.index)];assert len(schedule)==295
    scores=pd.concat([pd.DataFrame(dict(date=day,symbol=d['symbols'],score_long=d['score'][dates.get_loc(day)])) for day in test.index],ignore_index=True)
    source=frame.loc[frame.date.isin(test.index)].merge(scores,on=['date','symbol'],validate='one_to_one');source['score_short']=source.score_long
    m,w=REPLAY(source,schedule,test);assert len(m)==88 and len(w)==25960 and not w.duplicated(['arm','rule','fee','date']).any()
    np.testing.assert_allclose(w.net,w.long_net+w.short_net,atol=1e-12,rtol=0)
    old=pd.read_parquet(BEST/'weekly.parquet');ref=w.loc[w.arm.isin(mapping)].copy();ref['arm']=ref.arm.map(mapping)
    q=ref.merge(old,on=['arm','rule','fee','date'],validate='one_to_one');assert len(q)==7080;np.testing.assert_allclose(q.net_x,q.net_y,atol=1e-12,rtol=0)
    years=(pd.Timestamp('2026-10-19')-pd.Timestamp('2021-01-11')).days/365.2425
    for row in m.itertuples():
        g=w.loc[w.arm.eq(row.arm)&w.rule.eq(row.rule)&w.fee.eq(row.fee)].sort_values('date');r=g.net.to_numpy();nav=np.r_[1.,np.cumprod(1+r)]
        actual=[nav[-1]**(1/years)-1,np.max(1-nav/np.maximum.accumulate(nav)),r.mean()/r.std(ddof=1)*np.sqrt(52),np.sort(r)[:30].mean(),g.long_net.mean()*1e4,g.short_net.mean()*1e4]
        np.testing.assert_allclose(actual,[row.annual_calendar,row.max_drawdown,row.sharpe,row.worst10_avg,row.long_bp,row.short_bp],atol=1e-12,rtol=0)
    m.to_csv(batch/'metrics.csv',index=False);w.to_parquet(batch/'weekly.parquet',index=False)
    contrasts=[];pairs=[];directions=[]
    for policy in POLICIES:
        for suffix in ('plain','fixed5'):
            arms={k:f'{k}{policy}_{suffix}_f10' for k in ARMS}
            for rule in ('wide','full'):
                for fee in (10,30):
                    values=w.loc[w.rule.eq(rule)&w.fee.eq(fee)].pivot(index='date',columns='arm',values='net')
                    for a,b,kind in [('NO','OO','weeks_given_old_labels'),('ON','OO','labels_given_old_weeks'),('NN','NO','labels_given_new_weeks'),('NN','ON','weeks_given_new_labels')]:
                        result=paired(values[arms[a]].to_numpy(),values[arms[b]].to_numpy())
                        left=w.loc[w.arm.eq(arms[a])&w.rule.eq(rule)&w.fee.eq(fee)].set_index('date');right=w.loc[w.arm.eq(arms[b])&w.rule.eq(rule)&w.fee.eq(fee)].set_index('date')
                        gross=float((left.gross_ret-right.gross_ret).mean()*1e4);trade=float((left.trading_cost-right.trading_cost).mean()*1e4);borrow=float((left.borrow_cost-right.borrow_cost).mean()*1e4)
                        np.testing.assert_allclose(result['mean_delta_bps'],gross-trade-borrow,atol=1e-9,rtol=0)
                        contrasts.append(dict(policy=policy,suffix=suffix,rule=rule,fee=fee,contrast=kind,gross_delta_bp=gross,extra_trading_bp=trade,extra_borrow_bp=borrow,**result))
                    interaction=values[arms['NN']]-values[arms['NO']]-values[arms['ON']]+values[arms['OO']]
                    r=paired(interaction.to_numpy(),np.zeros(295));contrasts.append(dict(policy=policy,suffix=suffix,rule=rule,fee=fee,contrast='interaction_weekly_mean',**{k:v for k,v in r.items() if k.startswith('mean_')}))
                    for arm in ARMS:
                        name=arms[arm];control='refold_'+suffix;pairs.append(dict(arm=name,control=control,rule=rule,fee=fee,**paired(values[name].to_numpy(),values[control].to_numpy())))
            for arm in ARMS:
                name=arms[arm];control='refold_'+suffix;diff=test[name].gt(0)!=test[control].gt(0)
                directions.append(dict(arm=name,control=control,changed_weeks=int(diff.sum()),long_weeks=int(test[name].gt(0).sum()),changed_dates='|'.join(test.index[diff].strftime('%Y-%m-%d'))))
        for arm in ARMS:
            for rule in ('wide','full'):
                for fee in (10,30):
                    q=w.loc[w.rule.eq(rule)&w.fee.eq(fee)].pivot(index='date',columns='arm',values='net');a=f'{arm}{policy}_fixed5_f10';b=f'{arm}{policy}_plain_f10'
                    pairs.append(dict(arm=a,control=b,rule=rule,fee=fee,**paired(q[a].to_numpy(),q[b].to_numpy())))
    for name,rows in [('factorial_contrasts',contrasts),('paired',pairs),('directions',directions)]:pd.DataFrame(rows).to_csv(batch/(name+'.csv'),index=False)
    yearly=[]
    for key,g in w.assign(year=w.date.dt.year).groupby(['arm','rule','fee','year']):
        r=g.sort_values('date').net.to_numpy();nav=np.r_[1.,np.cumprod(1+r)];yearly.append(dict(zip(['arm','rule','fee','year'],key))|dict(weeks=len(g),total_return=float(nav[-1]-1),max_drawdown=float(np.max(1-nav/np.maximum.accumulate(nav))),sharpe=float(r.mean()/r.std(ddof=1)*np.sqrt(52))))
    pd.DataFrame(yearly).to_csv(batch/'yearly.csv',index=False)
    identities=[read(batch/f'initialization_checks/{arm}_s{seed}.json') for seed in SEEDS for arm in ARMS]
    for seed in SEEDS:assert len({x['initial_state_sha256'] for x in identities if x['seed']==seed})==1
    trace=pd.read_csv(batch/'training_loss.csv');loss=pd.read_csv(batch/'loss_checks.csv');assert len(trace)==4800 and loss.gradient_error.max()<1e-8 and loss.closed_form_error.max()<2e-6
    for row in lock['selections']:
        t=trace.loc[trace.arm.eq(row['arm'])&trace.head_seed.eq(row['encoder_seed'])];assert len(t)==100 and int(t.loc[t.val_bce.idxmin(),'step'])==row['step']
    for row in loss.itertuples():
        t=trace.loc[trace.arm.eq(row.arm)&trace.head_seed.eq(row.seed)&trace.step.eq(1),'train_bce'].item();np.testing.assert_allclose(t,row.initial_loss,atol=2e-6,rtol=0)
    backbone_traces=[];backbone_identities=[]
    for seed in SEEDS:
        for arm in ARMS:
            run=batch/f'runs/{arm}_s{seed}';t=pd.read_csv(run/'training_metrics.csv');assert len(t)==8
            backbone_traces.append(t.assign(arm=arm,seed=seed));backbone_identities.append(read(run/'factor_complete.json'))
    pd.concat(backbone_traces,ignore_index=True).to_csv(batch/'backbone_training_metrics.csv',index=False)
    pd.DataFrame(backbone_identities).to_csv(batch/'backbone_identities.csv',index=False)
    for item in read(batch/'backbone_lock.json')['models']:
        assert sha(Path(item['run'])/f"epoch_{item['epoch']}.pt")==item['checkpoint_sha256']
    verify(batch)
    support=pd.read_csv(batch/'training_support.csv').groupby('arm').agg(registered_weeks=('date','size'),zero_main_weeks=('main_labels',lambda x:int((x==0).sum())),main_pairs=('main_labels','sum'),infonce_pairs=('infonce_names','sum')).reset_index()
    def metrics_table(policy,rule):
        rows=[]
        names=[f'{a}{policy}_{s}_f10' for a in ARMS for s in ('plain','fixed5')]+list(mapping)
        for arm in names:
            q=m.loc[m.arm.eq(arm)&m.rule.eq(rule)].set_index('fee')
            cells=[]
            for col,mult,fmt in [('annual_calendar',100,'.2f'),('worst10_avg',100,'.2f'),('long_bp',1,'.2f'),('short_bp',1,'.2f'),('sharpe',1,'.3f'),('max_drawdown',100,'.2f')]:cells.append(' / '.join(format(q.at[f,col]*mult,fmt) for f in (10,30)))
            rows.append([arm,*cells])
        return table(pd.DataFrame(rows,columns=['signal','CAGR %','worst10 %','long bp/week','short bp/week','Sharpe','MDD %']))
    report=ROOT/'docs/research_20261119_bce_backbone_factor_results.md'
    report.write_text(f'''# 主干训练周×标签口径2×2受控重训结果

{pd.Timestamp.now(tz='Asia/Shanghai').isoformat()}，complete。[冻结协议](research_20261119_bce_backbone_factor_protocol.md)。四臂OO旧周旧标签、NO新周旧标签、ON旧周新标签、NN新周新标签，各真实seed42/43/44从相同seed初始化训8轮。全部12个主干、48个头实训，非只换小头。测试为已读历史复检。

## 控制与解释边界

只变注册训练日期与主收益标签契约(y及原生valid/maturity)，共用旧X/M、观察/覆盖mask、预处理、当前同一冻结实现及优化设置。日期因素也改变8轮内的batch总数；标签支持变化属于标签因素，未对新日期下无旧标签的周删周或造0监督。InfoNCE与暴露项的样本规则仍固定原算法。OO不是对原历史源码/硬件的逐位重现；NN也没有偷偷换成原生B0全套覆盖/特征流程，不能据此把未识别因素一并消掉。

{table(support)}

原473/123/295日期、旧40/10输入/标签及708变体全固定，两种增强、原f10 BCE和旧20/10执行。参考refold为旧BCE、refe3当前B0固定第3轮、refbest当前B0原生best。e3为主干统一固定第3轮主分析；best为各臂同一旧2018—2020验证净多头Sharpe加相同成熟滞后选轮的次分析，二者不能按测试反选。每格10/30bp，含原两档年券费；两腿bp/周，最差10%=最差30周，年化按实际持有日历，MDD周估值。

## 固定第3轮：全切换

{metrics_table('e3','full')}

## 固定第3轮：宽档

{metrics_table('e3','wide')}

## 统一验证best：全切换

{metrics_table('best','full')}

## 统一验证best：宽档

{metrics_table('best','wide')}

## 配对分解与预测诊断

逐周收益分别计算NO−OO、ON−OO、NN−NO、NN−ON，以及NN−NO−ON+OO交互。交互只报告收益差序列均值及块区间，不把它当可交易组合或CAGR贡献；其它配对另有最差10%差。8周移动块5000次，未校正大量比较，区间跨零不称两算法等效。原始全表见factorial_contrasts.csv、paired.csv。

{table(pd.DataFrame(contrasts).query("policy=='e3' and rule=='full'").round(4))}

原40/10二值目标的三阶段准确率/平衡准确率/BCE/Brier/判多周数见prediction_diagnostics.csv；概率质量与实际20/10收益不可混为一谈。头选步、成员、换向周/日期、逐年收益回撤见对应CSV。不将测试高的一格宣称未来确定最优。

## 验收与复现

12个主干同seed初始张量一致、每个8轮及完整状态/EMA/优化器/RNG留存；注册763/779周清单完整消费，0监督周明确列示。24套向量政策、72次完整580股前向核对；48头4800步、初始BCE闭式与解析梯度、投影冻结、训练统计及选中验证成绩核验；88指标/25960周独立复算、两腿净和、旧及当前B0参考7080周复现。源输入与冻结源码散列逐项核验。新GPU计算按队列在前序之后进行，未覆盖前序运行产物。

批次outputs/bce_backbone_factor_v1；启动/恢复python -u scripts/run_bce_backbone_factor.py --run，先--check验证，主干从完整training_state.pt按提交轮次恢复，下游只复用签名和哈希一致的缓存。最终证据[目录](evidence/20261119_bce_backbone_factor/README.md)。继承主干样本内表示/名单、原473标签完整性选择、历史数据修订/幸存池/回溯行业、代理成交/记平和未知券源等限制；未全量PIT认证。数据、原始向量、主干/头权重与完整周账本仅本机、未归档至异地；轻量证据不替代全量备份。未部署或自动Git提交。
''',encoding='utf8')
    evidence=ROOT/'docs/evidence/20261119_bce_backbone_factor';evidence.mkdir(parents=True,exist_ok=True)
    write(batch/'verification.json',dict(status='complete',same_seed_initializations_verified=True,fixed_training_date_lists=True,label_mask_changes_explicit=True,independent_metrics=88,full_forward_checks=72,reference_rows_reproduced=7080))
    names=['input_manifest.json','cpu_selfcheck.json','initial_models.json','backbone_dates.json','training_support.csv','predecessors_finished.json','backbone_lock.json','backbone_training_metrics.csv','backbone_identities.csv','full_forward_checks.csv','validation_lock.json','training_loss.csv','loss_checks.csv','head_identity.csv','selected_steps.csv','prediction_diagnostics.csv','member_diagnostics.csv','directions.csv','factorial_contrasts.csv','paired.csv','yearly.csv','metrics.csv','verification.json']
    copies=[]
    files=[(batch/n,n) for n in names]+[(batch/'source/scripts'/n,n) for n in ['run_bce_backbone_factor.py','train_bce_backbone_factor.py','finish_bce_backbone_factor.py']]+[(ROOT/'docs/research_20261119_bce_backbone_factor_protocol.md','protocol.md')]
    for source,name in files:
        dest=evidence/name;shutil.copyfile(source,dest);assert sha(source)==sha(dest);copies.append(dict(source=str(source.relative_to(ROOT)),copy=name,sha256=sha(dest),bytes=dest.stat().st_size))
    write(evidence/'manifest.json',copies)
    (evidence/'README.md').write_text(f'# 主干2×2受控重训证据\n\n[结果](../../research_20261119_bce_backbone_factor_results.md)。{len(copies)}项轻量证据，manifest SHA256 `{sha(evidence/"manifest.json")}`；数据、向量、权重、完整账本仅本机、未归档至异地，非独立全量恢复包。\n',encoding='utf8')
    artifacts={str(p):sha(p) for p in [report,batch/'metrics.csv',batch/'weekly.parquet',batch/'validation_lock.json',batch/'backbone_lock.json',evidence/'manifest.json']}
    write(batch/'complete.json',dict(status='complete',backbones_trained=12,backbone_epochs=96,heads_trained=48,head_training_rows=4800,metric_rows=88,weekly_rows=25960,reference_rows_reproduced=7080,artifacts=artifacts))
    write(batch/'verification.json',dict(status='complete',same_seed_initializations_verified=True,fixed_training_date_lists=True,label_mask_changes_explicit=True,independent_metrics=88,full_forward_checks=72,reference_rows_reproduced=7080))
    # Refresh only this batch's navigation line; preserve contemporaneous unrelated entries.
    index=ROOT/'docs/INDEX.md';text=index.read_text(encoding='utf8');lines=text.splitlines()
    prefix='主干训练周×标签口径2×2'
    new=prefix+'（完成）：[协议](research_20261119_bce_backbone_factor_protocol.md) · [完整结果](research_20261119_bce_backbone_factor_results.md)。12主干/48头、88指标/25960周；同seed初始化、原日期与参考7080周复现通过。以结果及complete.json为准。'
    lines=[new if line.startswith(prefix) else line for line in lines];index.write_text('\n'.join(lines)+'\n',encoding='utf8')
    ledger=ROOT/'docs/experiment_ledger.md'
    with ledger.open('a',encoding='utf8') as f:f.write('\n2026-11-19 主干训练周×标签口径2×2完成：[协议](research_20261119_bce_backbone_factor_protocol.md) · [结果](research_20261119_bce_backbone_factor_results.md)。12个真实主干96轮，48头4800步，注册日期不删周，标签有效性变化显式留痕；固定第3轮与统一验证best分列，88指标/25960周及参考7080周验收。因果范围限定于固定输入/覆盖/实现的两因素，不将交互或CAGR差额当独立alpha。\n')
    print('Completed 12 backbones, 48 heads, 88 metrics and 25960 weekly rows.',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--encode',action='store_true');g.add_argument('--finish',action='store_true');a=p.parse_args()
    if a.encode:encode(a.batch)
    else:finish(a.batch)


if __name__=='__main__':main()
