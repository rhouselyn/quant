"""Read-only numerical acceptance and attribution; preserve the original batch."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import yaml

from attention_followup import LegPool

ROOT=Path.cwd()
OUT=ROOT/'outputs/bce_backbone_factor_v1'
HERE=Path(__file__).resolve().parent
ARMS=('OO','NO','ON','NN')


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def main():
    torch.set_num_threads(4);HERE.mkdir(parents=True,exist_ok=True)
    complete=read(OUT/'complete.json');manifest=read(OUT/'input_manifest.json')
    for p,h in complete['artifacts'].items():assert sha(p)==h,('published artifact changed',p)
    for p,h in manifest['files'].items():assert sha(p)==h,('input changed',p)
    for p,h in manifest['source'].items():assert sha(OUT/'source'/p)==h,('source changed',p)
    evidence=ROOT/'docs/evidence/20261119_bce_backbone_factor'
    copies=read(evidence/'manifest.json')
    for row in copies:
        assert sha(ROOT/row['source'])==row['sha256'] and sha(evidence/row['copy'])==row['sha256']
    support=pd.read_csv(OUT/'training_support.csv');initial={r['seed']:r['state_sha256'] for r in read(OUT/'initial_models.json')}
    oldparams=[];models=[];identities=[]
    for seed in (42,43,44):
        for arm in ARMS:
            run=OUT/f'runs/{arm}_s{seed}';cfg=yaml.safe_load((run/'config.yaml').read_text(encoding='utf8'))
            expected=yaml.safe_load((OUT/f'configs/{arm}_s{seed}.yaml').read_text(encoding='utf8'));assert cfg==expected
            cp=torch.load(run/'training_state.pt',weights_only=True,map_location='cpu')
            assert cp['completed_epochs']==8 and cp['optimizer'] and cp['teacher']
            identities.append((arm,seed,cp['identity']['data']))
            actual=read(OUT/f'initialization_checks/{arm}_s{seed}.json');assert actual['initial_state_sha256']==initial[seed]
            dates=read(run/'training_protocol.json')['training_dates'];assert dates==read(OUT/'backbone_dates.json')[cfg['factor_week_recipe']]
            v=read(run/'train_verification.json');expected_counts=support.loc[support.arm.eq(arm)].set_index('date').main_labels
            for idx,count in v['supervised_per_week'].items():
                with np.load(OUT/'shared_inputs.npz') as a:day=str(a['dates'][int(idx)])
                assert count==expected_counts.at[day]
            t=pd.read_csv(run/'training_metrics.csv');assert len(t)==8
            best=int(t.loc[t.val_long_net_sharpe_selection.idxmax(),'epoch']);assert best==read(run/'metrics.json')['best_epoch']
            a=torch.load(run/'best.pt',weights_only=True,map_location='cpu');b=torch.load(run/f'epoch_{best}.pt',weights_only=True,map_location='cpu');assert all(torch.equal(a[k],b[k]) for k in a)
            assert all((run/f'epoch_{k}.pt').exists() for k in range(1,9))
            if arm=='OO':
                old=ROOT/'outputs'/('abl2000_base' if seed==42 else f'abl2000_base_s{seed}')
                original=torch.load(old/'best.pt',weights_only=True,map_location='cpu');assert set(a)==set(original)
                error=max(float((a[k]-original[k]).abs().max()) for k in a if a[k].dtype.is_floating_point)
                assert error==0.;oldparams.append(dict(seed=seed,best_epoch=best,max_parameter_error=error))
            models.append(dict(arm=arm,seed=seed,best_epoch=best,weeks=len(dates),full_state=True,optimizer_steps=read(run/'factor_complete.json')['optimizer_steps']))
    for _,_,values in identities:
        for k in (0,3,4,5,6,7,8,9,10,11,12):assert values[k]==identities[0][2][k]
    for _,label in [('OO','old'),('NO','old'),('ON','new'),('NN','new')]:
        group=[v for a,_,v in identities if a in (('OO','NO') if label=='old' else ('ON','NN'))]
        for k in (1,2):assert len({v[k] for v in group})==1
    pd.DataFrame(models).to_csv(HERE/'backbone_acceptance.csv',index=False);pd.DataFrame(oldparams).to_csv(HERE/'old_weight_reproduction.csv',index=False)
    w=pd.read_parquet(OUT/'weekly.parquet');m=pd.read_csv(OUT/'metrics.csv');signals=pd.read_csv(OUT/'test_logits.csv',parse_dates=['date']).set_index('date')
    assert len(m)==88 and len(w)==25960 and signals.shape==(295,22)
    assert not w.duplicated(['arm','rule','fee','date']).any() and w.groupby(['arm','rule','fee']).size().eq(295).all()
    np.testing.assert_allclose(w.net,w.long_net+w.short_net,atol=1e-12,rtol=0)
    years=(pd.Timestamp('2026-10-19')-pd.Timestamp('2021-01-11')).days/365.2425
    for row in m.itertuples():
        g=w.loc[w.arm.eq(row.arm)&w.rule.eq(row.rule)&w.fee.eq(row.fee)].sort_values('date');r=g.net.to_numpy();nav=np.r_[1.,np.cumprod(1+r)]
        calculated=[nav[-1]**(1/years)-1,np.max(1-nav/np.maximum.accumulate(nav)),r.mean()/r.std(ddof=1)*np.sqrt(52),np.sort(r)[:30].mean(),g.long_net.mean()*1e4,g.short_net.mean()*1e4]
        np.testing.assert_allclose(calculated,[row.annual_calendar,row.max_drawdown,row.sharpe,row.worst10_avg,row.long_bp,row.short_bp],atol=1e-12,rtol=0)
    ref=pd.read_parquet(ROOT/'outputs/bce_b0_best_v1/weekly.parquet');mapping={f'ref{label}_{suffix}':prefix+suffix+ending for label,prefix,ending in [('old','old_',''),('e3','e3_','_f10'),('best','best_','_f10')] for suffix in ('plain','fixed5')}
    controls=w.loc[w.arm.isin(mapping)].copy();controls['arm']=controls.arm.map(mapping)
    q=controls.merge(ref,on=['arm','rule','fee','date'],validate='one_to_one');assert len(q)==7080
    for col in ('net','gross_ret','trading_cost','borrow_cost','turnover','long_net','short_net'):np.testing.assert_allclose(q[col+'_x'],q[col+'_y'],atol=1e-12,rtol=0)
    for suffix in ('plain','fixed5'):
        a=w.loc[w.arm.eq('OObest_'+suffix+'_f10')];b=w.loc[w.arm.eq('refold_'+suffix)];q=a.merge(b,on=['rule','fee','date'],validate='one_to_one');assert len(q)==1180
        for col in ('net','gross_ret','trading_cost','borrow_cost'):np.testing.assert_array_equal(q[col+'_x'],q[col+'_y'])
    trace=pd.read_csv(OUT/'training_loss.csv');sn=pd.read_csv(OUT/'parameter_snapshots.csv');assert len(trace)==4800
    lock=read(OUT/'validation_lock.json');assert len(lock['selections'])==48
    phase_members={phase:{} for phase in ('train','validation','test')};targets={}
    with np.load(ROOT/'outputs/bce_old_roster_vectors_v1/old_s42_data.npz') as a:reference_labels={k:a[k].copy() for k in ('y','vy','aug_y','aug_w')}
    for row in lock['selections']:
        family,seed=row['family'],row['encoder_seed'];arm=row['arm'];cp=torch.load(row['path'],weights_only=True,map_location='cpu')
        h=LegPool(False).eval();h.load_state_dict(cp['state']);t=trace.loc[trace.arm.eq(arm)&trace.head_seed.eq(seed)]
        assert len(t)==100 and int(t.loc[t.val_bce.idxmin(),'step'])==row['step']
        q=sn.loc[sn.arm.eq(arm)&sn.seed.eq(seed)].set_index('step');assert q.at[10,'projection_sha256']==q.at[100,'projection_sha256']
        with np.load(OUT/f'{family}_s{seed}_data.npz') as a:
            for k,v in reference_labels.items():np.testing.assert_array_equal(a[k],v)
            flat=a['base'].reshape(-1,129);np.testing.assert_array_equal(cp['mu'],flat.mean(0));np.testing.assert_array_equal(cp['sd'],flat.std(0)+1e-6)
            targets['train']=a['y']>0;targets['validation']=a['vy']>0
            for phase,key in [('train','base'),('validation','vx'),('test','hx')]:
                with torch.no_grad():z=h((torch.from_numpy(a[key])-cp['mu'])/cp['sd']).flatten().numpy()
                phase_members[phase].setdefault(arm,[]).append(z)
                if phase=='validation':np.testing.assert_allclose(float(F.binary_cross_entropy_with_logits(torch.from_numpy(z),torch.tensor(targets[phase],dtype=torch.float32))),row['val_bce'],atol=2e-6,rtol=0)
    logit_checks=[]
    for phase in phase_members:
        saved=pd.read_csv(OUT/f'{phase}_logits.csv',parse_dates=['date']).set_index('date')
        for arm,parts in phase_members[phase].items():
            z=np.mean(parts,axis=0);np.testing.assert_allclose(z,saved[arm],atol=1e-7,rtol=0);np.testing.assert_array_equal(z>0,saved[arm]>0)
            logit_checks.append(dict(phase=phase,arm=arm,max_logit_error=float(np.abs(z-saved[arm]).max()),directions_exact=True))
    pd.DataFrame(logit_checks).to_csv(HERE/'logit_reproduction.csv',index=False)
    from replay_equal_weight_model_books import legacy_inputs
    d,dates,_,gaps,*_=legacy_inputs();targets['test']=gaps[dates.get_indexer(signals.index)]>0
    diagnostics=pd.read_csv(OUT/'prediction_diagnostics.csv')
    for phase in ('train','validation','test'):
        saved=pd.read_csv(OUT/f'{phase}_logits.csv');y=targets[phase]
        for arm in signals:
            z=saved[arm].to_numpy();choice=z>0;prob=1/(1+np.exp(-z))
            values=[(choice==y).mean(),.5*((choice[y]).mean()+(~choice[~y]).mean()),np.mean(np.logaddexp(0,z)-y*z),np.mean((prob-y)**2)]
            q=diagnostics.loc[diagnostics.phase.eq(phase)&diagnostics.arm.eq(arm)].iloc[0]
            np.testing.assert_allclose(values,[q.accuracy,q.balanced_accuracy,q.bce,q.brier],atol=1e-7,rtol=0)
    base=w.loc[w.arm.eq('refold_plain')&w.fee.eq(10)];full=base.loc[base.rule.eq('full')].set_index('date').reindex(signals.index);wide=base.loc[base.rule.eq('wide')].set_index('date').reindex(signals.index)
    olddir=signals.refold_plain.gt(0).to_numpy();long=np.where(olddir,full.gross_ret,(wide.gross_ret-.6*full.gross_ret)/.4);short=np.where(olddir,(wide.gross_ret-.7*full.gross_ret)/.3,full.gross_ret);gap=long-short
    accuracy=[];attribution=[];changes=[]
    for arm in signals:
        pred=signals[arm].gt(0).to_numpy();actual=gap>0;y=targets['test'];q=diagnostics.loc[diagnostics.phase.eq('test')&diagnostics.arm.eq(arm)].iloc[0]
        accuracy.append(dict(arm=arm,accuracy40=float(q.accuracy),balanced_accuracy40=float(q.balanced_accuracy),accuracy20_gross=float((pred==actual).mean()),gross_regret_bp=float((np.where(pred,long,short)-np.maximum(long,short)).mean()*1e4),test_bce=float(q.bce),long_weeks=int(pred.sum())))
        if arm.startswith('ref'):continue
        suffix=arm.split('_')[1];control='refold_'+suffix;dw=pred.astype(float)-signals[control].gt(0).astype(float).to_numpy()
        changed=signals.index[dw!=0];changes.append(dict(arm=arm,control=control,changed_weeks=len(changed),changed_dates='|'.join(changed.strftime('%Y-%m-%d'))))
        for rule in ('wide','full'):
            scale=.3 if rule=='wide' else 1.;gross=float((scale*dw*gap).mean()*1e4);exposure=float(scale*dw.mean()*gap.mean()*1e4)
            for fee in (10,30):
                a=w.loc[w.arm.eq(arm)&w.rule.eq(rule)&w.fee.eq(fee)].set_index('date').reindex(signals.index);b=w.loc[w.arm.eq(control)&w.rule.eq(rule)&w.fee.eq(fee)].set_index('date').reindex(signals.index)
                np.testing.assert_allclose(a.gross_ret-b.gross_ret,scale*dw*gap,atol=1e-12,rtol=0)
                trade=float((a.trading_cost-b.trading_cost).mean()*1e4);borrow=float((a.borrow_cost-b.borrow_cost).mean()*1e4);net=float((a.net-b.net).mean()*1e4)
                np.testing.assert_allclose(net,gross-trade-borrow,atol=1e-9,rtol=0)
                attribution.append(dict(arm=arm,control=control,rule=rule,fee=fee,net_delta_bp=net,gross_delta_bp=gross,mean_exposure_bp=exposure,timing_covariance_bp=gross-exposure,extra_trading_bp=trade,extra_borrow_bp=borrow))
    pd.DataFrame(accuracy).to_csv(HERE/'accuracy_and_magnitude.csv',index=False);pd.DataFrame(attribution).to_csv(HERE/'direction_cost_attribution.csv',index=False);pd.DataFrame(changes).to_csv(HERE/'direction_changes.csv',index=False)
    contrasts=pd.read_csv(OUT/'factorial_contrasts.csv');assert len(contrasts)==80
    for row in contrasts.itertuples():
        q=w.loc[w.rule.eq(row.rule)&w.fee.eq(row.fee)].pivot(index='date',columns='arm',values='net');names={a:f'{a}{row.policy}_{row.suffix}_f10' for a in ARMS}
        pairs={'weeks_given_old_labels':('NO','OO'),'labels_given_old_weeks':('ON','OO'),'labels_given_new_weeks':('NN','NO'),'weeks_given_new_labels':('NN','ON')}
        if row.contrast=='interaction_weekly_mean':value=q[names['NN']]-q[names['NO']]-q[names['ON']]+q[names['OO']]
        else:
            a,b=pairs[row.contrast];value=q[names[a]]-q[names[b]]
            tail=lambda x:np.sort(x.to_numpy())[:30].mean()*1e4
            np.testing.assert_allclose(tail(q[names[a]])-tail(q[names[b]]),row.tail10_delta_bps,atol=1e-9,rtol=0)
        np.testing.assert_allclose(value.mean()*1e4,row.mean_delta_bps,atol=1e-9,rtol=0)
    bridge=[]
    for suffix in ('plain','fixed5'):
        for rule in ('wide','full'):
            for fee in (10,30):
                q=w.loc[w.rule.eq(rule)&w.fee.eq(fee)].groupby('arm').net.mean()*1e4
                for a,b,label in [('NO','OO','weeks'),('ON','OO','labels'),('NN','OO','both')]:
                    fixed=q[f'{a}e3_{suffix}_f10']-q[f'{b}e3_{suffix}_f10'];best=q[f'{a}best_{suffix}_f10']-q[f'{b}best_{suffix}_f10']
                    bridge.append(dict(suffix=suffix,rule=rule,fee=fee,factor=label,e3_delta_bp=fixed,best_delta_bp=best,selection_bridge_bp=best-fixed))
    pd.DataFrame(bridge).to_csv(HERE/'checkpoint_selection_bridge.csv',index=False)
    merged=m.merge(pd.DataFrame(accuracy),on='arm',validate='many_to_one');assert len(merged)==88;merged.to_csv(HERE/'all_metrics_with_accuracy.csv',index=False)
    passed=dict(status='passed',backbones=12,epochs=96,head_checkpoints=48,training_rows=4800,metric_rows=88,weekly_rows=25960,original_artifact_hashes_verified=True,input_hashes=len(manifest['files']),source_hashes=len(manifest['source']),evidence_copies=len(copies),old_three_best_parameters_exact=True,old_best_weekly_rows_exact=2360,reference_rows_exact=7080,independent_diagnostics=66,independent_contrasts=80,mean_logit_checked=True,selected_validation_checked=True,frozen_projection_checked=True)
    (HERE/'verification.json').write_text(json.dumps(passed,indent=2),encoding='utf8');print(json.dumps(passed,indent=2),flush=True)


if __name__=='__main__':main()
