"""Recheck completed artifacts without changing training, locks or published files."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from attention_followup import LegPool

ROOT=Path.cwd(); OUT=ROOT/'outputs/bce_week_components_v1'; HERE=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))
csv=lambda p:pd.read_csv(p,keep_default_na=False)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    torch.set_num_threads(4)
    done=read(OUT/'complete.json'); manifest=read(OUT/'input_manifest.json')
    for p,h in done['artifacts'].items():assert sha(p)==h,p
    for p,h in manifest['files'].items():assert sha(p)==h,p
    for p,h in manifest['source'].items():assert sha(OUT/'source'/p)==h,p
    evidence=ROOT/'docs/evidence/20261120_bce_week_components'
    copies=read(evidence/'manifest.json')
    for r in copies:assert sha(evidence/r['copy'])==sha(ROOT/r['source'])==r['sha256']
    days=read(OUT/'backbone_dates.json'); a,b=set(days['BASE']),set(days['BOTH'])
    assert set(days['DROP'])==a&b and set(days['ADD'])==a|b
    assert [len(days[k]) for k in ('BASE','DROP','ADD','BOTH')]==[763,733,809,779]
    differences=read(OUT/'date_differences.json')
    assert set(differences['removed'])==a-b and set(differences['added'])==b-a
    with np.load(ROOT/'outputs/bce_backbone_factor_v1/shared_inputs.npz') as z:dates=pd.DatetimeIndex(z['dates'])
    initial={r['seed']:r['state_sha256'] for r in read(ROOT/'outputs/bce_backbone_factor_v1/initial_models.json')}
    models=[]; identities=[]
    for kind,n in [('DROP',733),('ADD',809),('BOTH',779)]:
        for seed in (42,43,44):
            plan=read(OUT/f'plans/{kind}_s{seed}.json');run=OUT/f'trajectories/{kind}_s{seed}'
            registered=plan['registered_indices']; assert dates[registered].strftime('%Y-%m-%d').tolist()==days[kind]
            batchcount=(n+15)//16; total=max(batchcount*8,384)
            assert plan['batches_per_native_pass']==batchcount and plan['total_updates']==total
            generated=[];p=0
            while len(generated)<total:
                order=np.random.default_rng(seed+p).permutation(registered).tolist()
                generated.extend([order[i:i+16] for i in range(0,n,16)]);p+=1
            assert generated[:total]==plan['batches']
            assert plan['native_end_steps']==[batchcount*i for i in range(1,9)]
            assert plan['matched_end_steps']==[48*i for i in range(1,9)]
            expected=sorted(set(plan['native_end_steps']+plan['matched_end_steps']))
            assert [s['end_step'] for s in plan['segments']]==expected
            completion=read(run/'trajectory_complete.json');assert completion['actual_updates']==total
            state=torch.load(run/'training_state.pt',weights_only=True,map_location='cpu')
            assert set(int(v['step']) for v in state['optimizer']['state'].values())=={total}
            assert state['completed_epochs']==len(expected) and state['teacher'] and state['cuda_rng']
            assert read(OUT/f'initialization_checks/{kind}_s{seed}.json')['initial_state_sha256']==initial[seed]
            assert read(run/'training_protocol.json')['training_dates']==days[kind]
            identities.append(state['identity']['data']);del state
            t=csv(run/'trajectory_metrics.csv');assert t.global_step.tolist()==expected
            if kind=='BOTH':
                q=csv(run/'parent_native_reproduction.csv');assert len(q)==8 and q.max_parameter_error.eq(0).all()
            models.append(dict(kind=kind,seed=seed,weeks=n,updates=total,saved_segments=len(expected)))
    for i in range(len(identities[0])):assert all(v[i]==identities[0][i] for v in identities)
    assert sum(r['updates'] for r in models)==3552
    pd.DataFrame(models).to_csv(HERE/'trajectory_acceptance.csv',index=False)
    points=csv(OUT/'policy_validation_points.csv'); inventory=read(OUT/'backbone_lock.json')['models']
    assert len(points)==192 and len(inventory)==48
    for item in inventory:
        q=points.loc[points.case.eq(item['case'])&points.seed.eq(item['seed'])].sort_values('phase');assert len(q)==8
        selected=2 if item['policy']=='e3' else int(np.argmax(q.validation_sharpe.to_numpy()))
        assert item['phase']==selected+1 and item['updates']==int(q.iloc[selected].updates)
        assert sha(item['checkpoint'])==item['checkpoint_sha256']
    lock=read(OUT/'validation_lock.json');assert len(lock['selections'])==96
    trace=csv(OUT/'training_loss.csv'); snapshots=csv(OUT/'parameter_snapshots.csv');assert len(trace)==9600
    with np.load(ROOT/'outputs/bce_old_roster_vectors_v1/old_s42_data.npz') as z:
        labels={k:z[k].copy() for k in ('y','vy','aug_y','aug_w')}
    encoded=read(OUT/'encoded.json'); members={phase:{} for phase in ('train','validation','test')};headchecks=[]
    for i,item in enumerate(inventory):
        path=item['data_path'];assert sha(path)==encoded['cache_hashes'][path]
        with np.load(path) as z:
            for k,v in labels.items():np.testing.assert_array_equal(z[k],v)
            assert z['base'].shape==(473,50,129) and z['vx'].shape==(123,50,129) and z['hx'].shape==(295,50,129)
            flat=z['base'].reshape(-1,129);mu=flat.mean(0);sd=flat.std(0)+1e-6
            for suffix in ('plain','fixed5'):
                row=next(r for r in lock['selections'] if r['family']==item['family'] and r['encoder_seed']==item['seed'] and r['suffix']==suffix)
                cp=torch.load(row['path'],weights_only=True,map_location='cpu');assert sha(row['path'])==lock['head_hashes'][str(Path(row['path']).resolve())]
                np.testing.assert_array_equal(cp['mu'],mu);np.testing.assert_array_equal(cp['sd'],sd)
                q=trace.loc[trace.arm.eq(row['arm'])&trace.head_seed.eq(item['seed'])]
                assert len(q)==100 and q.step.tolist()==list(range(1,101))
                assert int(q.loc[q.val_bce.idxmin(),'step'])==row['step']
                s=snapshots.loc[snapshots.arm.eq(row['arm'])&snapshots.seed.eq(item['seed'])].set_index('step')
                assert s.at[10,'projection_sha256']==s.at[100,'projection_sha256']
                head=LegPool(False).eval();head.load_state_dict(cp['state'])
                for phase,key in [('train','base'),('validation','vx'),('test','hx')]:
                    with torch.no_grad():v=head((torch.from_numpy(z[key])-mu)/sd).flatten().numpy()
                    members[phase][row['arm']+'_s'+str(item['seed'])]=v
                    if phase=='validation':
                        loss=float(F.binary_cross_entropy_with_logits(torch.from_numpy(v),torch.tensor(labels['vy']>0,dtype=torch.float32)))
                        np.testing.assert_allclose(loss,row['val_bce'],atol=2e-6,rtol=0)
                headchecks.append(dict(arm=row['arm'],seed=item['seed'],selected_step=row['step'],frozen_projection=True))
        if i%12==0:print('Audited representations',i+1,48,flush=True)
    pd.DataFrame(headchecks).to_csv(HERE/'head_acceptance.csv',index=False)
    for phase,parts in members.items():
        saved=csv(OUT/f'{phase}_member_logits.csv').set_index('date');signal=csv(OUT/f'{phase}_logits.csv').set_index('date')
        for name,v in parts.items():np.testing.assert_allclose(v,saved[name],atol=1e-7,rtol=0)
        for arm in {r['arm'] for r in lock['selections']}:
            v=np.mean([parts[arm+'_s'+str(seed)] for seed in (42,43,44)],axis=0)
            np.testing.assert_allclose(v,signal[arm],atol=1e-7,rtol=0);np.testing.assert_array_equal(v>0,signal[arm]>0)
    from replay_equal_weight_model_books import legacy_inputs
    _,dateindex,_,gaps,*_=legacy_inputs();test=csv(OUT/'test_logits.csv').set_index('date')
    targets=dict(train=labels['y']>0,validation=labels['vy']>0,test=gaps[dateindex.get_indexer(pd.to_datetime(test.index))]>0)
    diagnostics=csv(OUT/'prediction_diagnostics.csv')
    for phase in members:
        s=csv(OUT/f'{phase}_logits.csv');y=targets[phase]
        for arm in test:
            z=s[arm].to_numpy();pred=z>0;prob=1/(1+np.exp(-z))
            values=[(pred==y).mean(),.5*(pred[y].mean()+(~pred[~y]).mean()),np.mean(np.logaddexp(0,z)-y*z),np.mean((prob-y)**2)]
            d=diagnostics.loc[diagnostics.phase.eq(phase)&diagnostics.arm.eq(arm)].iloc[0]
            np.testing.assert_allclose(values,[d.accuracy,d.balanced_accuracy,d.bce,d.brier],atol=1e-7,rtol=0)
    w=pd.read_parquet(OUT/'weekly.parquet');m=csv(OUT/'metrics.csv')
    assert len(w)==44840 and len(m)==152 and not w.duplicated(['arm','rule','fee','date']).any()
    assert w.groupby(['arm','rule','fee']).size().eq(295).all()
    np.testing.assert_allclose(w.net,w.long_net+w.short_net,atol=1e-12,rtol=0)
    np.testing.assert_allclose(w.net,w.gross_ret-w.trading_cost-w.borrow_cost,atol=1e-12,rtol=0)
    years=(pd.Timestamp('2026-10-19')-pd.Timestamp('2021-01-11')).days/365.2425
    for r in m.itertuples():
        q=w.loc[w.arm.eq(r.arm)&w.rule.eq(r.rule)&w.fee.eq(r.fee)].sort_values('date');v=q.net.to_numpy();nav=np.r_[1.,np.cumprod(1+v)]
        computed=[nav[-1]**(1/years)-1,np.max(1-nav/np.maximum.accumulate(nav)),v.mean()/v.std(ddof=1)*np.sqrt(52),np.sort(v)[:30].mean(),q.long_net.mean()*1e4,q.short_net.mean()*1e4]
        np.testing.assert_allclose(computed,[r.annual_calendar,r.max_drawdown,r.sharpe,r.worst10_avg,r.long_bp,r.short_bp],atol=1e-12,rtol=0)
    for case,old in [('NB','OO'),('MB','OO'),('NC','NO')]:
        parent=pd.read_parquet(ROOT/'outputs/bce_backbone_factor_v1/weekly.parquet')
        for policy in ('e3','best'):
            for suffix in ('plain','fixed5'):
                q=w[w.arm.eq(f'{case}{policy}_{suffix}_f10')].merge(parent[parent.arm.eq(f'{old}{policy}_{suffix}_f10')],on=['rule','fee','date'],validate='one_to_one');assert len(q)==1180
                for k in ['net','gross_ret','trading_cost','borrow_cost','long_net','short_net','turnover']:np.testing.assert_allclose(q[k+'_x'],q[k+'_y'],atol=1e-12,rtol=0)
    contrasts=csv(OUT/'contrasts.csv');assert len(contrasts)==192
    for r in contrasts.itertuples():
        q=w.loc[w.rule.eq(r.rule)&w.fee.eq(r.fee)].pivot(index='date',columns='arm',values='net')
        name=lambda budget,c:f'{budget}{c}{r.policy}_{r.suffix}_f10'
        if r.budget=='M_minus_N':v=q[name('M',r.contrast)]-q[name('N',r.contrast)]
        elif r.contrast=='delete_add_interaction':v=q[name(r.budget,'C')]-q[name(r.budget,'D')]-q[name(r.budget,'A')]+q[name(r.budget,'B')]
        else:v=q[name(r.budget,dict(delete30='D',add46='A',both='C')[r.contrast])]-q[name(r.budget,'B')]
        np.testing.assert_allclose(v.mean()*1e4,r.mean_delta_bps,atol=1e-9,rtol=0)
    diag=diagnostics.loc[diagnostics.phase.eq('test')].drop(columns=['phase'])
    merged=m.merge(diag,on='arm',validate='many_to_one').merge(csv(OUT/'actual20_diagnostics.csv'),on='arm',validate='many_to_one')
    merged.to_csv(HERE/'all_metrics_with_accuracy.csv',index=False)
    result=dict(status='passed',input_hashes=len(manifest['files']),source_hashes=len(manifest['source']),published_evidence=len(copies),trajectories=9,backbone_updates=3552,policy_slots=24,representations=48,head_fits=96,training_rows=9600,phase_logit_checks=96,diagnostic_checks=114,metrics=152,weekly_rows=44840,contrasts=192,mean_intervals_excluding_zero=int(((contrasts.mean_lo_bps>0)|(contrasts.mean_hi_bps<0)).sum()),notes='Original artifacts preserved; matched endpoints are update stages, not complete passes. CSV case NA read as literal string.')
    (HERE/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
