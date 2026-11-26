"""Sequential financial-family OOF scalar reranking using the original bounded linear head."""
import argparse
import copy
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'outputs/optimizer_activation_v1/frozen_source'
sys.path.insert(0,str(SRC/'src'))
import numpy as np
import pandas as pd
import torch
import yaml
from threadpoolctl import threadpool_limits
from quant_mvp.financial_return import build_model,training_anchors
from quant_mvp.hierarchy_data import arrays
from quant_mvp.hierarchy_engine import make_batch
from quant_mvp.financial_scoring import fuse_probability_epochs
import run_p4_muon_seeds as q
_visibility=os.environ.get('CUDA_VISIBLE_DEVICES')
import replay_linear_seed_ensemble as linear
if _visibility is None:
    os.environ.pop('CUDA_VISIBLE_DEVICES',None)
else:
    os.environ['CUDA_VISIBLE_DEVICES']=_visibility

OUT=ROOT/'outputs/pseries_linear_seeds_v1'
DEPENDENCY=ROOT/'outputs/p6_muon_seeds_v1'
FAMILIES=('P4','P6','P4_MUON_SQRELU')
SEEDS=(42,43,44,45,46)
PROTOCOL=ROOT/'docs/research_20261120_pseries_linear_seeds_protocol.md'
read,write,sha=q.read,q.write,q.sha
q.OUT=OUT


def state(status,**values):q.state(status,**values)


def wait_dependency():
    while True:
        if not (DEPENDENCY/'state.json').exists():
            state('waiting_dependency',dependency=str(DEPENDENCY));time.sleep(30);continue
        note=read(DEPENDENCY/'state.json')
        if note['status'] in ('failed','halted','dependency_failed'):
            raise RuntimeError(f'P6 dependency failed: {note}')
        if note['status']=='complete':
            complete=read(DEPENDENCY/'report/complete.json');assert complete['status']=='complete'
            for name,digest in complete['evidence'].items():assert sha(Path(name))==digest,name
            return
        state('waiting_dependency',dependency=note);time.sleep(30)


def disk_gate():
    while shutil.disk_usage(ROOT).free<4*1024**3:
        state('waiting_disk',minimum_free_gib=4);time.sleep(30)


def parent_specs():
    records=read(ROOT/'outputs/p4_muon_seeds_v1/specs.json')+read(DEPENDENCY/'specs.json')
    specs={(s['arm'],s['seed']):s for s in records if s['arm'] in FAMILIES}
    assert set(specs)=={(f,s) for f in FAMILIES for s in SEEDS}
    return specs


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[PROTOCOL,Path(__file__),ROOT/'scripts/report_pseries_linear_seeds.py',
        ROOT/'scripts/run_p6_muon_seeds.py',ROOT/'scripts/report_p6_muon_seeds.py',
        ROOT/'scripts/run_p4_muon_seeds.py',ROOT/'scripts/replay_linear_seed_ensemble.py',
        ROOT/'scripts/replay_tail_rerank.py',ROOT/'scripts/report_linear_seed_ensemble.py',
        ROOT/'scripts/report_rolling_anchor_seeds.py',ROOT/'scripts/replay_rank_ensemble.py',
        ROOT/'outputs/optimizer_activation_v1/frozen_manifest.json',linear.SOURCE,linear.TRAIN_WEEKLY,
        q.TAPE,q.TAPE.with_name('eligibility.parquet'),
        ROOT/'outputs/p4_muon_seeds_v1/specs.json',ROOT/'outputs/p4_muon_seeds_v1/report/complete.json']
    frozen=read(ROOT/'outputs/optimizer_activation_v1/frozen_manifest.json')['frozen_files']
    for name,digest in frozen.items():
        assert sha(SRC/name)==digest,name
        paths.append(SRC/name)
    for p in (q.TRAIN,q.STANDARD/'validation',q.STANDARD/'history'):
        manifest=read(p/'manifest.json');paths.append(p/'manifest.json')
        for name,digest in manifest['files'].items():
            assert sha(p/name)==digest;paths.append(p/name)
    manifest=dict(files={str(p):sha(p) for p in sorted(set(paths))},families=list(FAMILIES),seeds=list(SEEDS),
        budget=dict(prefix_fits=30,prefix_epochs=8,heads=30,head_epochs=12,updates_per_head=4896),dependency=str(DEPENDENCY))
    q.immutable(OUT/'input_manifest.json',manifest)
    q.immutable(OUT/'rule_lock.json',dict(families=list(FAMILIES),seeds=list(SEEDS),features=linear.FEATURES,
        dimension=33,epochs=12,rho=.25,fees=[[10,.0835],[30,.12]],
        fusion='raw financial epoch means then one full-pool zscore per leg/date',
        ensemble='complete common ranks; common final long exclusion',dependency=str(DEPENDENCY)))
    return manifest


def scalar_pair(raw,epochs):
    # This exactly preserves the original raw-unit financial epoch fusion.
    return fuse_probability_epochs(raw,epochs)[['date','symbol','score']]


def normalize(frame):
    frame=frame.copy()
    for col in ('score_long','score_short'):
        frame[col]=frame[col].astype(np.float64)
        frame[col]=frame.groupby('date')[col].transform(linear.tail.zscore)
    return frame


def source(spec,phase):
    q.verify_scores(spec,phase)
    directory=q.STANDARD/('validation' if phase=='validation' else 'history')
    base,schedule,_=linear.tail.phase_proxy(directory,linear.tail.snapshot(directory),q.TAPE,
        q.TAPE.with_name('eligibility.parquet'),phase=phase)
    raw=pd.read_parquet(spec['validation_scores' if phase=='validation' else 'test_scores']);raw.date=pd.to_datetime(raw.date)
    lock=read(spec['lock'])
    raw_frame=linear.tail.score_pair(base,*[scalar_pair(raw,lock[leg+'_epochs']) for leg in ('long','short')],schedule)
    frame=linear.tail.attach_features(normalize(raw_frame),directory/'weekly.parquet',linear.FEATURES)
    return frame,schedule,raw_frame


def prefix_config(spec,year):
    cfg=yaml.safe_load((Path(spec['run'])/'config.yaml').read_text(encoding='utf8'))
    dates=pd.DatetimeIndex(pd.read_parquet(q.TRAIN/'sessions.parquet').date)
    cutoff=pd.Timestamp(f'{year}-01-01',tz='Asia/Shanghai');cut=int(dates.searchsorted(cutoff.tz_localize(None)))
    return dict(cfg,fit_cutoff=cutoff.isoformat(),train_end=cut,valid_end=cut+1,epochs=8,
        save_epoch_checkpoints=True,save_epoch_scores=False)


@torch.inference_mode()
def export_oof(run,cfg,days,path):
    identity=dict(config=sha(run/'config.yaml'),preprocessing=sha(run/'preprocessing.json'),checkpoint=sha(run/'epoch_8.pt'),
        days=[str(pd.Timestamp(d).date()) for d in days],source=sha(Path(__file__)))
    if path.exists() and path.with_suffix('.json').exists():
        meta=read(path.with_suffix('.json'));assert meta['identity']==identity and meta['sha256']==sha(path);return
    pre=read(run/'preprocessing.json');cfg=dict(cfg,scores_only=True,frozen_preprocessing=pre)
    data=arrays(cfg);dates,symbols=pd.DatetimeIndex(data[6]),pd.Index(data[7])
    model=build_model(cfg,data[8],data[9]).to('cuda').eval()
    model.load_state_dict(torch.load(run/'epoch_8.pt',map_location='cuda',weights_only=True))
    pieces=[]
    for start in range(0,len(days),4):
        ts=dates.get_indexer(days[start:start+4]);assert (ts>=0).all()
        output=model(*make_batch(data,ts,cfg,torch.device('cuda')))
        scores=output['mu_log'].cpu().numpy()
        for j,t in enumerate(ts):
            mask=data[4][t]
            pieces.append(pd.DataFrame(dict(date=dates[t],symbol=symbols[mask],encoder_score=scores[j,mask])))
    frame=pd.concat(pieces,ignore_index=True);assert not frame.duplicated(['date','symbol']).any()
    tmp=path.with_suffix('.partial.parquet');frame.to_parquet(tmp,index=False);tmp.replace(path)
    write(path.with_suffix('.json'),dict(identity=identity,sha256=sha(path)))
    del model,data;torch.cuda.empty_cache()


def prepare_oof(family,seed,spec):
    folder=OUT/family/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True)
    original=pd.read_parquet(linear.SOURCE);original.date=pd.to_datetime(original.date)
    days=pd.DatetimeIndex(sorted(original.date.unique()));assert len(days)==410
    fragments=[]
    for year,fold_days in ((2010,days[days<'2014-01-01']),(2014,days[days>='2014-01-01'])):
        disk_gate();batch=folder/f'encoder{year}';batch.mkdir(exist_ok=True)
        cfg=prefix_config(spec,year)
        for name in ('base_dev.yaml','config.yaml'):
            path=batch/name;text=yaml.safe_dump(cfg,sort_keys=False)
            if path.exists():assert path.read_text(encoding='utf8')==text
            else:path.write_text(text,encoding='utf8')
        run=batch/'runs'/f'research_{family}_F0_s{seed}_a1'
        state('training_oof_prefix',family=family,seed=seed,cutoff=year)
        resume=(run/'training_state.pt').exists()
        saved=torch.load(run/'training_state.pt',map_location='cpu',weights_only=True) if resume else None
        if saved is None or saved['completed_epochs']!=8 or not (run/'resources.json').exists():
            q.command('run_weekly_architecture.py','train','--root',batch,'--dev-data',q.TRAIN,
                '--cfg',batch/'config.yaml','--run',run,'--device','cuda',*(['--resume'] if resume else []))
        saved=torch.load(run/'training_state.pt',map_location='cpu',weights_only=True)
        assert saved['completed_epochs']==8 and json.loads(saved['config_json'])==cfg
        data=arrays(cfg);anchors=training_anchors(cfg,data[2],data[4])
        reserve=max(cfg['temporal_horizon'],cfg['common_training_horizon'])
        assert anchors.max()+reserve<cfg['train_end'];del data
        path=folder/f'oof_{year}.parquet';export_oof(run,cfg,fold_days,path)
        fragment=pd.read_parquet(path);assert fragment.date.ge(pd.Timestamp(f'{year}-01-01')).all();fragments.append(fragment)
    scores=pd.concat(fragments,ignore_index=True)
    frame=original.drop(columns=['score_long','score_short']).merge(scores,on=['date','symbol'],how='left',validate='one_to_one')
    assert len(frame)==237800 and frame.date.nunique()==410
    frame['score_long']=frame.encoder_score.astype(float);frame['score_short']=frame.encoder_score.astype(float)
    frame=linear.tail.attach_features(normalize(frame),linear.TRAIN_WEEKLY,linear.FEATURES)
    path=folder/'oof_source.parquet'
    if path.exists():pd.testing.assert_frame_equal(frame,pd.read_parquet(path))
    else:
        tmp=path.with_suffix('.partial.parquet');frame.to_parquet(tmp,index=False);tmp.replace(path)


def fit(family,seed,spec):
    folder=OUT/family/f'seed{seed}';train=pd.read_parquet(folder/'oof_source.parquet')
    validation,schedule,raw=source(spec,'validation')
    identity=dict(global_manifest=sha(OUT/'input_manifest.json'),parents_manifest=sha(OUT/'parents_manifest.json'),
        oof=sha(folder/'oof_source.parquet'),validation_scores=sha(spec['validation_scores']),lock=sha(spec['lock']))
    q.immutable(folder/'input_manifest.json',identity)
    if (folder/'validation_lock.json').exists():
        lock=read(folder/'validation_lock.json');assert lock['input_hashes']==identity and lock['heads_sha256']==sha(folder/'heads.pt')
        states=torch.load(folder/'heads.pt',map_location='cpu',weights_only=True);fitted={}
        for side,item in states.items():
            committed=torch.load(folder/f'{side}_training_state.pt',map_location='cpu',weights_only=True)
            assert committed['input_hashes']==identity and committed['epoch']==12 and len(committed['history'])==12
            assert committed['history'][-1]['updates']==4896
            torch.testing.assert_close(item['center'],committed['center'],rtol=0,atol=0)
            torch.testing.assert_close(item['scale'],committed['scale'],rtol=0,atol=0)
            for name,value in item['state'].items():
                torch.testing.assert_close(value,committed['best_state'][name],rtol=0,atol=0)
            net=linear.tail.model_for('linear',33);net.load_state_dict(item['state'])
            fitted[side]=(net.eval(),item['center'].numpy(),item['scale'].numpy())
        return fitted
    selected,choices,traces={},{},[]
    for side in linear.tail.SIDES:
        rows_raw=linear.tail.training_rows(train,linear.FEATURES,side)
        center,scale,rows=linear.tail.scale_rows(rows_raw);assert len(rows)==408 and len(center)==33
        torch.manual_seed(seed);model=linear.tail.model_for('linear',33)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        best,best_epoch,best_state,start,history=-np.inf,None,None,0,[]
        path=folder/f'{side}_training_state.pt'
        if path.exists():
            saved=torch.load(path,map_location='cpu',weights_only=True);assert saved['input_hashes']==identity
            np.testing.assert_array_equal(center,saved['center'].numpy());np.testing.assert_array_equal(scale,saved['scale'].numpy())
            model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng'])
            best,best_epoch,best_state,start,history=(saved[k] for k in ('best','best_epoch','best_state','epoch','history'))
        book='L20' if side=='long' else 'S10'
        for epoch in range(start+1,13):
            losses=[]
            for ix in torch.randperm(408).tolist():
                loss=linear.tail.loss_for(model,rows[ix]);assert torch.isfinite(loss)
                optimizer.zero_grad();loss.backward();optimizer.step();losses.append(float(loss.detach()))
            ordered=linear.tail.reranked(validation,linear.FEATURES,{side:(model,center,scale)},book)
            ledger=linear.tail.run_book(ordered,schedule,linear.tail.BOOKS[book],10,.0835)[0]
            sharpe=linear.tail.yearly_stats(ledger)['sharpe']
            history.append(dict(epoch=epoch,loss=float(np.mean(losses)),validation_sharpe=sharpe,weeks=408,updates=408*epoch))
            if sharpe>best:best,best_epoch,best_state=sharpe,epoch,copy.deepcopy(model.state_dict())
            temp=path.with_suffix('.tmp');torch.save(dict(input_hashes=identity,model=model.state_dict(),optimizer=optimizer.state_dict(),
                rng=torch.get_rng_state(),epoch=epoch,best=best,best_epoch=best_epoch,best_state=best_state,
                history=history,center=torch.tensor(center),scale=torch.tensor(scale)),temp);temp.replace(path)
            print('Pseries linear',family,seed,side,epoch,sharpe,flush=True)
        model.load_state_dict(best_state);selected[side]=(model.eval(),center,scale)
        choices[side]=dict(epoch=best_epoch,sharpe=best,updates=4896);traces.extend(dict(side=side,**h) for h in history)
    checkpoint={side:dict(state=m.state_dict(),center=torch.tensor(c),scale=torch.tensor(s)) for side,(m,c,s) in selected.items()}
    temp=folder/'heads.tmp';torch.save(checkpoint,temp);temp.replace(folder/'heads.pt')
    pd.DataFrame(traces).to_csv(folder/'training.csv',index=False)
    write(folder/'validation_lock.json',dict(input_hashes=identity,selections=choices,heads_sha256=sha(folder/'heads.pt'),epochs=12))
    return selected


def replay(parents,heads):
    weekly=[];reference=[]
    saved_out=linear.OUT
    linear.OUT=OUT
    try:
        for family in FAMILIES:
            for phase in ('validation','test'):
                loaded=[source(parents[family,seed],phase) for seed in SEEDS];schedule=loaded[0][1]
                for seed,(frame,other,raw) in zip(SEEDS,loaded):
                    pd.testing.assert_frame_equal(other,schedule)
                    for book,budget in linear.tail.BOOKS.items():
                        refined=linear.tail.reranked(frame,linear.FEATURES,heads[family,seed],book)
                        for fee,borrow in ((10,.0835),(30,.12)):
                            original=linear.tail.run_book(raw,schedule,budget,fee,borrow)[0]
                            for kind,data in (('direct',frame),('linear',refined)):
                                ledger=linear.tail.run_book(data,schedule,budget,fee,borrow)[0]
                                if kind=='direct':
                                    for col in ('net','gross_ret','turnover','trading_cost','borrow_cost'):
                                        np.testing.assert_allclose(ledger[col],original[col],rtol=0,atol=1e-12)
                                case=dict(phase=phase,book=book,arm=family+'_'+kind,seed=seed,ensemble=False,trade_bps=fee,borrow_annual=borrow)
                                weekly.append(ledger.assign(**case))
                                if kind=='direct':reference.append(original.assign(**case))
                for kind in ('direct','linear'):
                    fitted=[heads[family,s] if kind=='linear' else {} for s in SEEDS]
                    ordered=linear.ensemble_orders([x[0] for x in loaded],fitted,phase,family+'_'+kind)
                    for book,budget in linear.tail.BOOKS.items():
                        for fee,borrow in ((10,.0835),(30,.12)):
                            ledger=linear.tail.run_book(ordered[book],schedule,budget,fee,borrow)[0]
                            weekly.append(ledger.assign(phase=phase,book=book,arm=family+'_'+kind,seed=-1,
                                ensemble=True,trade_bps=fee,borrow_annual=borrow))
    finally:linear.OUT=saved_out
    report=OUT/'report';report.mkdir(exist_ok=True)
    merged=pd.concat(weekly,ignore_index=True);assert len(merged)==97200
    merged.to_parquet(report/'weekly.parquet',index=False)
    # Independent raw-score direct records for each single member (ensembles checked against parents below).
    refs=pd.concat(reference,ignore_index=True)
    for batch in (ROOT/'outputs/p4_muon_seeds_v1',DEPENDENCY):
        data=pd.read_parquet(batch/'report/weekly.parquet');data=data.loc[data.arm.isin(FAMILIES)&data.seed.eq(-1)].copy()
        data.arm=data.arm+'_direct';refs=pd.concat([refs,data],ignore_index=True)
    refs.to_parquet(report/'direct_reference.parquet',index=False)


def run(manifest):
    with q.exclusive(OUT/'supervisor.lock'):
        wait_dependency();q.verify(manifest);parents=parent_specs()
        files={}
        for spec in parents.values():
            q.verify_scores(spec,'validation');q.verify_scores(spec,'test')
            for name in ('validation_scores','test_scores','lock'):
                files[spec[name]]=sha(spec[name])
            for name in ('config.yaml','preprocessing.json'):files[str(Path(spec['run'])/name)]=sha(Path(spec['run'])/name)
        q.immutable(OUT/'parents_manifest.json',dict(files=files,specs=list(parents.values())))
        with q.exclusive(q.DATA/'gpu.lock',wait=True):
            for family in FAMILIES:
                for seed in SEEDS:
                    q.verify(manifest);prepare_oof(family,seed,parents[family,seed])
        q.immutable(OUT/'oof_manifest.json',{str(p):sha(p) for p in OUT.glob('*/seed*/oof*') if p.is_file()})
        heads={}
        for family in FAMILIES:
            for seed in SEEDS:
                q.verify(manifest);q.verify(read(OUT/'parents_manifest.json'))
                q.verify(dict(files=read(OUT/'oof_manifest.json')))
                state('training_linear_heads',family=family,seed=seed)
                heads[family,seed]=fit(family,seed,parents[family,seed])
        q.immutable(OUT/'all_validation_locked.json',{f'{f}/{s}':sha(OUT/f/f'seed{s}'/'validation_lock.json') for f in FAMILIES for s in SEEDS})
        q.immutable(OUT/'specs.json',list(parents.values()))
        q.verify(read(OUT/'parents_manifest.json'));q.verify(dict(files=read(OUT/'oof_manifest.json')))
        state('replaying');replay(parents,heads);q.verify(manifest)
        q.verify(read(OUT/'parents_manifest.json'));q.verify(dict(files=read(OUT/'oof_manifest.json')))
        from report_pseries_linear_seeds import publish
        publish(OUT);state('complete')


def self_check():
    linear.self_check()
    rng=np.random.default_rng(42);frame=pd.DataFrame(dict(date=pd.Timestamp('2018-01-05'),symbol=[f's{i:03}' for i in range(200)],
        score_long=rng.normal(size=200)*.03+.005,score_short=rng.normal(size=200)*.02,amount=np.arange(1,201),short_ok=True))
    from eval_weekly_architecture import pick_targets
    standardized=normalize(frame)
    for spec in linear.tail.BOOKS.values():assert pick_targets(frame,*spec)==pick_targets(standardized,*spec)
    print('self-check passed: raw-mean score standardization preserves direct selections',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args();torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if args.self_check:self_check()
        else:
            try:
                manifest=prepare()
                if args.run:run(manifest)
                else:print('prepared; no training started',flush=True)
            except Exception as error:
                if args.run:state('failed',error=repr(error))
                raise
