"""Queue aligned latent rerankers after P4; fixed heads, pools, budgets and costs."""
import argparse
import copy
from contextlib import contextmanager
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import prepare_anchor_linear_features as features
from prepare_anchor_linear_features import old,ROOT,OUT,Z
import replay_pair_tournament as tournament

SEEDS=old.SEEDS
VARIANTS={'anchor_linear':'linear','raw_anchor_linear':'linear','anchor_mlp':'mlp','anchor_judge':'judge'}
DEPENDENCY=ROOT/'outputs/p4_muon_seeds_v1'
PROTOCOL=ROOT/'docs/research_20261119_anchor_linear_seeds_protocol.md'
FEES=((10,.0835),(30,.12))
read,write,sha=old.read,old.write,old.tail.sha256


def state(status,**values):
    note=dict(status=status,pid=os.getpid(),updated_at=datetime.now(timezone.utc).isoformat(),**values)
    write(OUT/'state.json',note);print(note,flush=True)


def immutable(path,value):
    old.immutable(path,value)


def jobs():
    return [(seed,variant) for seed in SEEDS for variant in ('anchor_linear','raw_anchor_linear')]+[
        (42,'anchor_mlp'),(42,'anchor_judge')]


def columns(variant):
    return ([*old.FEATURES,*Z] if variant=='raw_anchor_linear' else Z)


def view(frame,side):
    if f'{side}_z0' not in frame:
        return frame
    matrix=frame[[f'{side}_z{i}' for i in range(128)]].to_numpy()
    return pd.concat([frame.drop(columns=Z,errors='ignore'),pd.DataFrame(matrix,index=frame.index,columns=Z)],axis=1)


def model_for(kind,dim):
    return tournament.judge_for(dim) if kind=='judge' else old.tail.model_for(kind,dim)


def ranked(frame,side,variant,fitted,exclude=(),mode='full',counts=None):
    adapted=view(frame,side)
    pool=old.tail.candidates(adapted,side,exclude)
    if VARIANTS[variant]=='judge' and side in fitted:
        chosen,count=tournament.schedule_order(pool,side,columns(variant),fitted[side],mode)
        if counts is not None:
            counts.append(dict(date=frame.date.iloc[0],side=side,**count))
    else:
        chosen=old.tail.order(pool,side,columns(variant),fitted.get(side))
    outsiders=old.eligible(frame,side,exclude)
    outsiders=outsiders.loc[~outsiders.symbol.isin(chosen.symbol)].sort_values(
        ['score_'+side,'symbol'],ascending=[side=='short',True])
    return pd.DataFrame(dict(symbol=[*chosen.symbol,*outsiders.symbol]))


def compact(frame):
    discard=[*old.FEATURES,*Z,*[f'{side}_z{i}' for side in ('long','short') for i in range(128)]]
    return frame.drop(columns=discard,errors='ignore')


def ordered_frame(frame,variant,fitted,book,mode='full',counts=None):
    pieces=[]
    for _,rows in frame.groupby('date',sort=True):
        long=ranked(rows,'long',variant,fitted,mode=mode,counts=counts)
        short=ranked(rows,'short',variant,fitted,long.symbol.head(old.tail.BOOKS[book][0]),mode,counts)
        base=compact(rows).copy();base['encoder_score']=base.score_long
        pieces.append(old.seeds.rr.encode_orders(base,long,short))
    return pd.concat(pieces,ignore_index=True)


def identity():
    previous=old.inputs_identity()
    assert previous==read(old.OUT/'input_manifest.json')
    assert read(old.OUT/'report/audit_completed.json')['status']=='pass'
    paths=[PROTOCOL,Path(__file__),ROOT/'scripts/prepare_anchor_linear_features.py',
        ROOT/'scripts/report_anchor_linear_seeds.py',old.OUT/'input_manifest.json',old.OUT/'rule_lock.json',
        old.OUT/'all_validation_locked.json',old.OUT/'report/weekly.parquet',old.OUT/'report/audit_completed.json',
        ROOT/'outputs/tail_rerank_v1/report/weekly.parquet',ROOT/'outputs/pair_tournament_v1/report/weekly.parquet',
        ROOT/'scripts/replay_pair_tournament.py']
    # Capture transitive research/model implementations while leaving running parent sources untouched.
    paths += list((ROOT/'src/quant_mvp').glob('*.py'))+list((ROOT/'scripts').glob('*.py'))
    for seed in SEEDS:
        old.bind(seed)
        vector=old.seeds.rr.vector_path('B0','train')
        paths += [vector,vector.with_suffix('.json'),old.seeds.prep.OUT/'anchor_keys.csv']
        folder=old.OUT/f'seed{seed}'
        paths += [folder/name for name in ('oof_source.parquet','input_manifest.json','validation_lock.json','heads.pt')]
    previous.update({str(path):sha(path) for path in sorted(set(paths))})
    return dict(files=previous,dependency=str(DEPENDENCY),jobs=[dict(seed=s,variant=v) for s,v in jobs()],
        budget=dict(epochs=12,training_weeks=408,updates_per_head=4896,heads=24,total_updates=117504))


def verify(manifest):
    for name,digest in manifest['files'].items():
        assert sha(Path(name))==digest,name


@contextmanager
def exclusive(path,wait=False):
    token=dict(pid=os.getpid(),task=OUT.name,started_at=datetime.now(timezone.utc).isoformat())
    while True:
        try:
            with path.open('x',encoding='utf8') as handle:json.dump(token,handle)
            break
        except FileExistsError:
            if not wait:raise RuntimeError(f'Existing supervisor lock needs inspection: {path}')
            state('waiting_gpu',owner=path.read_text(encoding='utf8'));time.sleep(30)
    try:
        yield
    finally:
        if path.exists() and read(path)==token:path.unlink()


def wait_dependency():
    while True:
        note=read(DEPENDENCY/'state.json')
        if note['status'] in ('failed','halted','dependency_failed','complete_with_failures'):
            raise RuntimeError(f'dependency failed: {note}')
        if note['status']=='complete':
            complete=read(DEPENDENCY/'report/complete.json')
            assert complete['status']=='complete'
            for name,digest in complete['evidence'].items():assert sha(Path(name))==digest,name
            return
        state('waiting_dependency',dependency=note);time.sleep(30)


def fit(seed,variant):
    folder=OUT/f'seed{seed}'/variant
    folder.mkdir(parents=True,exist_ok=True)
    train=features.training_source(seed)
    validation,schedule=features.source(seed,'validation')
    identity=dict(seed=seed,variant=variant,global_manifest=sha(OUT/'input_manifest.json'),
        validation_features_sha256=sha(features.representation_path(seed,'validation')),
        validation_meta_sha256=sha(features.representation_path(seed,'validation').with_suffix('.json')),
        oof_source_sha256=sha(old.OUT/f'seed{seed}/oof_source.parquet'))
    immutable(folder/'input_manifest.json',identity)
    dim=len(columns(variant))+3;kind=VARIANTS[variant]
    if (folder/'validation_lock.json').exists():
        lock=read(folder/'validation_lock.json')
        assert lock['input_hashes']==identity and lock['heads_sha256']==sha(folder/'heads.pt')
        states=torch.load(folder/'heads.pt',map_location='cpu',weights_only=True)
        fitted={}
        for side,item in states.items():
            net=model_for(kind,dim);net.load_state_dict(item['state'])
            fitted[side]=(net.eval(),item['center'].numpy(),item['scale'].numpy())
        for side in old.tail.SIDES:
            checkpoint=torch.load(folder/f'{side}_training_state.pt',map_location='cpu',weights_only=True)
            assert checkpoint['epoch']==12 and len(checkpoint['history'])==12 and checkpoint['input_hashes']==identity
        return fitted
    selected,choices,traces={},{},[]
    for side in old.tail.SIDES:
        raw=old.tail.training_rows(train,columns(variant),side)
        center,scale,rows=old.tail.scale_rows(raw)
        assert len(rows)==408 and len(center)==dim
        torch.manual_seed(seed);model=model_for(kind,dim)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        # Match original same-kind 33-input initialization's RNG before drawing date permutations.
        torch.manual_seed(seed);reference=model_for(kind,33);del reference
        best,best_epoch,best_state,start,history=-np.inf,None,None,0,[]
        path=folder/f'{side}_training_state.pt'
        if path.exists():
            saved=torch.load(path,map_location='cpu',weights_only=True)
            assert saved['input_hashes']==identity
            np.testing.assert_array_equal(center,saved['center'].numpy())
            np.testing.assert_array_equal(scale,saved['scale'].numpy())
            model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['rng'])
            best,best_epoch,best_state,start,history=(saved[k] for k in ('best','best_epoch','best_state','epoch','history'))
        book='L20' if side=='long' else 'S10'
        for epoch in range(start+1,13):
            model.train();losses=[]
            for ix in torch.randperm(len(rows)).tolist():
                loss=tournament.judge_loss(model,rows[ix]) if kind=='judge' else old.tail.loss_for(model,rows[ix])
                assert torch.isfinite(loss)
                optimizer.zero_grad();loss.backward();optimizer.step();losses.append(float(loss.detach()))
            model.eval()
            ordered=ordered_frame(validation,variant,{side:(model,center,scale)},book)
            ledger=old.tail.run_book(ordered,schedule,old.tail.BOOKS[book],10,.0835)[0]
            sharpe=old.tail.yearly_stats(ledger)['sharpe']
            history.append(dict(seed=seed,variant=variant,side=side,epoch=epoch,train_weeks=len(rows),
                updates=len(rows)*epoch,loss=float(np.mean(losses)),validation_sharpe=sharpe))
            if sharpe>best:best,best_epoch,best_state=sharpe,epoch,copy.deepcopy(model.state_dict())
            temporary=path.with_suffix('.tmp')
            torch.save(dict(input_hashes=identity,model=model.state_dict(),optimizer=optimizer.state_dict(),
                rng=torch.get_rng_state(),epoch=epoch,best=best,best_epoch=best_epoch,best_state=best_state,
                history=history,center=torch.tensor(center),scale=torch.tensor(scale)),temporary);temporary.replace(path)
            pd.DataFrame(history).to_csv(folder/f'{side}_training.csv',index=False)
            print('anchor rerank training',seed,variant,side,epoch,sharpe,flush=True)
        model.load_state_dict(best_state)
        selected[side]=model.eval(),center,scale
        choices[side]=dict(epoch=best_epoch,validation_sharpe=best,train_weeks=408,updates=4896)
        traces.extend(history)
    checkpoint={side:dict(state=model.state_dict(),center=torch.tensor(center),scale=torch.tensor(scale))
                for side,(model,center,scale) in selected.items()}
    temporary=folder/'heads.tmp';torch.save(checkpoint,temporary);temporary.replace(folder/'heads.pt')
    pd.DataFrame(traces).to_csv(folder/'training.csv',index=False)
    write(folder/'validation_lock.json',dict(seed=seed,variant=variant,selections=choices,input_hashes=identity,
        heads_sha256=sha(folder/'heads.pt'),epochs=12,dimension=dim,kind=kind,rho=.5 if kind=='judge' else .25))
    return selected


def ensemble(frames,fitted,variant,phase):
    groups=[dict(tuple(frame.groupby('date',sort=True))) for frame in frames]
    output={book:[] for book in old.tail.BOOKS};evidence=[]
    for day in sorted(groups[0]):
        rows=[group[day] for group in groups]
        for other in rows[1:]:
            pd.testing.assert_frame_equal(rows[0][['date','symbol','amount','short_ok']].reset_index(drop=True),
                other[['date','symbol','amount','short_ok']].reset_index(drop=True))
        long=old.ranks.rank_mean([ranked(row,'long',variant,head) for row,head in zip(rows,fitted)])
        evidence.append(long.assign(date=day,side='long',long_n=0))
        short={}
        for n in (0,20):
            short[n]=old.ranks.rank_mean([ranked(row,'short',variant,head,long.symbol.head(n))
                for row,head in zip(rows,fitted)])
            assert not set(short[n].symbol)&set(long.symbol.head(n))
            evidence.append(short[n].assign(date=day,side='short',long_n=n))
        base=compact(rows[0]).copy();base['encoder_score']=base.score_long
        for book,spec in old.tail.BOOKS.items():
            output[book].append(old.seeds.rr.encode_orders(base,long,short[20 if spec[0] else 0]))
    folder=OUT/'orders'/phase/variant;folder.mkdir(parents=True,exist_ok=True)
    pd.concat(evidence,ignore_index=True).to_parquet(folder/'ranks.parquet',index=False)
    return {book:pd.concat(pieces,ignore_index=True) for book,pieces in output.items()}


def replay(heads):
    weekly=[pd.read_parquet(old.OUT/'report/weekly.parquet')]
    for phase in ('validation','test'):
        loaded=[features.source(seed,phase) for seed in SEEDS]
        schedule=loaded[0][1]
        for _,other in loaded:pd.testing.assert_frame_equal(schedule,other)
        for variant in ('anchor_linear','raw_anchor_linear','anchor_mlp','anchor_judge'):
            seeds=SEEDS if VARIANTS[variant]=='linear' else (42,)
            modes=('full','swiss6','elimination') if VARIANTS[variant]=='judge' else ('full',)
            for seed in seeds:
                frame=loaded[SEEDS.index(seed)][0]
                for mode in modes:
                    arm='B0_anchor_'+mode if VARIANTS[variant]=='judge' else 'B0_'+variant
                    for book,spec in old.tail.BOOKS.items():
                        counts=[]
                        ordered=ordered_frame(frame,variant,heads[seed,variant],book,mode,counts)
                        for fee,borrow in FEES:
                            ledger=old.tail.run_book(ordered,schedule,spec,fee,borrow)[0]
                            weekly.append(ledger.assign(phase=phase,book=book,arm=arm,seed=seed,ensemble=False,
                                trade_bps=fee,borrow_annual=borrow))
                        path=OUT/'orders'/phase/f'seed{seed}'/arm
                        path.mkdir(parents=True,exist_ok=True)
                        if counts:pd.DataFrame(counts).to_csv(path/f'{book}_counts.csv',index=False)
                        # Retain complete symbol orders without copying hundreds of latent columns into outputs.
                        ordered[['date','symbol','score_long','score_short']].to_parquet(path/f'{book}_ranks.parquet',index=False)
            if VARIANTS[variant]=='linear':
                ordered=ensemble([x[0] for x in loaded],[heads[seed,variant] for seed in SEEDS],variant,phase)
                for book,spec in old.tail.BOOKS.items():
                    for fee,borrow in FEES:
                        ledger=old.tail.run_book(ordered[book],schedule,spec,fee,borrow)[0]
                        weekly.append(ledger.assign(phase=phase,book=book,arm='B0_'+variant,seed=-1,ensemble=True,
                            trade_bps=fee,borrow_annual=borrow))
            print('replayed',phase,variant,flush=True)
    report=OUT/'report';report.mkdir(exist_ok=True)
    merged=pd.concat(weekly,ignore_index=True)
    assert len(merged)==75600 and not merged.duplicated(['phase','book','arm','seed','trade_bps','date']).any()
    merged.to_parquet(report/'weekly.parquet',index=False)
    legacy=[]
    for path,mapping in [(ROOT/'outputs/tail_rerank_v1/report/weekly.parquet',{'mlp':'B0_legacy_mlp'}),
                         (ROOT/'outputs/pair_tournament_v1/report/weekly.parquet',
                          {m:'B0_legacy_'+m for m in ('full','swiss6','elimination')})]:
        data=pd.read_parquet(path);data=data.loc[data.arm.isin(mapping)].copy();data.arm=data.arm.map(mapping)
        legacy.append(data.assign(seed=42,ensemble=False))
    pd.concat(legacy,ignore_index=True).to_parquet(report/'legacy_weekly.parquet',index=False)


def run(manifest):
    with exclusive(OUT/'supervisor.lock'):
        wait_dependency();verify(manifest)
        with exclusive(ROOT/'outputs/dataset_v2/gpu.lock',wait=True):
            assert torch.cuda.is_available()
            for seed in SEEDS:
                verify(manifest);state('exporting_validation',seed=seed)
                features.export(seed,'validation',torch.device('cuda'))
        heads={}
        for seed,variant in jobs():
            verify(manifest);state('training_heads',seed=seed,variant=variant)
            heads[seed,variant]=fit(seed,variant)
        immutable(OUT/'all_validation_locked.json',{f'{s}/{v}':sha(OUT/f'seed{s}'/v/'validation_lock.json') for s,v in jobs()})
        immutable(OUT/'specs.json',[dict(seed=s,variant=v,kind=VARIANTS[v],dimension=len(columns(v))+3,
            folder=str(OUT/f'seed{s}'/v),lock=str(OUT/f'seed{s}'/v/'validation_lock.json')) for s,v in jobs()])
        with exclusive(ROOT/'outputs/dataset_v2/gpu.lock',wait=True):
            for seed in SEEDS:
                verify(manifest);state('exporting_history',seed=seed)
                features.export(seed,'test',torch.device('cuda'))
        representation={str(p):sha(p) for p in OUT.glob('seed*/features/*') if p.is_file()}
        immutable(OUT/'representation_manifest.json',representation)
        verify(manifest);state('replaying');replay(heads)
        verify(manifest);state('reporting')
        from report_anchor_linear_seeds import publish
        publish(OUT);verify(manifest);state('complete')


def self_check():
    old.self_check();tournament.self_check()
    rng=np.random.default_rng(42)
    frame=pd.DataFrame(dict(date=pd.Timestamp('2017-01-06'),symbol=[f's{i:03}' for i in range(200)],
        score_long=rng.normal(size=200),score_short=rng.normal(size=200),amount=np.arange(1,201),short_ok=True))
    frame=pd.concat([frame,pd.DataFrame(rng.normal(size=(200,30)),columns=old.FEATURES),
        pd.DataFrame(rng.normal(size=(200,256)),columns=[f'{side}_z{i}' for side in ('long','short') for i in range(128)])],axis=1)
    for variant,kind in VARIANTS.items():
        model=model_for(kind,len(columns(variant))+3)
        fitted={s:(model,np.zeros(len(columns(variant))+3),np.ones(len(columns(variant))+3)) for s in ('long','short')}
        for side in ('long','short'):
            assert list(ranked(frame,side,variant,fitted).symbol)==list(old.full_order(frame,side,{}).symbol)
        for book,spec in old.tail.BOOKS.items():
            actual=ordered_frame(frame,variant,fitted,book)
            from eval_weekly_architecture import pick_targets
            assert pick_targets(actual,*spec)==pick_targets(frame,*spec)
        if kind!='judge':
            pool=old.tail.candidates(view(frame,'long'),'long')
            x,b,_=old.tail.inputs(pool,'long',columns(variant))
            raw=dict(x=torch.tensor(x,dtype=torch.float32),b=torch.tensor(b,dtype=torch.float32),
                i=torch.tensor([0,1]),j=torch.tensor([3,4]),y=torch.ones(2),weight=torch.ones(2))
            loss=old.tail.loss_for(model,raw);loss.backward();assert torch.isfinite(loss)
    with __import__('tempfile').TemporaryDirectory() as temporary:
        lock=Path(temporary)/'supervisor.lock'
        with exclusive(lock):
            try:
                with exclusive(lock):pass
            except RuntimeError:pass
            else:raise AssertionError('duplicate supervisor accepted')
        assert not lock.exists()
    print('self-check passed: 131/161 inputs, original candidates, per-leg views, zero residual books, gradients, locks',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args();torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if args.self_check:
            self_check()
        else:
            OUT.mkdir(parents=True,exist_ok=True)
            try:
                manifest=identity();immutable(OUT/'input_manifest.json',manifest)
                immutable(OUT/'rule_lock.json',dict(seeds=list(SEEDS),variants=VARIANTS,epochs=12,
                    dimensions={v:len(columns(v))+3 for v in VARIANTS},dependency=str(DEPENDENCY),
                    representation='own-checkpoint cosine to fixed128 historical anchors, mean by locked leg',
                    candidate_pools=[100,50],holdings=[20,10],fees=[list(fee) for fee in FEES]))
                if args.run:run(manifest)
                else:print('prepared and frozen; no GPU use',flush=True)
            except Exception as error:
                if args.run:state('failed',error=repr(error))
                raise
