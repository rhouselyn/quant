"""Persistent fixed B0/P4 optimizer/activation queue; default invocation never trains."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/optimizer_activation_v1'
FROZEN = OUT/'frozen_source'
STANDARD = ROOT/'outputs/dataset_v2/standard_v1'
TAPE = ROOT/'outputs/dataset_v2/replay_inputs_full/raw_open.parquet'
DEPENDENCY = ROOT/'outputs/p4_global_pair_v1/report/complete.json'
GPU_LOCK = ROOT/'outputs/dataset_v2/gpu.lock'
STATE = OUT/'queue/state.json'
CATALOG = ROOT/'outputs/finance_faithful_v1/catalog.json'
VARIANTS = {'MUON': ('muon','gelu'), 'SILU': ('adamw','silu'),
            'SQRELU': ('adamw','squared_relu'), 'MUON_SILU': ('muon','silu'),
            'MUON_SQRELU': ('muon','squared_relu')}
ARMS = {f'{parent}_{name}': (parent,opt,act) for parent in ('B0','P4')
        for name,(opt,act) in VARIANTS.items()}


class GlobalGateError(RuntimeError):
    pass


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')
    temp.replace(path)


def update(state, status=None):
    if status:state['status']=status
    state['updated_at']=datetime.now(timezone.utc).isoformat()
    write(STATE,state)


def parents():
    return {r['arm']:r for r in read(CATALOG)['members'] if r['arm'] in ('B0','P4')}


def env():
    result=os.environ.copy()
    result['PYTHONPATH']=os.pathsep.join([str(FROZEN/'src'),str(FROZEN/'scripts')])
    return result


def verify_frozen():
    for relative,digest in read(OUT/'frozen_manifest.json')['frozen_files'].items():
        if not (FROZEN/relative).exists() or sha(FROZEN/relative)!=digest:
            raise GlobalGateError(f'frozen source changed: {relative}')


def verify_inputs():
    verify_frozen()
    for path,digest in read(OUT/'input_manifest.json').items():
        if not Path(path).exists() or sha(path)!=digest:
            raise GlobalGateError(f'input/source changed: {path}')


def config_for(parent,opt,act):
    cfg=yaml.safe_load((Path(parents()[parent]['run'])/'config.yaml').read_text(encoding='utf-8'))
    assert cfg['epochs']==8 and cfg['seed']==42 and cfg['learning_rate']==.0008
    assert not cfg.get('random_pair_weight',0.) and not cfg.get('within_group_pair_weight',0.)
    return dict(cfg,optimizer=opt,temporal_ffn_activation=act)


def prepare():
    subprocess.run([sys.executable,str(ROOT/'scripts/prepare_optimizer_activation.py')],check=True,cwd=ROOT)
    verify_frozen()
    for arm,(parent,opt,act) in ARMS.items():
        path=OUT/'configs'/f'{arm}.yaml';path.parent.mkdir(parents=True,exist_ok=True)
        cfg=config_for(parent,opt,act)
        if path.exists():assert yaml.safe_load(path.read_text(encoding='utf-8'))==cfg
        else:path.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
    paths=[Path(__file__),ROOT/'scripts/prepare_optimizer_activation.py',OUT/'frozen_manifest.json',CATALOG]
    for record in parents().values():
        run=Path(record['run']);cfg=yaml.safe_load((run/'config.yaml').read_text(encoding='utf-8'))
        paths += [run/'config.yaml',run/'preprocessing.json',Path(cfg['snapshot_manifest'])]
        paths += [Path(record[k]) for k in ('lock','validation_scores','test_scores')]
        paths += [Path(cfg[k]) for k in ('cache_path','labels_path','universe_path','market_path')]
    paths += [STANDARD/'snapshots'/phase/name for phase in ('validation','history')
              for name in ('manifest.json','weekly.parquet','labels.parquet','universe.csv','market_features.csv','sessions.parquet')]
    paths += [TAPE,TAPE.with_name('eligibility.parquet'),ROOT/'outputs/group_fox_v1/report/weekly.parquet']+list((OUT/'configs').glob('*.yaml'))
    paths += [OUT/'tmp_cuda_selfcheck.py',OUT/'tmp_selfcheck.py',OUT/'cpu_selfcheck.json',
              ROOT/'tests/test_financial_return.py',ROOT/'tests/test_training_resume.py']
    identity={str(p):sha(p) for p in sorted(set(paths))}
    if (OUT/'input_manifest.json').exists():
        if read(OUT/'input_manifest.json')!=identity:raise GlobalGateError('prepared input identity changed')
    else:write(OUT/'input_manifest.json',identity)
    if not STATE.exists():
        update(dict(dependency=str(DEPENDENCY),matrix={k:list(v) for k,v in ARMS.items()},
                    arms={a:dict(status='planned') for a in ARMS},pid=None),'planned')
    else:assert set(read(STATE)['arms'])==set(ARMS)
    print('prepared: ten fixed arms; no training started',flush=True)


def command(arm,script,*args):
    log=OUT/'logs'/f'{arm}.log';log.parent.mkdir(exist_ok=True)
    with log.open('a',encoding='utf-8') as handle:
        resource=OUT/'resources'/arm/(script+'.json');resource.parent.mkdir(parents=True,exist_ok=True)
        code="""import sys,runpy,time,json
from pathlib import Path
started=time.monotonic();sys.argv=sys.argv[1:]
try:runpy.run_path(sys.argv[0],run_name='__main__')
finally:
 import torch
 Path(RESOURCE).write_text(json.dumps(dict(wall_seconds=time.monotonic()-started,
  peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/1024**2 if torch.cuda.is_available() else 0,
  peak_cuda_reserved_mib=torch.cuda.max_memory_reserved()/1024**2 if torch.cuda.is_available() else 0)),encoding='utf-8')
""".replace('RESOURCE',repr(str(resource)))
        argv=[sys.executable,'-u','-c',code,str(FROZEN/'scripts'/script),*map(str,args)]
        handle.write('\n'+json.dumps(argv)+'\n');handle.flush()
        subprocess.run(argv,cwd=ROOT,env=env(),stdout=handle,stderr=subprocess.STDOUT,check=True)


def train_score(arm):
    run=OUT/'runs'/f'research_{arm}_F0_s42_a1'
    cfgpath=OUT/'configs'/f'{arm}.yaml';cfg=yaml.safe_load(cfgpath.read_text(encoding='utf-8'))
    development=Path(cfg['cache_path']).parent
    if not (run/'epoch_8.pt').exists():
        args=['train','--root',OUT,'--dev-data',development,'--cfg',cfgpath,'--run',run,'--device','cuda']
        if (run/'training_state.pt').exists():args.append('--resume')
        command(arm,'run_weekly_architecture.py',*args)
    assert yaml.safe_load((run/'config.yaml').read_text(encoding='utf-8'))==cfg
    for epoch in range(1,9):assert (run/f'epoch_{epoch}.pt').exists()
    scores=OUT/'scores'/arm;scores.mkdir(parents=True,exist_ok=True)
    validation=scores/'validation.parquet';selection=OUT/'selections'/arm
    lock=selection/'lock.json';test=scores/'test.parquet'
    val=STANDARD/'snapshots/validation';hist=STANDARD/'snapshots/history'
    if not validation.exists():
        command(arm,'score_dataset_standard.py','validation','--run',run,'--snapshot',val,'--out',validation,'--device','cuda')
    if not lock.exists():
        command(arm,'evaluate_dataset_three_year.py','select','--run',run,'--scores',validation,
                '--snapshot',val,'--out',selection,'--tape',TAPE,'--eligibility',TAPE.with_name('eligibility.parquet'))
    assert read(lock)['validation_weeks']==153
    if not test.exists():
        command(arm,'score_dataset_standard.py','test','--run',run,'--snapshot',hist,'--lock',lock,'--out',test,'--device','cuda')
    return dict(run=str(run),validation_scores=str(validation),lock=str(lock),test_scores=str(test),
                resources=str(OUT/'resources'/arm),routing=str(OUT/'routing'/f'{arm}.json'))


def save_routing():
    code="""import sys,json,yaml,torch,pandas as pd
from pathlib import Path
sys.path[:0]=[str(Path(ROOT_VALUE)/'outputs/optimizer_activation_v1/frozen_source/src')]
from quant_mvp.financial_return import build_model
from quant_mvp.overnight_variants import muon_parameter_names
root=Path(ROOT_VALUE)
out=root/'outputs/optimizer_activation_v1'
catalog=json.loads((root/'outputs/finance_faithful_v1/catalog.json').read_text())['members']
for file in (out/'configs').glob('*.yaml'):
 cfg=yaml.safe_load(file.read_text());parent=file.stem.split('_')[0]
 record=next(r for r in catalog if r['arm']==parent)
 pre=json.loads((Path(record['run'])/'preprocessing.json').read_text())
 ids=pd.read_csv(cfg['universe_path']).industry_id.to_numpy()
 torch.manual_seed(42);model=build_model(cfg,ids,pre)
 names=set(muon_parameter_names(model)) if cfg['optimizer']=='muon' else set()
 rows=[dict(name=n,shape=list(p.shape),numel=p.numel(),route='muon' if n in names else 'adamw') for n,p in model.named_parameters()]
 assert sum(r['route']=='muon' for r in rows)==len(names)
 assert not names or all('blocks.' in n and n.endswith('.weight') for n in names)
 value=dict(parameters=rows,counts={route:dict(tensors=sum(r['route']==route for r in rows),elements=sum(r['numel'] for r in rows if r['route']==route)) for route in ('muon','adamw')})
 path=out/'routing'/(file.stem+'.json');path.parent.mkdir(exist_ok=True)
 path.write_text(json.dumps(value,indent=2),encoding='utf-8')
""".replace('ROOT_VALUE',repr(str(ROOT)))
    subprocess.run([sys.executable,'-c',code],cwd=ROOT,env=env(),check=True)


def report_arm(arm,record):
    import numpy as np
    import pandas as pd
    sys.path[:0]=[str(FROZEN/'scripts'),str(FROZEN/'src')]
    visibility=os.environ.get('CUDA_VISIBLE_DEVICES')
    from replay_tail_rerank import BOOKS, phase_proxy, snapshot, score_pair, run_book, yearly_stats, paired
    if visibility is None:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    else:os.environ['CUDA_VISIBLE_DEVICES']=visibility
    from eval_weekly_architecture import fuse_epochs
    from quant_mvp.financial_scoring import fuse_probability_epochs,probability_diagnostics
    from quant_mvp import hierarchy_engine
    assert Path(hierarchy_engine.__file__).resolve().is_relative_to(FROZEN.resolve())
    parent=ARMS[arm][0];control=parents()[parent]
    archive=pd.read_parquet(ROOT/'outputs/group_fox_v1/report/weekly.parquet')
    archive['date']=pd.to_datetime(archive.date)
    stats=[];years=[];weeks=[];pairs=[];diagnostics=[]
    for phase,directory,nweeks in [('validation','validation',153),('test','history',297)]:
        directory=STANDARD/'snapshots'/directory
        frame,schedule,_=phase_proxy(directory,snapshot(directory),TAPE,TAPE.with_name('eligibility.parquet'),phase=phase)
        frame['date']=pd.to_datetime(frame.date);schedule['date']=pd.to_datetime(schedule.date)
        assert len(schedule)==nweeks
        sources={}
        for label,spec in [(parent,control),(arm,record)]:
            lock=read(spec['lock']);assert lock['validation_weeks']==153
            scores=pd.read_parquet(spec['validation_scores' if phase=='validation' else 'test_scores'])
            scores['date']=pd.to_datetime(scores['date'])
            fused={side:(fuse_probability_epochs(scores,lock[side+'_epochs'],label) if parent=='P4'
                         else fuse_epochs(scores,lock[side+'_epochs'])) for side in ('long','short')}
            sources[label]=score_pair(frame,fused['long'],fused['short'],schedule)
            if parent=='P4':
                labels=frame[['date','symbol']].assign(realized_return=np.log1p(frame.long_r))
                for side,forecast in fused.items():
                    _,daily=probability_diagnostics(forecast,labels)
                    diagnostics.append(dict(phase=phase,arm=label,leg=side,nll=daily.nll.mean(),
                        rmse=float(np.sqrt(daily.squared_error.mean())),rank_ic=daily.rank_ic.mean(),coverage90=daily.coverage90.mean()))
        for book,spec in BOOKS.items():
            for fee,borrow in [(10,.0835),(30,.12)]:
                books={label:run_book(source,schedule,spec,fee,borrow)[0] for label,source in sources.items()}
                expected=archive.loc[archive.phase.eq(phase)&archive.book.eq(book)&archive.trade_bps.eq(fee)
                    &archive.borrow_annual.eq(borrow)&archive.portfolio.eq(control['id'])
                    &archive.missing_penalty.eq(0)&archive.coverage_scope.eq('full_calendar')].sort_values('date')
                try:
                    np.testing.assert_array_equal(expected.date,books[parent].date)
                    np.testing.assert_allclose(expected.net,books[parent].net,rtol=0,atol=1e-12)
                except AssertionError as exc:
                    raise GlobalGateError(f'parent archived replay parity failed: {parent}/{phase}/{book}/{fee}') from exc
                for label,ledger in books.items():
                    ledger['date']=pd.to_datetime(ledger.date)
                    np.testing.assert_array_equal(ledger.date,schedule.date)
                    assert len(ledger)==nweeks and np.isfinite(ledger.net).all()
                    np.testing.assert_allclose(ledger.net,ledger.gross_ret-ledger.trading_cost-ledger.borrow_cost,atol=1e-12)
                    case=dict(phase=phase,book=book,arm=label,trade_bps=fee,borrow_annual=borrow,parent=parent)
                    stats.append(dict(**case,**yearly_stats(ledger)));weeks.append(ledger.assign(**case))
                    for year,g in ledger.groupby(ledger.date.dt.year):
                        years.append(dict(**case,year=int(year),partial_year=year==2026,**yearly_stats(g)))
                pairs.append(dict(phase=phase,book=book,arm=arm,control=parent,trade_bps=fee,
                                  **paired(books[arm].net.to_numpy(),books[parent].net.to_numpy())))
    target=OUT/'arm_reports'/arm;target.mkdir(parents=True,exist_ok=True)
    for name,rows in [('metrics',stats),('yearly',years),('paired',pairs),('probability_summary',diagnostics)]:
        pd.DataFrame(rows).to_csv(target/(name+'.csv'),index=False)
    pd.concat(weeks,ignore_index=True).to_parquet(target/'weekly.parquet',index=False)
    write(target/'complete.json',dict(status='complete',artifacts={p.name:sha(p) for p in target.glob('*.csv')},
          selection_sha256=sha(record['lock']),checkpoint_sha256=sha(Path(record['run'])/'epoch_8.pt')))


def aggregate(state,final=False):
    import pandas as pd
    report=OUT/'report';report.mkdir(exist_ok=True)
    resources=[]
    for arm in state['arms']:
        for path in (OUT/'resources'/arm).glob('*.json'):
            resources.append(dict(arm=arm,stage=path.stem,**read(path)))
    if resources:pd.DataFrame(resources).to_csv(report/'resources.csv',index=False)
    for name in ('metrics','yearly','paired','probability_summary'):
        frames=[]
        for arm,info in state['arms'].items():
            path=OUT/'arm_reports'/arm/(name+'.csv')
            if info['status']=='complete' and path.exists() and path.stat().st_size>2:
                frames.append(pd.read_csv(path))
        if frames:pd.concat(frames,ignore_index=True).drop_duplicates().to_csv(report/(name+'.csv'),index=False)
    done=[a for a,v in state['arms'].items() if v['status']=='complete']
    failed={a:v.get('error','') for a,v in state['arms'].items() if v['status']=='failed'}
    lines=['# 优化器与激活首轮结果','',f'2026-11-18 Asia/Shanghai；状态：{state["status"]}。',
        '协议：[执行协议](research_20261118_optimizer_activation_protocol.md)。',
        f'完成 {len(done)}/10 新臂；固定B0/P4两父，8轮seed42、lr=.0008；Muon RMS匹配；未按历史更改矩阵。',
        '验证153周逐腿选best±1三轮，先锁后历史297周；10/30bp交易费，年借券8.35%/12%；L20/S10/LS50资本口径沿父模型。','']
    for name,title in [('metrics','全期'),('yearly','逐年')]:
        path=report/(name+'.csv')
        if path.exists():
            data=pd.read_csv(path);cols=[c for c in ['phase','arm','book','trade_bps','year','cumulative','ann','cagr','sharpe','max_drawdown','mean_turnover'] if c in data]
            lines += ['## '+title,'','| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']
            lines += ['| '+' | '.join(f'{v:.6g}' if isinstance(v,float) else str(v) for v in row)+' |' for row in data[cols].itertuples(index=False,name=None)]
            lines.append('')
    lines += ['收益、回撤和换手均为小数（0.1=10%），Sharpe无单位；cumulative为本期累计收益，ann为52周年化，cagr按实际持有天数年化。','',
        '## 失败及未完成','',json.dumps(failed,ensure_ascii=False),state.get('error',''),'当前臂状态：'+json.dumps({a:v['status'] for a,v in state['arms'].items()},ensure_ascii=False),'',
        '## 限制','', '这是固定配方探索，未对优化器分别调优；历史已读，不能作为独立确认。单seed不是独立市场复制，配对8周块区间见paired.csv；P4概率诊断见probability_summary.csv。',
        '继承固定幸存池、回溯行业、供应商复权、缺失估值及借券/成交代理限制，2026非全年；未部署。各臂独立选轮比较训练加选择系统，不能称固定阶段纯机制效应。',
        '仅本机、未异地备份。完整机器表、选轮锁、配置、源码及输入hash在outputs/optimizer_activation_v1。']
    (ROOT/'docs/research_20261118_optimizer_activation_results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if final:write(report/'complete.json',dict(status='complete' if not failed else 'complete_with_failures',completed=done,
        failed=failed,input_manifest_sha256=sha(OUT/'input_manifest.json'),selections={a:sha(OUT/'selections'/a/'lock.json') for a in done}))


def dependency_ready():
    if DEPENDENCY.exists():
        status=read(DEPENDENCY).get('status')
        if status!='complete':raise GlobalGateError(f'dependency report status: {status}')
        return True
    upstream=DEPENDENCY.parents[1]/'queue/state.json'
    if upstream.exists() and read(upstream).get('status') in ('failed','halted','dependency_failed'):
        raise GlobalGateError('P4 global dependency failed')
    return False


def run(supervise=False):
    state=read(STATE)
    if (OUT/'report/complete.json').exists():return
    token=dict(pid=os.getpid(),task='optimizer_activation_v1')
    supervisor=OUT/'queue/supervisor.lock'
    with supervisor.open('x',encoding='utf-8') as handle:json.dump(token,handle)
    try:
        state['pid']=os.getpid();update(state,'waiting')
        while True:
            try:ready=dependency_ready()
            except GlobalGateError:
                update(state,'dependency_failed');raise
            if ready and not GPU_LOCK.exists():break
            if not supervise:raise RuntimeError('dependency incomplete or GPU locked; use --supervise to wait')
            time.sleep(20)
        for arm in ARMS:
            if state['arms'][arm]['status'] in ('complete','failed'):continue
            verify_inputs()
            while True:
                try:
                    with GPU_LOCK.open('x',encoding='utf-8') as handle:json.dump(token,handle)
                    break
                except FileExistsError:
                    if not supervise:raise
                    update(state,'waiting_gpu');time.sleep(20)
            try:
                if not (OUT/'cuda_gate.json').exists():
                    gate_log=OUT/'logs/cuda_gate.log';gate_log.parent.mkdir(exist_ok=True)
                    with gate_log.open('a',encoding='utf-8') as handle:
                        try:
                            subprocess.run([sys.executable,'-u',str(OUT/'tmp_cuda_selfcheck.py')],cwd=ROOT,
                                           env=env(),stdout=handle,stderr=subprocess.STDOUT,check=True)
                        except subprocess.CalledProcessError as exc:
                            raise GlobalGateError('CUDA smoke gate failed; see logs/cuda_gate.log') from exc
                    write(OUT/'cuda_gate.json',dict(status='passed',selfcheck_sha256=sha(OUT/'tmp_cuda_selfcheck.py'),
                          frozen_manifest_sha256=sha(OUT/'frozen_manifest.json'),input_manifest_sha256=sha(OUT/'input_manifest.json')))
                gate=read(OUT/'cuda_gate.json')
                if (gate.get('status')!='passed' or gate.get('frozen_manifest_sha256')!=sha(OUT/'frozen_manifest.json')
                        or gate.get('input_manifest_sha256')!=sha(OUT/'input_manifest.json')):
                    raise GlobalGateError('CUDA gate identity differs from current batch')
                state['arms'][arm]=dict(status='running',started_at=datetime.now(timezone.utc).isoformat())
                state['current_arm']=arm;update(state,'running')
                try:record=train_score(arm)
                except subprocess.CalledProcessError as exc:
                    tail=(OUT/'logs'/f'{arm}.log').read_text(encoding='utf-8')[-14000:]
                    if any(s in tail.lower() for s in ('snapshot manifest','snapshot mismatch','data hash','label contract','maturity','source identity')):
                        raise GlobalGateError(f'possible corrupt/global data gate in {arm}: {exc}') from exc
                    raise
            except GlobalGateError:
                raise
            except Exception as exc:
                state['arms'][arm]=dict(status='failed',error=repr(exc),traceback=traceback.format_exc())
                update(state);aggregate(state)
                continue
            finally:
                if GPU_LOCK.exists() and read(GPU_LOCK)==token:GPU_LOCK.unlink()
            try:
                report_arm(arm,record)
                state['arms'][arm]=dict(status='complete',**record)
            except GlobalGateError:
                raise
            except Exception as exc:
                state['arms'][arm]=dict(status='failed',error=repr(exc),traceback=traceback.format_exc(),**record)
            update(state);aggregate(state)
        update(state,'complete' if all(v['status']=='complete' for v in state['arms'].values()) else 'complete_with_failures')
        aggregate(state,final=True)
    except GlobalGateError as exc:
        state['error']=str(exc)
        if state['status']!='dependency_failed':update(state,'halted')
        else:update(state)
        aggregate(state)
        raise
    finally:
        if supervisor.exists() and read(supervisor)==token:supervisor.unlink()


def self_check():
    assert len(ARMS)==10 and len(set(ARMS.values()))==10
    assert all(config_for(*spec)['epochs']==8 for spec in ARMS.values())
    for parent in ('B0','P4'):
        assert {v[1:] for v in ARMS.values() if v[0]==parent}==set(VARIANTS.values())
    if (OUT/'frozen_manifest.json').exists():verify_frozen()
    # Exercise queue state transitions with no subprocess, data, or GPU access.
    from tempfile import TemporaryDirectory
    saved={name:globals()[name] for name in ('OUT','STATE','DEPENDENCY','GPU_LOCK','ARMS',
           'verify_inputs','train_score','report_arm','aggregate')}
    executed=[]
    try:
        with TemporaryDirectory() as temporary:
            folder=Path(temporary)
            globals().update(OUT=folder,STATE=folder/'queue/state.json',DEPENDENCY=folder/'dep/report/complete.json',
                GPU_LOCK=folder/'gpu.lock',ARMS={'A':None,'B':None},verify_inputs=lambda:None,
                report_arm=lambda *args:None,aggregate=lambda state,final=False:executed.append((state['status'],final)))
            write(DEPENDENCY,{'status':'complete'})
            write(OUT/'frozen_manifest.json',{});write(OUT/'input_manifest.json',{})
            write(OUT/'cuda_gate.json',dict(status='passed',frozen_manifest_sha256=sha(OUT/'frozen_manifest.json'),
                  input_manifest_sha256=sha(OUT/'input_manifest.json')))
            def fake_train(arm):
                assert GPU_LOCK.exists()
                if arm=='A':raise RuntimeError('expected arm-local failure')
                return {}
            globals()['train_score']=fake_train
            update(dict(arms={'A':{'status':'planned'},'B':{'status':'planned'}}),'planned')
            run()
            result=read(STATE)
            assert result['status']=='complete_with_failures' and result['arms']['B']['status']=='complete'
            assert executed[-1]==('complete_with_failures',True) and not GPU_LOCK.exists()
            assert not (OUT/'queue/supervisor.lock').exists()
            DEPENDENCY.unlink();write(DEPENDENCY.parents[1]/'queue/state.json',{'status':'failed'})
            update(dict(arms={'A':{'status':'planned'}}),'planned')
            try:run()
            except GlobalGateError:pass
            else:raise AssertionError('failed dependency was accepted')
            assert read(STATE)['status']=='dependency_failed' and not GPU_LOCK.exists()
            assert not (OUT/'queue/supervisor.lock').exists()
    finally:globals().update(saved)
    print('self-check: fixed matrix/budget, frozen hashes, arm failure continuation, dependency failure, lock cleanup passed',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group()
    for flag in ('prepare','run','supervise','self-check'):group.add_argument('--'+flag,action='store_true')
    args=parser.parse_args()
    if args.self_check:self_check()
    elif args.run or args.supervise:run(args.supervise)
    else:prepare();save_routing();self_check();aggregate(read(STATE))
