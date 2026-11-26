"""Prepare an isolated P6 global-pair batch, then run it after the B0 batch completes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/p6_global_pair_v1'
FROZEN=OUT/'frozen_source'
VARIANT='P6'
DEPENDENCY=ROOT/'outputs/backbone_pair_v1/report/complete.json'
ENTRYPOINT=Path(__file__)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(text,old,new):
    assert text.count(old)==1,old[:100]
    return text.replace(old,new,1)


def prepare():
    OUT.mkdir(exist_ok=True)
    if (OUT/'frozen_manifest.json').exists():
        manifest=json.loads((OUT/'frozen_manifest.json').read_text())
        for relative,digest in manifest['frozen_files'].items():
            assert sha(FROZEN/relative)==digest,relative
        return
    assert not FROZEN.exists(), 'Partial frozen source must be inspected before reuse'
    originals={}
    for directory in ('src/quant_mvp','scripts'):
        target=FROZEN/directory;target.mkdir(parents=True)
        for source in sorted((ROOT/directory).glob('*.py')):
            shutil.copy2(source,target/source.name)
            originals[str(source.relative_to(ROOT))]=sha(source)
    # Frozen CLIs retain real project data paths while importing only their frozen source.
    common=FROZEN/'scripts/r1111_common.py'
    text=common.read_text(encoding='utf-8')
    text=replace_once(text,"ROOT = Path(__file__).resolve().parents[1]",f"ROOT = Path({str(ROOT)!r})")
    common.write_text(text,encoding='utf-8')
    engine=FROZEN/'src/quant_mvp/hierarchy_engine.py'
    text=engine.read_text(encoding='utf-8')
    text=replace_once(text,"if random_pair_weight and (is_financial(cfg) or cfg.get('time_half_life_years') is not None):\n        raise ValueError('random pairs require nonfinancial, date-equal training')",
        "if random_pair_weight and (cfg.get('time_half_life_years') is not None or not is_financial(cfg) or cfg.get('loss') != 'faithful_mean_nll'):\n        raise ValueError('P6 global random pairs require faithful financial date-equal training')")
    marker="                tail_weight = cfg.get('decision_tail_weight', 0.)"
    addition="""                if random_pair_weight:
                    global_pair = random_pair_loss(
                        output['mu_log'].masked_fill(~output['available'], 0.) / model.s_ref,
                        raw_targets, valid & output['available'], seed=cfg['seed'],
                        date_indices=ts, epoch=epoch)
                    loss = loss + random_pair_weight * global_pair
                    random_pair_sum += float(global_pair.detach())
"""
    text=replace_once(text,marker,addition+marker)
    text=replace_once(text,"-cfg.get('decision_tail_weight',0.)*rec['decision_tail_loss']",
                           "-cfg.get('decision_tail_weight',0.)*rec['decision_tail_loss']-random_pair_weight*(random_pair_sum/steps)")
    engine.write_text(text,encoding='utf-8')
    runtime=(ROOT/'scripts/run_backbone_pair.py').read_text(encoding='utf-8')
    runtime=replace_once(runtime,"OUT = ROOT/'outputs/backbone_pair_v1'",f"ROOT = Path({str(ROOT)!r})\nSTANDARD = ROOT/'outputs/dataset_v2/standard_v1'\nTAPE = ROOT/'outputs/dataset_v2/replay_inputs_full/raw_open.parquet'\nOUT = ROOT/'outputs/backbone_pair_v1'")
    runtime=replace_once(runtime,"OUT = ROOT/'outputs/backbone_pair_v1'","OUT = ROOT/'outputs/p6_global_pair_v1'")
    runtime=replace_once(runtime,"BASE = ROOT/'outputs/dataset_v2/exploratory_F0/runs/research_B0_F0_s42_a1'","BASE = ROOT/'outputs/group_fox_v1/runs/research_P6_F0_s42_a1'")
    runtime=replace_once(runtime,"ARMS = {'PAIR_ADD': (.1, .5), 'PAIR_REPLACE': (.5, 0.)}","ARMS = {'P6GLOBAL': (.1, 0.)}")
    runtime=replace_once(runtime,"assert ARMS['PAIR_ADD']==(.1,.5) and ARMS['PAIR_REPLACE']==(.5,0.)","assert ARMS == {'P6GLOBAL': (.1, 0.)}")
    runtime=replace_once(runtime,"cfg['rankic_weight']==.5","cfg['rankic_weight']==0. and cfg['within_group_pair_weight']==.1")
    runtime=replace_once(runtime,"task='backbone_pair_v1'","task='p6_global_pair_v1'")
    runtime=replace_once(runtime,"str(ROOT/'scripts'/script)","str(Path(__file__).parent/script)")
    runtime=replace_once(runtime,"'--snapshot',val,'--out',selection,'--tape',TAPE)","'--snapshot',val,'--out',selection,'--tape',TAPE,'--eligibility',TAPE.with_name('eligibility.parquet'))")
    runtime=replace_once(runtime,"from eval_weekly_architecture import fuse_epochs","from quant_mvp.financial_scoring import fuse_probability_epochs, probability_diagnostics")
    runtime=replace_once(runtime,"paths = sorted(set(paths + list((ROOT/'src/quant_mvp').glob('*.py'))))",
        "paths = sorted(set([Path(__file__), BASE/'config.yaml', development/'manifest.json'] + list((Path(__file__).parents[1]/'src/quant_mvp').glob('*.py')) + list(Path(__file__).parent.glob('*.py'))))")
    runtime=replace_once(runtime,"sources={}","sources={}\n    diagnostics=[]")
    runtime=replace_once(runtime,"            sources[arm,phase]=score_pair(frame,fuse_epochs(scores,lock['long_epochs']),\n                                          fuse_epochs(scores,lock['short_epochs']),schedule)",
        """            fused={side:fuse_probability_epochs(scores,lock[side+'_epochs'],arm) for side in ('long','short')}
            sources[arm,phase]=score_pair(frame,fused['long'],fused['short'],schedule)
            labels=frame[['date','symbol']].assign(realized_return=np.log1p(frame.long_r))
            for side,f in fused.items():
                _,daily=probability_diagnostics(f,labels)
                diagnostics.append(dict(phase=phase,arm=arm,leg=side,nll=daily.nll.mean(),
                    rmse=float(np.sqrt(daily.squared_error.mean())),rank_ic=daily.rank_ic.mean(),coverage90=daily.coverage90.mean()))
""")
    runtime=replace_once(runtime,"archive=pd.read_parquet(ROOT/'outputs/tail_rerank_v1/report/weekly.parquet')",
        "archive=pd.read_parquet(ROOT/'outputs/group_fox_v1/report/weekly.parquet')")
    runtime=replace_once(runtime,"                base=archive.query('phase==@phase and book==@book and arm==\"b0\" and trade_bps==@fee').copy()\n                np.testing.assert_array_equal(base.date,schedule.date)\n                books={'B0':base}",
        """                books={}
                for label,portfolio in [('B0','research_B0_F0_s42_a1'),('P6','research_P6_F0_s42_a1')]:
                    base=archive.query('phase==@phase and book==@book and portfolio==@portfolio and trade_bps==@fee and borrow_annual==@borrow and missing_penalty==0 and coverage_scope=="full_calendar"').copy()
                    np.testing.assert_array_equal(base.date,schedule.date)
                    books[label]=base
""")
    runtime=replace_once(runtime,"                for arm in ARMS:\n                    pairs.append(dict(phase=phase,book=book,arm=arm,control='B0',trade_bps=fee,\n                                      **paired(books[arm].net.to_numpy(),base.net.to_numpy())))",
        """                for arm in ARMS:
                    for control in ('B0','P6'):
                        pairs.append(dict(phase=phase,book=book,arm=arm,control=control,trade_bps=fee,
                                          **paired(books[arm].net.to_numpy(),books[control].net.to_numpy())))
""")
    runtime=replace_once(runtime,"assert len(weekly)==8100","pd.DataFrame(diagnostics).to_csv(report/'probability_summary.csv',index=False)\n    assert len(weekly)==8100")
    # P6 and B0 raw probability comparisons are handled by their existing archived diagnostics.
    if VARIANT=='P4':
        runtime=runtime.replace('p6_global_pair_v1','p4_global_pair_v1').replace('P6GLOBAL','P4GLOBAL')
        runtime=replace_once(runtime,"BASE = ROOT/'outputs/group_fox_v1/runs/research_P6_F0_s42_a1'",
                            "BASE = ROOT/'outputs/finance_faithful_v1/runs/research_P4_F0_s42_a1'")
        runtime=replace_once(runtime,"cfg['within_group_pair_weight']==.1","cfg.get('within_group_pair_weight',0.)==0.")
        runtime=runtime.replace("('P6','research_P6_F0_s42_a1')","('P4','research_P4_F0_s42_a1')")
        runtime=runtime.replace("('B0','P6')","('B0','P4')")
    (FROZEN/f'scripts/run_{VARIANT.lower()}_runtime.py').write_text(runtime,encoding='utf-8')
    frozen={str(p.relative_to(FROZEN)):sha(p) for p in sorted(FROZEN.rglob('*.py'))}
    (OUT/'frozen_manifest.json').write_text(json.dumps(dict(original_files=originals,frozen_files=frozen,
        wrapper_sha256=sha(Path(__file__)),entrypoint_sha256=sha(ENTRYPOINT)),indent=2),encoding='utf-8')
    queue=OUT/'queue';queue.mkdir(exist_ok=True)
    (queue/'state.json').write_text(json.dumps(dict(status='planned',dependency=str(DEPENDENCY),
        command=f'python -u {ENTRYPOINT} --run',source_manifest=sha(OUT/'frozen_manifest.json')),indent=2),encoding='utf-8')


def self_check():
    code=f"sys_path_frozen = {str(FROZEN/'src')!r}\n"+"""
import sys,torch,numpy as np
from pathlib import Path
sys.path.insert(0,sys_path_frozen)
sys.path.append(str(__import__('pathlib').Path.cwd()/'tests'))
from quant_mvp.financial_return import build_model
from quant_mvp import hierarchy_engine as engine
assert Path(engine.__file__).resolve().is_relative_to(Path(sys_path_frozen).resolve()),engine.__file__
random_pair_loss=engine.random_pair_loss
from test_financial_return import config,prep
torch.set_num_threads(1);torch.manual_seed(42)
cfg=config(loss='faithful_mean_nll',distribution_family='normal_log',within_group_pair_weight=.1)
model=build_model(cfg,np.arange(12)//6,prep(cfg))
with torch.no_grad():model.alpha_head.weight.normal_()
available=torch.ones(2,12,dtype=torch.bool);available[0,-1]=False
out=model(torch.randn(2,12,4,4),None,torch.randn(2,6),available)
y=torch.randn(2,12)*.03;y[~available]=float('nan')
loss=random_pair_loss(out['mu_log'].masked_fill(~out['available'],0.)/model.s_ref,y,available,seed=42,date_indices=[8,9],epoch=0)
loss.backward()
assert torch.isfinite(loss)
assert all(p.grad is None for p in model.scale_head.parameters())
assert model.alpha_head.weight.grad.abs().sum()>0
assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.encoder.parameters())
print('P6 global pair: finite unavailable slots, backbone/mean gradients, no scale gradient passed')
"""
    if VARIANT=='P4': code=code.replace('within_group_pair_weight=.1','within_group_pair_weight=0.').replace('P6 global','P4 global')
    env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join([str(FROZEN/'src'),str(FROZEN/'scripts')])
    subprocess.run([sys.executable,'-c',code],cwd=ROOT,env=env,check=True)


def entry(run=False):
    prepare();self_check()
    if run:
        assert DEPENDENCY.exists(), f'Dependency incomplete: {DEPENDENCY}'
        env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join([str(FROZEN/'src'),str(FROZEN/'scripts')])
        state=OUT/'queue/state.json';status=json.loads(state.read_text());status['status']='running'
        state.write_text(json.dumps(status,indent=2),encoding='utf-8')
        try:
            subprocess.run([sys.executable,'-u',str(FROZEN/f'scripts/run_{VARIANT.lower()}_runtime.py')],cwd=ROOT,env=env,check=True)
            status['status']='complete'
        except BaseException:
            status['status']='failed'
            raise
        finally:
            state.write_text(json.dumps(status,indent=2),encoding='utf-8')
    else:
        print(VARIANT,'global pair prepared and queued; no GPU training started',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');args=parser.parse_args()
    entry(args.run)
