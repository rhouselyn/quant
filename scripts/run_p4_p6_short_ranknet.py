"""Queue P4 and P6 financial backbones with the frozen short RankNet loss."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import yaml

import run_p4_muon_seeds as q


ROOT, OLD, ORIGINAL = q.ROOT, q.OLD, q.SRC
OUT = ROOT / "outputs/p4_p6_short_ranknet_v1"
PARENT = ROOT / "outputs/backbone_short_ranknet_v1"
SRC = OUT / "source"
FAMILIES = ("P4", "P6")
SEEDS = (43, 44, 45, 46)
PARENT_DIRS = {name: ROOT / f"outputs/{name.lower()}_muon_seeds_v1" for name in FAMILIES}
DEPENDENCIES = (PARENT_DIRS["P6"], ROOT / "outputs/pseries_linear_seeds_v1")
PROTOCOL = ROOT / "docs/research_20261120_p4_p6_short_ranknet_protocol.md"


def patch(data, replacements):
    code = data.decode("utf8").replace("\r\n", "\n")
    for before, after in replacements:
        assert code.count(before) == 1, before
        code = code.replace(before, after)
    return code.encode("utf8")


def freeze_source():
    engine = "src/quant_mvp/hierarchy_engine.py"
    finance = "src/quant_mvp/financial_return.py"
    aux = "src/quant_mvp/portfolio_auxiliary.py"
    edits = {
        engine: (("def train(cfg, out, defer_test=False, resume=None, device=None):",
                  "from .portfolio_auxiliary import PortfolioAuxiliary\n\n\ndef train(cfg, out, defer_test=False, resume=None, device=None):"),
                 ("    identity=training_identity(cfg,data,device)",
                  "    portfolio = PortfolioAuxiliary(cfg, data, device, out) if cfg.get('portfolio_auxiliary') else None\n"
                  "    identity=training_identity(cfg,data,device)"),
                 ("                output=model(windows,daily,market,mask)\n                raw_targets=",
                  "                output=model(windows,daily,market,mask,return_representation=portfolio is not None)\n"
                  "                raw_targets="),
                 ("                ls=lr=li=lin=lexp=lctrl=lp=laux=loss.detach()*0",
                  "                if portfolio is not None:\n"
                  "                    auxiliary_score = (output['mu_log'] / model.s_ref).masked_fill(~mask, 0.)\n"
                  "                    loss = portfolio.loss(loss, auxiliary_score, mask, output.pop('_ranknet_representation'), ts, epoch)\n"
                  "                ls=lr=li=lin=lexp=lctrl=lp=laux=loss.detach()*0")),
        finance: (("    def forward(self, windows, daily, market, available):",
                   "    def forward(self, windows, daily, market, available, *, return_representation=False):"),
                  ("        return result\n\n    def clip_grad_norm_",
                   "        if return_representation:\n            result['_ranknet_representation'] = encoded\n"
                   "        return result\n\n    def clip_grad_norm_")),
    }
    content = {}
    for name, digest in q.read(OLD / "frozen_manifest.json")["frozen_files"].items():
        path = ORIGINAL / name
        assert q.sha(path) == digest
        key = Path(name).as_posix()
        raw = path.read_bytes()
        content[key] = patch(raw, edits[key]) if key in edits else raw
    assert all(k in content for k in edits)
    original_aux = PARENT / "source" / aux
    frozen_aux = q.read(PARENT / "input_manifest.json")["source"]
    assert q.sha(original_aux) == frozen_aux[str(Path(aux))]
    content[aux] = patch(original_aux.read_bytes(), ((
        "            assert np.isfinite([base_grad,ref_grad]).all() and min(base_grad,ref_grad)>0",
        "            assert np.isfinite([base_grad,ref_grad]).all()\n"
        "            # Zero-initialized finance heads must take their original first step.\n"
        "            if min(base_grad,ref_grad) == 0:\n                return base"),))
    for name, raw in content.items():
        path = SRC / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            assert path.read_bytes() == raw, path
        else:
            path.write_bytes(raw)
    return {name: q.sha(SRC/name) for name in content}


def cpu_check():
    code = r'''
import sys,tempfile
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import numpy as np,torch,yaml
from quant_mvp.financial_return import build_model,date_mean_nll,within_group_pair_loss
from quant_mvp.portfolio_auxiliary import PortfolioAuxiliary
torch.set_num_threads(1)
for name in ('P4','P6'):
    torch.manual_seed(43)
    parent=Path('outputs')/f'{name.lower()}_muon_seeds_v1'
    cfg=yaml.safe_load((parent/'base_dev.yaml').read_text(encoding='utf-8'))
    cfg.update(n_features=4,d_model=8,embedding_dim=8,n_layers=1,temporal_heads=2,lookback=4,
               encoder_chunk_size=40,dropout=0.,activation_checkpointing=False)
    import json
    path=parent/'seed43'/'runs'/f'research_{name}_F0_s43_a1'/'preprocessing.json'
    pre=json.loads(path.read_text(encoding='utf-8'))
    model=build_model(cfg,np.arange(36)//9,pre)
    x=torch.randn(2,36,4,4);market=torch.randn(2,6);mask=torch.ones(2,36,dtype=torch.bool)
    mask[0,-1]=False; ret=torch.randn(2,36)*.03
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'])
    with tempfile.TemporaryDirectory() as tmp:
        p=PortfolioAuxiliary.__new__(PortfolioAuxiliary);p.kind='rank_short';p.scale=None
        p.active=np.array([True,True]);p.arrays=(mask,ret,torch.zeros(2),torch.zeros(2,2,dtype=torch.bool))
        p.path=Path(tmp)/'calibration.json'
        for i in range(2):
            output=model(x,None,market,mask,return_representation=True)
            shared=output.pop('_ranknet_representation')
            old=model(x,None,market,mask)
            for k in old:torch.testing.assert_close(output[k],old[k],atol=0,rtol=0,equal_nan=True)
            base=date_mean_nll(output,ret,mask,model.family,mean_s_ref=model.s_ref)
            if cfg.get('within_group_pair_weight'):
                base=base+cfg['within_group_pair_weight']*within_group_pair_loss(output,ret,mask,model.s_ref)
            score=(output['mu_log']/model.s_ref).masked_fill(~mask,0.)
            updated=p.loss(base,score,mask,shared,[0,1],0)
            if i==0: assert updated is base and p.scale is None
            else:
                assert p.scale>0 and updated.item()>base.item()
                note=json.loads(p.path.read_text())
                assert abs(note['scale']*note['auxiliary_norm']/note['baseline_norm']-.25)<1e-12
            updated.backward();opt.step();opt.zero_grad()
    print(name, 'unchanged first step and calibrated short gradient verified',flush=True)
'''
    env = dict(os.environ, PYTHONPATH=str(SRC / "src"))
    subprocess.run([sys.executable, "-c", code, str(SRC/"src")], cwd=ROOT, env=env, check=True)


def prepare():
    frozen = freeze_source()
    cpu_check()
    aux = ROOT / "outputs/backbone_complementarity_v1/training_portfolios.npz"
    aux_digest = q.sha(aux)
    assert q.read(aux.with_suffix(".json"))["sha256"] == aux_digest
    old_signal = ROOT / "outputs/bce_final_audit_v1/complete_calendar_signals.csv"
    assert q.sha(old_signal) == q.read(PARENT / "input_manifest.json")["inputs"][str(old_signal)]
    files = [PROTOCOL, Path(__file__), Path(__file__).with_name("report_p4_p6_short_ranknet.py"), aux, aux.with_suffix(".json"),
             old_signal, q.TAPE, q.TAPE.with_name("eligibility.parquet"),
             ROOT / "outputs/backbone_short_ranknet_transition_v1/excluded_dates.csv"]
    for directory in (q.TRAIN, q.STANDARD/"validation", q.STANDARD/"history"):
        files.append(directory/"manifest.json")
        for name, digest in q.read(directory/"manifest.json")["files"].items():
            assert q.sha(directory/name) == digest
            files.append(directory/name)
    for family, parent in PARENT_DIRS.items():
        source = parent/"base_dev.yaml"
        files.append(source)
        cfg = yaml.safe_load(source.read_text(encoding="utf8"))
        assert cfg["loss"] == "faithful_mean_nll" and cfg["distribution_family"] == "normal_log"
        assert cfg.get("within_group_pair_weight", 0.) == (0.1 if family == "P6" else 0.)
        assert cfg["epochs"] == 8 and not cfg.get("optimizer")
        root = OUT/family
        for seed in SEEDS:
            cfg_path = root/f"seed{seed}/short.yaml"
            cfg_path.parent.mkdir(parents=True,exist_ok=True)
            text = yaml.safe_dump(dict(cfg,seed=seed,portfolio_auxiliary="rank_short",portfolio_input=str(aux),
                                       portfolio_input_sha256=aux_digest))
            if cfg_path.exists():
                assert cfg_path.read_text(encoding="utf8") == text
            else:
                cfg_path.write_text(text,encoding="utf8")
            files.append(cfg_path)
        base = root/"base_dev.yaml"
        if base.exists():
            assert base.read_bytes()==source.read_bytes()
        else:
            base.write_bytes(source.read_bytes())
        files.append(base)
    manifest = dict(files={str(p):q.sha(p) for p in files}, source=frozen,
                    dependencies=[str(p) for p in DEPENDENCIES], families=list(FAMILIES), seeds=list(SEEDS))
    q.immutable(OUT/"input_manifest.json",manifest)
    return manifest


def await_predecessors():
    for directory in DEPENDENCIES:
        while True:
            status = q.read(directory/"state.json")
            if status["status"] == "complete":
                assert q.read(directory/"report/complete.json")["status"] == "complete"
                break
            if status["status"] in ("failed","halted","dependency_failed","complete_with_failures"):
                raise RuntimeError(f"Queued predecessor {directory.name}: {status}")
            q.state("waiting_dependency", dependency=directory.name, predecessor=status)
            time.sleep(30)


def controls():
    result = []
    for family, folder in PARENT_DIRS.items():
        done = q.read(folder/"report/complete.json")
        assert done["status"]=="complete"
        for name in ("specs.json","validation_locks.json"):
            path = folder/name
            assert q.sha(path)==done["evidence"][str(path)]
        locks = q.read(folder/"validation_locks.json")
        for s in q.read(folder/"specs.json"):
            if s["arm"]==family and s["seed"] in SEEDS:
                assert q.sha(s["lock"])==locks[f"{s['seed']}/{family}"]
                q.verify_scores(s,"validation")
                q.verify_scores(s,"test")
                result.append(dict(s,family=family))
    assert {(s["family"],s["seed"]) for s in result}=={(f,s) for f in FAMILIES for s in SEEDS}
    return result


def run(manifest):
    q.OUT, q.SRC = OUT, SRC
    with q.exclusive(OUT/"supervisor.lock"):
        await_predecessors()
        q.verify(manifest)
        assert all(q.sha(SRC/n)==h for n,h in manifest["source"].items())
        base = controls()
        new = []
        with q.exclusive(q.DATA/"gpu.lock",wait=True):
            for s in base:
                family, seed = s["family"],s["seed"]
                root=OUT/family
                stage=root/f"seed{seed}"
                cfg=stage/"short.yaml"
                arm=f"{family}_SHORT_RANK"
                run_path=stage/"runs"/f"research_{arm}_F0_s{seed}_a1"
                old_run=Path(s["run"])
                old_cfg=yaml.safe_load((old_run/"config.yaml").read_text(encoding="utf8"))
                new_cfg=yaml.safe_load(cfg.read_text(encoding="utf8"))
                assert {k:v for k,v in new_cfg.items() if not k.startswith("portfolio_")}==old_cfg
                q.state("training",family=family,seed=seed,run=str(run_path))
                resume=(run_path/"training_state.pt").exists()
                if not (resume and (run_path/"resources.json").exists()):
                    q.command("run_weekly_architecture.py","train","--root",root,"--dev-data",q.TRAIN,
                              "--cfg",cfg,"--run",run_path,"--device","cuda",*(["--resume"] if resume else []))
                saved=torch.load(run_path/"training_state.pt",map_location="cpu",weights_only=True)
                old=torch.load(old_run/"training_state.pt",map_location="cpu",weights_only=True)
                assert saved["completed_epochs"]==old["completed_epochs"]==8
                assert json.loads(saved["config_json"])==new_cfg
                assert all(saved["identity"][k]==old["identity"][k] for k in ("data","auxiliary","runtime"))
                assert saved["identity"]["source"]=={p.name:q.sha(p) for p in (SRC/"src/quant_mvp").glob("*.py")}
                cal=q.read(run_path/"portfolio_gradient_scale.json")
                assert abs(cal["scale"]*cal["auxiliary_norm"]/cal["baseline_norm"]-.25)<1e-8
                val, history, lock = stage/"validation.parquet", stage/"test.parquet", stage/"selection/lock.json"
                q.state("locking_validation",family=family,seed=seed)
                if not val.exists():
                    q.command("score_dataset_standard.py","validation","--run",run_path,"--snapshot",q.STANDARD/"validation",
                              "--out",val,"--device","cuda")
                if not lock.exists():
                    q.command("evaluate_dataset_three_year.py","select","--run",run_path,"--scores",val,"--snapshot",q.STANDARD/"validation",
                              "--out",lock.parent,"--tape",q.TAPE,"--eligibility",q.TAPE.with_name("eligibility.parquet"))
                item=dict(family=family,seed=seed,arm=arm,run=str(run_path),validation_scores=str(val),test_scores=str(history),lock=str(lock))
                q.verify_scores(item,"validation")
                new.append(item)
            assert len(new)==8
            q.immutable(OUT/"validation_locks.json",{f"{s['seed']}/{s['arm']}":q.sha(s['lock']) for s in base+new})
            for s in new:
                q.state("scoring_history",family=s["family"],seed=s["seed"])
                if not Path(s["test_scores"]).exists():
                    q.command("score_dataset_standard.py","test","--run",s["run"],"--snapshot",q.STANDARD/"history",
                              "--lock",s["lock"],"--out",s["test_scores"],"--device","cuda")
                q.verify_scores(s,"test")
        q.immutable(OUT/"specs.json",base+new)
        q.verify(manifest)
        q.state("reporting")
        from report_p4_p6_short_ranknet import publish
        publish(base,new)
        q.state("complete")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",action="store_true")
    args=p.parse_args()
    q.OUT=OUT
    try:
        m=prepare()
        if args.run:
            run(m)
    except Exception as exc:
        if args.run:
            q.state("failed",error=repr(exc))
        raise
