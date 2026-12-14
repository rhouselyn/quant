"""Frozen full-backbone additive-input experiment with the original downstream heads."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import yaml

from p6_input_data import ROOT, TRAIN, STANDARD, CONTEXT, OLD, MARKET, EXTRA, ARMS, sha, write, build

OUT = ROOT/"outputs/p6_inputs_v1/attempts/a004"
SOURCE = OUT/"source"
BASE = ROOT/"outputs/optimizer_activation_v1/frozen_source"
PYTHON = ROOT/"outputs/pretrained_longshort_v1/venv/Scripts/python.exe"
SEEDS = (42,43,44,45,46)
TAPE = ROOT/"outputs/dataset_v2/replay_inputs_full/raw_open.parquet"
PROTOCOL = ROOT/"docs/research_20261202_p6_input_protocol.md"
CENTRAL = ROOT/"outputs/research_worker_v1"
LINEAR = ROOT/"outputs/p6_muon_linear_seeds_v1/P6_MUON_SQRELU"


def read(path):
    return json.loads(Path(path).read_text("utf8"))


def spec(arm,seed):
    if arm=="BASE":
        folder=ROOT/f"outputs/p6_muon_seeds_v1/seed{seed}"
        return dict(arm=arm,seed=seed,run=str(folder/f"runs/research_P6_MUON_SQRELU_F0_s{seed}_a1"),
                    validation_scores=str(folder/"scores/P6_MUON_SQRELU/validation.parquet"),
                    test_scores=str(folder/"scores/P6_MUON_SQRELU/test.parquet"),
                    lock=str(folder/"selections/P6_MUON_SQRELU/lock.json"))
    folder=OUT/f"members/{arm}_s{seed}"
    return dict(arm=arm,seed=seed,run=str(folder/"run"),validation_scores=str(folder/"validation.parquet"),
                test_scores=str(folder/"test.parquet"),lock=str(folder/"selection/lock.json"))


def replace(path,old,new):
    value=path.read_text("utf8")
    assert value.count(old)==1,(path,old[:70])
    path.write_text(value.replace(old,new),encoding="utf8")


def patch():
    financial=SOURCE/"src/quant_mvp/financial_return.py"
    replace(financial,"cfg.get('market_features', 6) != 6","cfg.get('market_features', 6) not in (6, 37)")
    replace(financial,"AttentionEncoder(cfg['n_features'],","AttentionEncoder(cfg.get('base_n_features', cfg['n_features']),")
    replace(financial,"    def load_state_dict(self, state_dict, strict=True, **kwargs):",'''
        self.market_width = cfg.get('market_features', 6)
        def expand(layer, width):
            if width == layer.in_features:
                return layer
            with torch.random.fork_rng(devices=[]):
                grown = nn.Linear(width, layer.out_features, bias=layer.bias is not None)
            with torch.no_grad():
                grown.weight.zero_()
                grown.weight[:, :layer.in_features].copy_(layer.weight)
                if layer.bias is not None:
                    grown.bias.copy_(layer.bias)
            return grown
        self.encoder.input_proj[0] = expand(self.encoder.input_proj[0], cfg['n_features'])
        self.state_head[0] = expand(self.state_head[0], self.market_width)
        self.scale_head = expand(self.scale_head, dim + self.market_width)

    def load_state_dict(self, state_dict, strict=True, **kwargs):''')
    replace(financial,"market_shape = (b, 8, 6) if self.market_history else (b, 6)",
            "market_shape = (b, 8, self.market_width) if self.market_history else (b, self.market_width)")
    data=SOURCE/"src/quant_mvp/hierarchy_data.py"
    replace(data,"    market = pd.read_csv(cfg['market_path'], parse_dates=['date']).set_index('date').reindex(dates)[MARKET_FEATURES]",
            "    market_names = list(cfg.get('market_feature_names', MARKET_FEATURES))\n"
            "    market = pd.read_csv(cfg['market_path'], parse_dates=['date']).set_index('date').reindex(dates)[market_names]")
    replace(data,"if frozen['market_names'] != MARKET_FEATURES:","if frozen['market_names'] != market_names:")
    replace(data,"market_names=MARKET_FEATURES, symbols=symbols,","market_names=market_names, symbols=symbols,")
    # Local replay utilities locate historical identities under the real project.
    for path in (SOURCE/"scripts").glob("*.py"):
        content=path.read_text("utf8")
        for form in ("ROOT = Path('C:\\Users\\14815\\Projects\\quant')","ROOT = Path('C:\\Users\\14815\\Projects\\quant')"):
            if form in content:
                content=content.replace(form,"ROOT = Path("+repr(str(ROOT))+")")
        path.write_text(content,encoding="utf8")


def prepare():
    assert PROTOCOL.is_file() and not (OUT/"input_manifest.json").exists()
    OUT.mkdir(parents=True,exist_ok=True)
    assert not SOURCE.exists()
    shutil.copytree(BASE,SOURCE,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    for path in (ROOT/"scripts").glob("*.py"):
        shutil.copy2(path,SOURCE/"scripts"/path.name)
    shutil.copy2(ROOT/"outputs/residual_path_v1/a001/source/rank_risk_parent.py",SOURCE/"scripts/rank_risk_parent.py")
    patch()
    files=[PROTOCOL,CONTEXT,ROOT/"outputs/market_bar_v1/a001/complete.json",
           TAPE,TAPE.with_name("eligibility.parquet"),
           ROOT/"outputs/bce_final_audit_v1/complete_calendar_signals.csv",
           ROOT/"outputs/rank_risk_v1/a005/validation_calendar.csv",
           ROOT/"outputs/rank_risk_v1/a005/validation_weeks.parquet",
           ROOT/"outputs/rank_risk_v1/a005/test_weeks.parquet"]
    files+=list(SOURCE.rglob("*.py"))
    for folder in (TRAIN,STANDARD/"validation",STANDARD/"history"):
        m=read(folder/"manifest.json")
        for name,h in m["files"].items():
            assert sha(folder/name)==h
            files.append(folder/name)
        files.append(folder/"manifest.json")
    for seed in SEEDS:
        s=spec("BASE",seed)
        files.extend(Path(s[key]) for key in ("validation_scores","test_scores","lock"))
        run=Path(s["run"])
        files.extend(run/name for name in ("config.yaml","preprocessing.json","training_state.pt"))
        files.extend(run/f"epoch_{e}.pt" for e in range(1,9))
        files.extend(LINEAR/f"seed{seed}"/name for name in ("heads.pt","validation_lock.json"))
    for phase in ("validation","test"):
        directory=ROOT/f"outputs/p6_muon_linear_seeds_v1/orders/{phase}/P6_MUON_SQRELU_linear"
        files.extend(directory/name for name in ("L20.parquet","S10.parquet","ranks.parquet"))
    write(OUT/"input_manifest.json",dict(files={str(p):sha(p) for p in sorted(set(files))},seeds=SEEDS,
                                         arms=list(ARMS),created_at=datetime.now(timezone.utc).isoformat()))
    print(OUT,flush=True)


def verify():
    m=read(OUT/"input_manifest.json")
    for p,h in m["files"].items():
        assert sha(p)==h,p
    if (OUT/"prepared.json").exists():
        for p,h in read(OUT/"prepared.json")["files"].items():
            assert sha(p)==h,p


def construct():
    build(OUT)
    files=[]
    for seed in SEEDS:
        base=yaml.safe_load((Path(spec("BASE",seed)["run"])/"config.yaml").read_text("utf8"))
        for arm,n in ARMS.items():
            directory=OUT/"data/train"
            cfg=dict(base,n_features=30+n,base_n_features=30,feature_names=base["feature_names"]+EXTRA[:n],
                     market_features=37,market_feature_names=OLD+MARKET+["bar_known"],
                     cache_path=str(directory/"weekly.parquet"),market_path=str(directory/"market_features.csv"),
                     universe_path=str(directory/"universe.csv"),labels_path=str(directory/"labels.parquet"),
                     snapshot_manifest=str(directory/"manifest.json"))
            p=OUT/f"configs/{arm}_s{seed}.yaml";p.parent.mkdir(exist_ok=True)
            p.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf8");files.append(p)
    shutil.copy2(OUT/"configs/M30_s42.yaml",OUT/"base_dev.yaml")
    files+=list((OUT/"data").rglob("*"))
    write(OUT/"prepared.json",dict(files={str(p):sha(p) for p in files if p.is_file()},stock_extra=EXTRA,market_extra=MARKET))


def command(script,*args):
    env=dict(os.environ,QUANT_PROJECT_ROOT=str(ROOT),PYTHONPATH=os.pathsep.join([str(SOURCE/"src"),str(SOURCE/"scripts")]),
             PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4")
    subprocess.run([str(PYTHON),"-B","-u",str(SOURCE/"scripts"/script),*map(str,args)],cwd=SOURCE,env=env,check=True)


def preflight(cuda=False):
    verify()
    sys.path.insert(0,str(SOURCE/"src"))
    from quant_mvp.hierarchy_data import arrays
    from quant_mvp.financial_return import build_model,date_mean_nll,within_group_pair_loss
    from quant_mvp.overnight_variants import build_optimizer
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    device=torch.device("cuda" if cuda else "cpu")
    basecfg=yaml.safe_load((Path(spec("BASE",42)["run"])/"config.yaml").read_text("utf8"))
    pre=read(Path(spec("BASE",42)["run"])/"preprocessing.json")
    torch.manual_seed(42)
    baseline=build_model(basecfg,np.array(pre["industry_ids"]),pre).to(device).eval()
    g=torch.Generator().manual_seed(20261202)
    x=torch.randn(1,580,8,30,generator=g).to(device)
    m=torch.randn(1,6,generator=g).to(device)
    mask=torch.ones(1,580,dtype=torch.bool,device=device)
    y=torch.randn(1,580,generator=g).to(device)*.03
    ref=baseline(x,None,m,mask)
    records=[]
    for arm,n in ARMS.items():
        cfg=yaml.safe_load((OUT/f"configs/{arm}_s42.yaml").read_text("utf8"))
        if not cuda:
            data=arrays(cfg)
            # Added finite columns must preserve labels, dates and original scoreability.
            if arm=="M30":
                original=arrays(basecfg)
                for k in (1,2,4,5,6,7,8):
                    np.testing.assert_array_equal(data[k],original[k])
                np.testing.assert_array_equal(data[0][:,:,:30],original[0])
                np.testing.assert_allclose(data[3][:,:6],original[3],atol=1.e-6,rtol=0)
                reference_available=data[4].copy()
            np.testing.assert_array_equal(data[4],reference_available)
        torch.manual_seed(42)
        net=build_model(cfg,np.array(pre["industry_ids"]),pre).to(device).eval()
        for key,value in baseline.state_dict().items():
            v=net.state_dict()[key]
            shared=v[:,:value.shape[1]] if v.ndim==2 and v.shape!=value.shape else v
            torch.testing.assert_close(value,shared,atol=0,rtol=0)
        extra=torch.randn(1,580,8,n,generator=g).to(device)
        xx=torch.cat([x,extra],dim=-1)
        mm=torch.cat([m,torch.randn(1,31,generator=g).to(device)],dim=-1)
        result=net(xx,None,mm,mask)
        torch.testing.assert_close(ref["mu_log"],result["mu_log"],atol=1.e-6,rtol=1.e-6)
        torch.testing.assert_close(ref["scale_log"],result["scale_log"],atol=1.e-6,rtol=1.e-6)
        optimizer=build_optimizer(net,[dict(params=list(net.parameters()))],cfg)
        for _ in range(2):
            net.train();optimizer.zero_grad()
            z=net(xx,None,mm,mask)
            loss=date_mean_nll(z,y,mask,"normal_log",mean_s_ref=net.s_ref)
            loss=loss+.1*within_group_pair_loss(z,y,mask,net.s_ref)
            loss.backward()
            assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
            optimizer.step()
        assert net.state_head[0].weight.grad[:,6:].abs().sum()>0
        if n:assert net.encoder.input_proj[0].weight.grad[:,30:].abs().sum()>0
        if not cuda:
            # The widened parameters and Muon state must survive an interruption exactly.
            import copy
            saved=dict(model=copy.deepcopy(net.state_dict()),optimizer=copy.deepcopy(optimizer.state_dict()),
                       rng=torch.get_rng_state())
            optimizer.zero_grad()
            a=net(xx,None,mm,mask)
            aloss=date_mean_nll(a,y,mask,"normal_log",mean_s_ref=net.s_ref)+.1*within_group_pair_loss(a,y,mask,net.s_ref)
            aloss.backward();optimizer.step()
            expected=copy.deepcopy(net.state_dict())
            net.load_state_dict(saved["model"]);optimizer.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["rng"]);optimizer.zero_grad()
            b=net(xx,None,mm,mask)
            bloss=date_mean_nll(b,y,mask,"normal_log",mean_s_ref=net.s_ref)+.1*within_group_pair_loss(b,y,mask,net.s_ref)
            bloss.backward();optimizer.step()
            for key,value in expected.items():
                torch.testing.assert_close(value,net.state_dict()[key],atol=0,rtol=0)
        records.append(dict(arm=arm,loss=float(loss.detach()),new_gradients=True))
        del net
    write(OUT/("preflight_cuda.json" if cuda else "preflight_cpu.json"),dict(pass_all=True,records=records,
                   masks_and_labels_unchanged=not cuda,shared_initialization=True,recovery=not cuda))


def train(arm,seed):
    verify(); s=spec(arm,seed);run=Path(s["run"])
    cfg=OUT/f"configs/{arm}_s{seed}.yaml"
    checkpoint=run/"training_state.pt"
    state=torch.load(checkpoint,weights_only=True,map_location="cpu") if checkpoint.exists() else None
    if state is None or state["completed_epochs"]<8 or not (run/"resources.json").exists():
        command("run_weekly_architecture.py","train","--root",OUT,"--dev-data",OUT/"data/train",
                "--cfg",cfg,"--run",run,"--device","cuda",*(["--resume"] if state else []))
    assert torch.load(checkpoint,weights_only=True,map_location="cpu")["completed_epochs"]==8
    if not Path(s["validation_scores"]).exists():
        command("score_dataset_standard.py","validation","--run",run,"--snapshot",OUT/"data/validation",
                "--out",s["validation_scores"],"--device","cuda")
    if not Path(s["lock"]).exists():
        command("evaluate_dataset_three_year.py","select","--run",run,"--scores",s["validation_scores"],
                "--snapshot",OUT/"data/validation","--out",Path(s["lock"]).parent,
                "--tape",TAPE,"--eligibility",TAPE.with_name("eligibility.parquet"))
    write(OUT/f"train_{arm}_{seed}.json",dict(epochs=8,lock=sha(s["lock"]),training_state=sha(checkpoint)))


def locks():
    all_locks={}
    for arm in ARMS:
        for seed in SEEDS:
            s=spec(arm,seed); note=read(OUT/f"train_{arm}_{seed}.json")
            assert note["epochs"]==8 and note["lock"]==sha(s["lock"])
            all_locks[f"{arm}/{seed}"]=note["lock"]
    write(OUT/"all_validation_locks.json",all_locks)


def history(arm):
    verify();held=read(OUT/"all_validation_locks.json")
    for seed in SEEDS:
        s=spec(arm,seed)
        assert held[f"{arm}/{seed}"]==sha(s["lock"])
        if not Path(s["test_scores"]).exists():
            command("score_dataset_standard.py","test","--run",s["run"],"--snapshot",OUT/"data/history",
                    "--lock",s["lock"],"--out",s["test_scores"],"--device","cuda")
    write(OUT/f"history_{arm}.json",dict(locks=sha(OUT/"all_validation_locks.json"),complete=True))


def publish():
    import durable_research_worker as worker
    planned=[]
    def add(stage,resource,outputs,args=(),needs=None):
        job=dict(id=f"p6_inputs_a004_{stage}",attempt="p6-inputs-a004",resource=resource,priority=66 if resource=="cpu" else 270,
                 cwd=str(SOURCE),hash_manifest=str(OUT/"input_manifest.json"),resume_safe=True,max_command_restarts=3,
                 commands=[[str(PYTHON),"-B","-u",str(SOURCE/"scripts/run_p6_inputs.py"),stage,*map(str,args)]],
                 outputs=[str(OUT/p) for p in outputs],
                 needs_states=needs if needs is not None else ([planned[-1]["id"]] if planned else []),
                 env=dict(QUANT_PROJECT_ROOT=str(ROOT),PYTHONPATH=os.pathsep.join([str(SOURCE/"src"),str(SOURCE/"scripts")]),
                          PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",CUBLAS_WORKSPACE_CONFIG=":4096:8"))
        planned.append(job)
    add("build","cpu",["prepared.json"])
    add("preflight_cpu","cpu",["preflight_cpu.json"])
    add("preflight_cuda","gpu",["preflight_cuda.json"])
    for arm in ARMS:
        for seed in SEEDS:
            add(f"train_{arm}_{seed}","gpu",[f"train_{arm}_{seed}.json"])
    add("locks","cpu",["all_validation_locks.json"])
    for arm in ARMS:add(f"history_{arm}","gpu",[f"history_{arm}.json"])
    add("report","cpu",["report/complete.json","report/validation_metrics.csv","report/test_metrics.csv","report/audit.json"])
    worker.validate_jobs(worker.original.scan_jobs(CENTRAL)+planned)
    write(OUT/"jobs.json",planned)
    for job in planned:worker.publish_job(CENTRAL,job)
    print(len(planned),"jobs published",flush=True)


if __name__=="__main__":
    action=sys.argv[1]
    if action=="prepare":prepare()
    elif action=="publish":publish()
    elif action=="build":construct()
    elif action=="preflight_cpu":preflight()
    elif action=="preflight_cuda":preflight(True)
    elif action=="locks":locks()
    elif action.startswith("train_"):
        _,arm,seed=action.split("_");train(arm,int(seed))
    elif action.startswith("history_"):history(action.removeprefix("history_"))
    elif action=="report":
        from report_p6_inputs import report
        report()
    else:raise ValueError(action)
