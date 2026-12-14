"""Recover archived M6 weights into a separate directory and bind them to original hashes."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT=Path(os.environ.get("QUANT_PROJECT_ROOT",Path(__file__).resolve().parents[1]))
OLD=ROOT/"outputs/m6_history_v1"
CODE=OLD/"source/f4ee7fd25745fbe5"
TRAIN=ROOT/"outputs/dataset_v2/snapshots/BQ_F0_r2"
OUT=Path(__file__).resolve().parent.parent
CENTRAL=ROOT/"outputs/research_worker_v1"
LOG=ROOT/"outputs/storage_cleanup_20261119/actions.jsonl"
PROTOCOL=ROOT/"docs/research_20261203_m6_member_recovery_protocol.md"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def write(p,value):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8");tmp.replace(p)


def name(arm,seed):
    return f"research_M6{arm}_F0_s{seed}_a1"


def expected(arm,seed):
    n=name(arm,seed)
    if arm=="GRU":return {"8":read(OLD/"scores"/n/"validation.json")["checkpoint_sha256"]["8"]}
    lock=read(OLD/"selections"/n/"lock.json")
    return {str(e):lock["checkpoint_sha256"][str(e)] for e in lock["short_epochs"]}


def preflight():
    import torch
    records={j["path"]:j for j in map(json.loads,LOG.read_text(encoding="utf8").splitlines()) if j.get("action")=="delete_weights"}
    missing={}
    for seed in (43,44):
        for arm in ("GRU","FROZEN"):
            n=name(arm,seed)
            for e,h in expected(arm,seed).items():
                old=OLD/"runs"/n/f"epoch_{e}.pt"
                assert records[old.relative_to(ROOT).as_posix()]["sha256"]==h
                missing[str(old)]=h
    m=read(TRAIN/"manifest.json")
    for n,h in m["files"].items():assert sha(TRAIN/n)==h
    write(OUT/"ready.json",dict(original_hashes=missing,torch=torch.__version__,cuda=torch.version.cuda,
                                train_sha=sha(TRAIN/"manifest.json"),device=torch.cuda.get_device_name() if torch.cuda.is_available() else None))


def train(arm,seed):
    n=name(arm,seed);run=OUT/"runs"/n;spec=OUT/"configs"/(n+".yaml")
    cmd=[sys.executable,"-B","-u",str(CODE/"scripts/run_weekly_architecture.py"),"train","--root",str(OUT),
         "--dev-data",str(TRAIN),"--device","cuda","--cfg",str(spec),"--run",str(run)]
    if (run/"training_state.pt").exists():cmd.append("--resume")
    subprocess.run(cmd,cwd=CODE,check=True)
    original=expected(arm,seed);actual={e:sha(run/f"epoch_{e}.pt") for e in original}
    result=dict(original=original,actual=actual,match=actual==original,training_state=sha(run/"training_state.pt"))
    write(OUT/(n+"_comparison.json"),result)
    assert result["match"],("original checkpoint mismatch",n)
    write(OUT/(n+"_verified.json"),result)


def finish():
    weights={}
    for seed in (43,44):
        for arm in ("GRU","FROZEN"):
            n=name(arm,seed)
            for e,original in expected(arm,seed).items():
                p=OUT/"runs"/n/f"epoch_{e}.pt";assert sha(p)==original;weights[str(p)]=original
    write(OUT/"complete.json",dict(weights=weights,exact=len(weights)))


def publish(attempt):
    import durable_research_worker as worker
    assert re.fullmatch(r"a[0-9]{3}",attempt)
    out=ROOT/"outputs/m6_member_recovery_v1"/attempt;src=out/"source";plan=out/"jobs.json"
    if not plan.exists():
        src.mkdir(parents=True,exist_ok=False);(out/"configs").mkdir();(out/"runs").mkdir()
        for p in (Path(__file__),PROTOCOL):shutil.copy2(p,src)
        shutil.copy2(OLD/"base_dev.yaml",out/"base_dev.yaml")
        files=[*src.iterdir(),out/"base_dev.yaml",LOG,TRAIN/"manifest.json",*(TRAIN/f for f in read(TRAIN/"manifest.json")["files"]),
               *(CODE/"scripts").rglob("*.py"),*(CODE/"src").rglob("*.py")]
        for seed in (43,44):
            for arm in ("GRU","FROZEN"):
                n=name(arm,seed);original=OLD/"configs"/(n+".yaml");cfg=yaml.safe_load(original.read_text(encoding="utf8"))
                p=out/"configs"/original.name
                if arm=="FROZEN":
                    upstream=name("GRU",seed)
                    cfg["market_history_checkpoint"]=str(out/"runs"/upstream/"epoch_8.pt")
                    p.write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True),encoding="utf8")
                    meta=out/"scores"/upstream/"validation.json";meta.parent.mkdir(parents=True);shutil.copy2(OLD/"scores"/upstream/"validation.json",meta)
                    files.extend([meta,OLD/"selections"/n/"lock.json"])
                else:shutil.copy2(original,p)
                files.extend([p,original,OLD/"scores"/n/"validation.json",OLD/"runs"/n/"train_verification.json",
                              OLD/"queue/inbox"/(n+".json")])
        man=out/"manifest.json";worker.write(man,dict(attempt=attempt,files={str(p):sha(p) for p in files}))
        jobs=[]
        def add(stage,resource,prereq,products):
            key="m6_member_recovery_"+attempt+"_"+stage
            jobs.append(dict(id=key,attempt="m6-member-recovery-"+attempt,resource=resource,priority=300 if resource=="gpu" else 66,
                cwd=str(src),hash_manifest=str(man),resume_safe=True,max_command_restarts=2,
                commands=[[sys.executable,"-B","-u",str(src/Path(__file__).name),stage]],needs_states=prereq,
                outputs=[str(out/p) for p in products],env=dict(QUANT_PROJECT_ROOT=str(ROOT),PYTHONDONTWRITEBYTECODE="1")))
            return key
        first=add("preflight","cpu",["pure_short_extension_a001_extension"],["ready.json"]);ends=[]
        for seed in (43,44):
            gru=add("GRU_"+str(seed),"gpu",[first],[name("GRU",seed)+"_verified.json"])
            ends.append(add("FROZEN_"+str(seed),"gpu",[gru],[name("FROZEN",seed)+"_verified.json"]))
        add("verify","cpu",ends,["complete.json"])
        worker.validate_jobs(worker.original.scan_jobs(CENTRAL)+jobs);worker.write(plan,jobs)
    for j in worker.read(plan):worker.publish_job(CENTRAL,j)
    print(plan,flush=True)


if __name__=="__main__":
    stage=sys.argv[1]
    if stage=="publish":publish(sys.argv[2])
    elif stage=="preflight":preflight()
    elif stage=="verify":finish()
    else:
        arm,seed=stage.split("_");train(arm,int(seed))
