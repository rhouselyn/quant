"""Freeze the BW experiment commands and publish distinct Slurm job IDs on the login node."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

import yaml

ARMS = ("A", "T2", "T1", "E64", "E128", "Q32MATH", "Q40", "F416", "F421")
ATTEMPT = "a002"
REMOTE = "/public/home/houselyn/quant-p6-dec-20261211-"+ATTEMPT
ENV = "/public/home/houselyn/quant_envs/bw25042_py311_a002"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze():
    root = Path(__file__).resolve().parents[1]
    out = root/"outputs/p6_bw_followup_v1"/ATTEMPT
    bundle = out/"code"
    bundle.mkdir(parents=True, exist_ok=False)
    parent = root/"outputs/p6_dec_design_v1"
    for group in ("market", "width"):
        original = parent/group/"a001"
        known = json.loads((original/"input_manifest.json").read_text(encoding="utf8"))["files"]
        for folder in ("src", "scripts"):
            for src in (original/"source"/folder).rglob("*.py"):
                assert sha(src) == known[str(src)], src
                dest = bundle/group/src.relative_to(original/"source")
                dest.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(src,dest)
    (bundle/"configs").mkdir()
    for arm in ARMS:
        group = "market" if arm in ("T1","T2","A") else "width"
        src = parent/group/"a001"/("T2" if arm=="A" else arm)/"s42/candidate.yaml"
        cfg = yaml.safe_load(src.read_text(encoding="utf8"))
        cfg["p6_dec_arm"] = arm
        for key in ("universe_path","cache_path","labels_path","market_path","snapshot_manifest"):
            cfg[key] = REMOTE+"/train/"+Path(cfg[key]).name
        (bundle/"configs"/(arm+".yaml")).write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf8",newline="\n")
    old = root/"outputs/p6_muon_seeds_v1"
    shutil.copyfile(old/"seed42/runs/research_P6_MUON_SQRELU_F0_s42_a1/train_verification.json",bundle/"parent_train_verification.json")
    shutil.copyfile(old/"base_dev.yaml",bundle/"base_dev.yaml")
    for name in ("p6_bw_stage.py","register_p6_bw.py"):
        shutil.copyfile(root/"scripts"/name,bundle/name)
    shutil.copyfile(root/"docs/research_20261211_p6_bw_protocol.md",bundle/"protocol.md")
    shutil.copyfile(root/"docs/evidence/20261211_scnet_hpc/project-smoke/job-1396969/environment.sha256",bundle/"environment.sha256")
    (bundle/"run.slurm").write_text(SHELL,encoding="utf8",newline="\n")
    hashes = {p.relative_to(bundle).as_posix():sha(p) for p in sorted(bundle.rglob("*")) if p.is_file()}
    (bundle/"code.sha256").write_text("".join(f"{v}  {k}\n" for k,v in hashes.items()),encoding="ascii",newline="\n")
    with tarfile.open(out/"code.tgz","w:gz") as dst:
        for src in sorted(bundle.rglob("*")):
            if src.is_file():
                dst.add(src,src.relative_to(bundle).as_posix())
    print("code files",len(hashes),"archive",sha(out/"code.tgz"))


SHELL = """#!/bin/bash -l
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
stage=${1:?}
arm=${2:?}
source_dir=$PWD
mkdir -p status
exec 9>"status/$stage-$arm.lock"
flock -n 9
printf '%s\\n' "$SLURM_JOB_ID" >"status/$stage-$arm.jobid"
heartbeat() {
    while :; do
        date -Is >"status/$SLURM_JOB_ID.heartbeat.tmp"
        mv "status/$SLURM_JOB_ID.heartbeat.tmp" "status/$SLURM_JOB_ID.heartbeat"
        sleep 30
    done
}
heartbeat 9>&- &
beat=$!
trap 'rc=$?; kill "$beat" 2>/dev/null || :; wait "$beat" 2>/dev/null || :; echo "$rc" >"status/$SLURM_JOB_ID.exit.tmp"; mv "status/$SLURM_JOB_ID.exit.tmp" "status/$SLURM_JOB_ID.exit"' EXIT
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
module load compiler/dtk/25.04.2
envdir=/public/home/houselyn/quant_envs/bw25042_py311_a002
(cd "$envdir"; sha256sum -c "$source_dir/environment.sha256")
sha256sum --quiet -c code.sha256
sha256sum --quiet -c data.sha256
phase() {
    date -Is
    echo "$1 $arm"
    "$envdir/bin/python" -B -u p6_bw_stage.py "$1" "$arm"
}
case "$stage" in
    gate) phase preflight ;;
    arm) phase train; phase score; phase select ;;
    report) phase report ;;
    *) exit 64 ;;
esac
"""


def submit(action):
    import fcntl

    here = Path.cwd()
    if here.as_posix() != REMOTE:
        raise RuntimeError("submit in the registered remote directory")
    folder = here/"submission"
    folder.mkdir(exist_ok=True)
    with (folder/"registry.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        def one(tag, arm, limit, dependencies=(), gpu=True):
            name = "p6d-"+(arm if tag=="arm" else tag)
            receipt = folder/(name+".json")
            if receipt.exists():
                return json.loads(receipt.read_text())["id"]
            intent = folder/(name+".intent")
            if intent.exists():
                raise RuntimeError("ambiguous submission; reconcile sacct and job name before retrying: "+name)
            opts = ["sbatch","--parsable","-J",name,"-p","hx1hdtest","-N1",
                    "--ntasks-per-node="+("16" if gpu else "4"),"--time="+limit,
                    "--output=slurm-%j.out","--error=slurm-%j.err"]
            if gpu:
                opts += ["--gres=dcu:1"]
            if dependencies:
                opts += ["--dependency=afterok:"+":".join(dependencies), "--kill-on-invalid-dep=yes"]
            opts += ["run.slurm",tag,arm]
            intent.write_text(json.dumps(opts))
            raw = subprocess.check_output(opts,text=True).strip()
            job = raw.split(";")[0]
            if not job.isdigit():
                raise RuntimeError("unexpected scheduler receipt "+repr(raw))
            tmp = receipt.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(id=job,name=name,argv=opts,slurm=raw),indent=2))
            tmp.replace(receipt)
            print(name,job,flush=True)
            return job
        gate = one("gate","ALL","01:00:00")
        if action=="submit":
            receipt = json.loads((here/"receipts/preflight.json").read_text())
            if not receipt.get("passed") or not receipt.get("exact_continuous_resume") or set(receipt["arms"])!=set(ARMS):
                raise ValueError("hardware preflight not passed")
            ids = [one("arm",arm,"04:10:00",[gate]) for arm in ARMS]
            one("report","ALL","01:00:00",ids,gpu=False)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action",choices=("freeze","gate","submit"))
    action=p.parse_args().action
    if action=="freeze":
        freeze()
    else:
        submit(action)
