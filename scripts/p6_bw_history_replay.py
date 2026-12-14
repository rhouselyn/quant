"""Replay the nine frozen BW seed42 members on the registered mature history."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
import yaml


ROOT = Path.cwd()
PARENT = Path("/public/home/houselyn/quant-p6-dec-20261211-a004")
ARMS = ("A","T1","T2","E64","E128","Q32MATH","Q40","F416","F421")


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def sha(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def note(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def member(arm):
    run = PARENT/"runs"/f"research_DEC_{arm}_F0_s42_a1"
    lock = PARENT/"products"/arm/"selection/lock.json"
    score = ROOT/"scores"/arm/"history.parquet"
    return run,lock,score


def activate(arm):
    src = PARENT/("market" if arm in ("A","T1","T2") else "width")
    dirs = [str(src/"src"),str(src/"scripts")]
    sys.path[:0] = dirs
    os.environ["PYTHONPATH"] = os.pathsep.join(dirs)
    os.environ["P6_DEC_ARM"] = arm
    return src


def verify(arm, score_required=False):
    run, lock, score = member(arm)
    inputs = read(ROOT/"registered.json")
    expected = inputs["arms"][arm]["lock"]
    data = read(lock)
    assert sha(lock)==expected and data["seed"]==42 and data["budget"]==8 and data["validation_weeks"]==153
    assert data["validation_scores_sha256"]==inputs["arms"][arm]["validation"]
    assert data["config_sha256"]==sha(run/"config.yaml") and data["preprocessing_sha256"]==sha(run/"preprocessing.json")
    for e in data["epochs"]:
        assert sha(run/f"epoch_{e}.pt")==data["checkpoint_sha256"][str(e)]
    if score_required:
        meta = read(score.with_suffix(".json"))
        assert (meta["stage"],meta["epochs"],meta["snapshot_id"])==("test",data["epochs"],inputs["snapshot_id"])
        assert meta["lock_sha256"]==expected and meta["scores_sha256"]==sha(score)
        assert meta["config_sha256"]==data["config_sha256"] and meta["preprocessing_sha256"]==data["preprocessing_sha256"]
        assert meta["checkpoint_sha256"]==data["checkpoint_sha256"]
    return data


def score_one(arm):
    src = activate(arm)
    from importlib.metadata import version
    assert version("torch")=="2.5.1+das.opt1.dtk25042" and torch.version.hip
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    run,lock,score = member(arm)
    data = verify(arm)
    if not score.with_suffix(".json").exists():
        score.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=score.parent) as d:
            tmp=Path(d)/"history.parquet"
            subprocess.run([sys.executable,"-B","-u",str(src/"scripts/score_dataset_standard.py"),"test",
                 "--run",str(run),"--snapshot",str(ROOT/"history"),"--lock",str(lock),
                 "--out",str(tmp),"--device","cuda"],check=True)
            assert read(tmp.with_suffix(".json"))["scores_sha256"]==sha(tmp)
            tmp.replace(score)
            tmp.with_suffix(".json").replace(score.with_suffix(".json"))
    verify(arm,True)
    note(ROOT/"receipts"/f"{arm}-history.json",dict(arm=arm,seed=42,device=torch.cuda.get_device_name(0),
         node=os.environ["SLURMD_NODENAME"],job=os.environ["SLURM_JOB_ID"],lock_sha256=sha(lock),
         long_epochs=data["long_epochs"],short_epochs=data["short_epochs"],raw_scores_sha256=sha(score),
         meta_sha256=sha(score.with_suffix(".json"))))


def replay():
    activate("A")
    import evaluate_dataset_three_year as ev
    from p6_dec_compare import fused_score, table, FEES
    history = ROOT/"history"
    snap = ev.snapshot(history)
    grid, cal, _ = ev.phase_proxy(history,snap,PARENT/"tape/raw_open.parquet",PARENT/"tape/eligibility.parquet",phase="test")
    assert len(cal)==297 and cal.date.min()==pd.Timestamp("2021-01-08") and cal.date.max()==pd.Timestamp("2026-10-23")
    weekly, metrics = [], []
    for arm in ARMS:
        run,lock,score = member(arm)
        data = verify(arm,True)
        cfg = yaml.safe_load((run/"config.yaml").read_text(encoding="utf8"))
        assert cfg.get("p6_dec_arm","A")==arm
        ev.verify_financial_scores(score,run,cfg,data["epochs"])
        end = pd.Timestamp(snap["end_exclusive"]).tz_localize(None).normalize()
        raw = ev.valid_scores(score,ev.TEST_START,end,data["epochs"],cfg)
        legs = [fused_score(raw,data[k+"_epochs"]) for k in ("long","short")]
        panel = ev.score_pair(grid,*legs,cal)
        for book in ("L20","S10","LS50"):
            for fee,borrow in FEES:
                w,_ = ev.run_book(panel,cal,ev.SCOPES[book],fee,borrow)
                assert w.date.equals(cal.date) and np.isfinite(w.net).all()
                keys = dict(arm=arm,seed=42,mode="locked",book=book,fee=fee)
                weekly.append(w.assign(**keys))
                metrics.append(dict(**keys,**ev.metrics(w)))
        print(arm,"history replay complete",flush=True)
    out = ROOT/"report"
    out.mkdir(exist_ok=True)
    frame = pd.concat(weekly,ignore_index=True)
    assert len(frame)==len(ARMS)*6*297 and not frame.duplicated(["arm","book","fee","date"]).any()
    table(out/"weekly.parquet",frame)
    table(out/"metrics.csv",pd.DataFrame(metrics))
    note(out/"complete.json",dict(arms=ARMS,seed=42,weeks=len(cal),rows=len(frame),first=str(cal.date.min()),
         last=str(cal.date.max()),end_exclusive=snap["end_exclusive"],snapshot_id=snap["snapshot_id"],
         files={n:sha(out/n) for n in ("weekly.parquet","metrics.csv")},
         score_receipts={a:sha(ROOT/"receipts"/f"{a}-history.json") for a in ARMS}))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("score","report"))
    ap.add_argument("arm",nargs="?",choices=ARMS)
    args=ap.parse_args()
    if args.stage=="score" and args.arm:
        score_one(args.arm)
    elif args.stage=="report" and not args.arm:
        replay()
    else:
        ap.error("score requires one arm; report covers all arms")
