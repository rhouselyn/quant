"""Freeze and replay every frozen Q3 account on its shared, previously read history."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd


ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
OUT = ROOT/"outputs/p6_dec_history_v1/long/a002"
PARENT = ROOT/"outputs/p6_dec_design_v1/long/a001"
WORKER = ROOT/"outputs/research_worker_v1"
SOURCE = OUT/"source"
JOB = "p6dec_long_history_a002_all"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def write(p,value):
    tmp = p.with_suffix(p.suffix+".part")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(p)


def precise_tiebreak(source):
    old = '    if not fit2.success:\n        raise ValueError(f"ES tie break failed: {fit2.message}")'
    new = '''    if not fit2.success:
        # The default primary HiGHS tolerance can hand the secondary LP an
        # unattainable objective cap. Re-estimate the same primary optimum and
        # its primal loss, with tolerances tighter than the secondary LP.
        precise = {"primal_feasibility_tolerance":1e-10,"dual_feasibility_tolerance":1e-10}
        fit = linprog(c,A_ub=a,b_ub=bound,A_eq=total,b_eq=[.5],
                      bounds=list(zip(lower,upper)),method="highs-ds",options=precise)
        if not fit.success:
            raise RuntimeError(f"Primary ES precision retry: {fit.message}")
        loss = -r[:,10:]@fit.x[:10]
        if arm != "ES_B_ONLY":
            loss -= .05*r[:,:10].sum(axis=1)
        feasible_cost = fit.x[10] + np.maximum(loss-fit.x[10],0).sum()/(.4*k) + .001*np.abs(fit.x[:10]-prior[10:]).sum()
        if abs(feasible_cost-fit.fun)>1e-8:
            raise AssertionError("Primary ES primal loss inconsistent with solver")
        rhs = np.r_[bound,feasible_cost+1e-10,np.full(10,.05),np.full(10,-.05)]
        for presolve in (False, True):
            fit2 = linprog(np.r_[np.zeros(n),np.ones(10)],A_ub=a2,b_ub=rhs,
                A_eq=np.c_[total,np.zeros((1,10))],b_eq=[.5],
                bounds=[*zip(lower,upper),*[(0,None)]*10],method="highs-ds",
                options={**precise,"presolve":presolve})
            if fit2.success:
                break
        if not fit2.success:
            raise RuntimeError(f"Secondary ES precision retry: {fit2.message}")
        if c@fit2.x[:n] > feasible_cost+2e-9:
            raise AssertionError("Secondary ES left the primary optimal face")
        print("Recovered ES tie-break at tighter numerical precision",arm,"scenarios",k,flush=True)'''
    assert source.count(old)==1
    return source.replace(old,new)


def adapt(source):
    """Patch only phase I/O, provenance, calendar check and reporting on the signed implementation."""
    changes = [
        ("standard_v1/snapshots/validation", "standard_v1/snapshots/history"),
        ('"validation/L20.parquet"', '"test/L20.parquet"'),
        ("a001/validation_orders.parquet","a001/test_orders.parquet"),
        ("a001/validation_weeks.parquet","a001/test_weeks.parquet"),
        ('MODEL / "validation.parquet"', 'MODEL / "test.parquet"'),
        ('assert lock["validation_scores_sha256"] == digest(root / scorefile)',
         'receipt = json.loads((root/scorefile.with_suffix(".json")).read_text(encoding="utf8"))\n'
         '        assert receipt["stage"] == "test" and receipt["scores_sha256"] == digest(root/scorefile)\n'
         '        assert receipt["lock_sha256"] == digest(root/lockfile)\n'
         '        assert receipt["snapshot_id"] == json.loads((root/SNAP/"manifest.json").read_text(encoding="utf8"))["snapshot_id"]\n'
         '        assert all(receipt["checkpoint_sha256"][str(e)] == lock["checkpoint_sha256"][str(e)] for e in lock["long_epochs"])'),
        ('assert frame.date.nunique()==153',
         'matched = pd.DatetimeIndex(archived.index.get_level_values("date").unique()).sort_values()\n'
         '    assert len(matched) == 295 and matched.equals(pd.DatetimeIndex(sorted(roster.date.unique())))\n'
         '    assert matched[0] == pd.Timestamp("2021-01-08") and matched[-1] == pd.Timestamp("2026-10-09")\n'
         '    frame = frame[frame.date.isin(matched)]\n'
         '    assert matched.equals(pd.DatetimeIndex(sorted(frame.date.unique())))'),
        ('    w = pd.DataFrame(weekly)','    w = pd.DataFrame(weekly).assign(book="L20",phase="test").merge(\n'
         '        frame[["date","entry_at","exit_at"]].drop_duplicates(),on="date",validate="many_to_one")'),
        ('dict(stage="validation",weeks=153','dict(stage="test",weeks=295'),
        ("matches original validation proxy", "matches original history proxy"),
        ('historical_replay_authorized_by_receipt=False','descriptive_previously_read_history=True'),
    ]
    for a,b in changes:
        if source.count(a)!=1:
            raise RuntimeError(f"Frozen parent differs at {a}")
        source = source.replace(a,b)
    return source


def prepare():
    import durable_research_worker as worker
    jobs_path = OUT/"jobs.json"
    if jobs_path.exists():
        worker.publish_job(WORKER,read(jobs_path)[0])
        return
    SOURCE.mkdir(parents=True,exist_ok=True)
    parent = PARENT/"source/scripts/p6_dec_long.py"
    assert sha(parent)==read(PARENT/"input_manifest.json")["files"][str(parent)]
    parent_receipt = PARENT/"replay/q3_complete.json"
    protocol = PARENT/"source/research_20261210_p6_dec_queue_protocol.md"
    shutil.copy2(Path(__file__),SOURCE/Path(__file__).name)
    changed = SOURCE/"p6_dec_long_history.py"
    validation = SOURCE/"p6_dec_long_validation.py"
    stable = precise_tiebreak(parent.read_text(encoding="utf8"))
    validation.write_text(stable,encoding="utf8")
    changed.write_text(adapt(stable),encoding="utf8")
    sys.path.insert(0,str(SOURCE))
    import p6_dec_long_history as core
    import p6_dec_long_validation
    files = set(core.input_paths(ROOT)) | set(p6_dec_long_validation.input_paths(ROOT))
    files.update([parent,parent_receipt,protocol,changed,validation,SOURCE/Path(__file__).name])
    files.update(PARENT/"replay"/f for f in read(parent_receipt)["files"])
    for seed in range(42,47):
        files.add((ROOT/core.seed_paths(seed)[1]).with_suffix(".json"))
    for path,ref in [(ROOT/core.ROSTER,ROOT/"outputs/hybrid_benchmark_v1/a001/test.json"),
                     (ROOT/core.REFERENCE,ROOT/"outputs/pure_hybrid_rosters_v1/a001/complete.json")]:
        assert read(ref)["files"][path.name]==sha(path)
        files.add(ref)
    proto = OUT/"protocol.json"
    write(proto,dict(phase="previously read test",start="2021-01-08",end="2026-10-09",weeks=295,
        controls=read(parent_receipt)["arms"],validation_parent=str(parent_receipt),select_winner=False,
        fees=[10,30],capital="full initial capital, long-only, start from cash, failed open sits in cash",
        reporting="original frozen policies on B0 pure-long parent calendar; omit two unmatched P6-only dates",
        supersedes="p6dec_long_history_a001_all",change="Retry primary and secondary LP with tighter primal/dual numerical precision only when parent secondary LP fails; replay all validation arms first and compare original data."))
    files.add(proto)
    manifest = OUT/"input_manifest.json"
    write(manifest,dict(files={str(p):sha(p) for p in sorted(files)},python=sys.version,
          versions={k:importlib.metadata.version(k) for k in ("numpy","pandas","scipy","scikit-learn","pyarrow")}))
    job = dict(id=JOB,attempt="p6-dec-long-history-a002",priority=42,resource="cpu",
           cwd=str(SOURCE),hash_manifest=str(manifest),resume_safe=True,needs_states=["p6dec_long_a001_long"],
           outputs=[str(OUT/"accepted.json"),str(OUT/"q3_weeks.parquet"),str(OUT/"q3_metrics.parquet")],
           env=dict(QUANT_PROJECT_ROOT=str(ROOT),OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"),
           commands=[[sys.executable,"-B","-u",str(SOURCE/Path(__file__).name),"execute"]])
    worker.validate_jobs(worker.original.scan_jobs(WORKER)+[job])
    write(jobs_path,[job])
    worker.publish_job(WORKER,job)


def execute():
    import p6_dec_long_history as core
    import p6_dec_long_validation as validation
    print("Comparing validation after conditional numerical retry against frozen outputs",flush=True)
    validation.run(ROOT,OUT/"validation_check")
    equality = {}
    for name in read(PARENT/"replay/q3_complete.json")["files"]:
        actual = pd.read_parquet(OUT/"validation_check"/name)
        previous = pd.read_parquet(PARENT/"replay"/name)
        pd.testing.assert_frame_equal(actual,previous,check_exact=False,atol=1e-12,rtol=0)
        equality[name] = len(actual)
    write(OUT/"validation_parity.json",dict(atol=1e-12,rtol=0,matched_rows=equality))
    print("Replaying all ten previously frozen long arms",flush=True)
    core.run(ROOT,OUT)
    receipt = read(OUT/"q3_complete.json")
    for name,signature in receipt["files"].items():
        assert sha(OUT/name)==signature
    weeks = pd.read_parquet(OUT/"q3_weeks.parquet")
    assert len(weeks)==5900 and not weeks.duplicated(["date","arm","fee"]).any()
    assert weeks.groupby(["arm","fee"]).date.nunique().eq(295).all() and set(weeks.arm)==set(core.ARMS)
    np.testing.assert_allclose(weeks.a_net+weeks.b_net,weeks.net,atol=1e-12,rtol=0)
    metrics = pd.read_parquet(OUT/"q3_metrics.parquet")
    assert len(metrics[metrics.period.eq("all")])==20
    write(OUT/"accepted.json",dict(weeks=295,rows=len(weeks),from_date=str(weeks.date.min().date()),
        to_date=str(weeks.date.max().date()),unmatched_dates_excluded=["2026-10-16","2026-10-23"],
        all_arms=receipt["arms"],fees_bps=receipt["fees_bps"],phase="previously read history",
        replay_receipt=sha(OUT/"q3_complete.json"),files=receipt["files"],book="L20",
        b0_ledger_and_sleeve_sum_atol=1e-12,validation_parity=sha(OUT/"validation_parity.json")))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["publish","execute"])
    args = parser.parse_args()
    (prepare if args.action=="publish" else execute)()
