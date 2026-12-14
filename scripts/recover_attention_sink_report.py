"""Publish a report-only recovery for the completed a004 attention-sink scores."""
import shutil
import sys
from pathlib import Path

import run_attention_sink_experiment as sink

OUT = sink.ATTEMPT.parent/"a005"
SOURCE = OUT/"source"


def check():
    import pandas as pd
    sys.path[:0] = [str(sink.SOURCE/"src"),str(sink.SOURCE/"scripts")]
    from evaluate_dataset_three_year import dated,phase_proxy,run_book,score_pair,snapshot
    from quant_mvp.financial_scoring import fuse_probability_epochs
    for phase,folder in (("validation","validation"),("test","history")):
        directory = sink.STANDARD/folder
        base,days,_ = phase_proxy(directory,snapshot(directory),sink.TAPE,sink.TAPE.with_name("eligibility.parquet"),phase=phase)
        days = days.iloc[:1]
        for spec in sink.read(sink.ATTEMPT/"specs.json"):
            path = spec["validation_scores" if phase=="validation" else "test_scores"]
            date = days.date.iloc[0]
            scores = dated(pd.read_parquet(path,filters=[("date","=",str(date.date()))]))
            lock = sink.read(spec["lock"])
            fused = [fuse_probability_epochs(scores,lock[k]) for k in ("long_epochs","short_epochs")]
            frame = score_pair(base[base.date.eq(date)],*fused,days)
            week = run_book(frame,days,sink.BOOKS["LS50"],10,.0835)[0]
            assert len(week)==1 and week.net.notna().all()
    sink.write(OUT/"ready.json",dict(real_book_phase_spec_smokes=12))


def publish():
    import durable_research_worker as worker
    jobs_path = OUT/"jobs.json"
    if not jobs_path.exists():
        SOURCE.mkdir(parents=True,exist_ok=False)
        for path in (Path(__file__),Path(sink.__file__),sink.ROOT/"docs/research_20261203_attention_sink_report_recovery.md"):
            shutil.copy2(path,SOURCE)
        paths = [*SOURCE.iterdir(),sink.MANIFEST,*[sink.ATTEMPT/f for f in ("specs.json","history_complete.json","validation_locks.json")]]
        for s in sink.read(sink.ATTEMPT/"specs.json"):
            paths += [Path(s["lock"]),Path(s["run"])/"training_metrics.csv"]
            for phase in ("test_scores","validation_scores"):
                p = Path(s[phase])
                paths += [p,p.with_suffix(".json")]
        manifest = sink.read(sink.MANIFEST)
        manifest["files"].update({str(p):sink.sha(p) for p in paths})
        manifest["attempt"] = "attention-sink-report-a005"
        sink.write(OUT/"manifest.json",manifest)
        previous = "attention_sink_a004_history"
        jobs = []
        for stage,product in (("preflight","ready.json"),("report","report/complete.json")):
            job = dict(id="attention_sink_a005_"+stage,attempt="attention-sink-report-a005",cwd=str(SOURCE),
                       resource="cpu",hash_manifest=str(OUT/"manifest.json"),priority=267,resume_safe=True,
                       needs_states=[previous],outputs=[str(OUT/product)],
                       commands=[[str(sink.JOB_PYTHON),"-B","-u",str(SOURCE/Path(__file__).name),stage]],
                       env=dict(QUANT_PROJECT_ROOT=str(sink.ROOT),PYTHONDONTWRITEBYTECODE="1"))
            jobs.append(job)
            previous=job["id"]
        worker.validate_jobs(worker.original.scan_jobs(sink.QUEUE.parent)+jobs)
        sink.write(jobs_path,jobs)
    for job in sink.read(jobs_path):
        worker.publish_job(sink.QUEUE.parent,job)
    print(jobs_path)


if __name__=="__main__":
    {"publish":publish,"preflight":check,"report":lambda:sink.report(OUT/"report","attention-sink-report-a005")}[sys.argv[1]]()
