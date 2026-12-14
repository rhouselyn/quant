"""Freeze and register the single-encoder financial-return experiment."""
import ast
import hashlib
import importlib.metadata
import shutil
import sys
from pathlib import Path

import durable_research_worker as worker

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
WORKER = OUTPUT / "research_worker_v1"
OUT = OUTPUT / "single_p6_returns_v1/a001"
SOURCE = OUT / "source"
RUN = OUTPUT / "p6_muon_seeds_v1/seed42/runs/research_P6_MUON_SQRELU_F0_s42_a1"
PROTOCOL = ROOT / "docs/research_20261203_single_p6_returns_protocol.md"
BASE = OUTPUT / "dataset_v2"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract_replay():
    pieces = ["import json", "import numpy as np", "import pandas as pd",
              "TZ='Asia/Shanghai'", "KEY=['date','symbol']", "START=pd.Timestamp('2018-01-01')",
              "VAL_END=pd.Timestamp('2021-01-01')", "TEST_START=pd.Timestamp('2021-01-08')"]
    origins = {}
    for module, names in [
        ("eval_dataset_experiments", ["local_time", "dated"]),
        ("evaluate_dataset_three_year", ["opening_matches", "payload_digest", "phase_proxy"]),
        ("eval_weekly_architecture", ["pick_targets", "replay"]),
        ("report_rolling_anchor_seeds", ["independently_calculated"]),
    ]:
        path = ROOT / "scripts" / (module+".py")
        origins[str(path)] = sha(path)
        code = path.read_text(encoding="utf8")
        functions = {n.name: n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)}
        pieces.extend(ast.get_source_segment(code, functions[name]) for name in names)
    (SOURCE / "replay_source.py").write_text("\n\n".join(pieces)+"\n", encoding="utf8")
    return origins


def prepare():
    SOURCE.mkdir(parents=True, exist_ok=True)
    for path in (ROOT/"scripts/single_p6_returns.py", Path(__file__), PROTOCOL):
        shutil.copy2(path, SOURCE)
    shutil.copytree(ROOT/"src/quant_mvp", SOURCE/"quant_mvp", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
                    dirs_exist_ok=True)
    origins = extract_replay()
    reference = OUT / "reference.json"
    worker.write(reference, dict(validation={"10": [.3452203334486201,64.73718452577897,.24038388136667432],
                                             "30": [.14679580603591288,33.39252602519785,.3349371529106251]},
                                 history={"10": [.6001287007095248,100.6434527015689,.24957597656243669],
                                          "30": [.33454515817937347,64.9223190089552,.31956181363183167]}))
    source_files = sorted(p for p in SOURCE.rglob("*") if p.is_file())
    common = source_files + [RUN / n for n in ("config.yaml", "preprocessing.json", "epoch_8.pt")]
    jobs = []
    def stage(name, args, resource, files, outputs, parents):
        manifest = OUT / (name+"_manifest.json")
        worker.write(manifest, dict(attempt="a001", stage=name, python=sys.version, extracted_sources=origins,
                     versions={n: importlib.metadata.version(n) for n in ("torch","numpy","pandas","pyarrow","PyYAML")},
                     files={str(p):sha(p) for p in sorted(set(common+files))}))
        prefix = "single_p6_returns_a001_"
        jobs.append(dict(id=prefix+name, attempt="single-p6-returns-a001", priority=66, resource=resource,
                         cwd=str(SOURCE), hash_manifest=str(manifest), resume_safe=True,
                         commands=[[sys.executable, "-B", "-u", str(SOURCE/"single_p6_returns.py"), *args]],
                         needs_states=[prefix+p for p in parents], outputs=[str(OUT/p) for p in outputs],
                         env=dict(QUANT_PROJECT_ROOT=str(ROOT), PYTHONPATH=str(SOURCE), PYTHONDONTWRITEBYTECODE="1",
                                  OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")))
    stage("preflight", ["preflight"], "cpu", [], ["preflight.json"], [])
    inputs = {}
    for phase in ("train","validation","history"):
        raw = BASE/("snapshots/BQ_F0_r2" if phase=="train" else "standard_v1/snapshots/"+phase)
        inputs[phase] = [raw/n for n in ("manifest.json","weekly.parquet","market_features.csv","universe.csv")]
    stage("gpu_probe", ["gpu_probe"], "gpu", inputs["train"], ["gpu_probe/index.json"], ["preflight"])
    stage("encode_train", ["export","train"], "gpu", inputs["train"], ["train/index.json"], ["gpu_probe"])
    stage("fit", ["fit"], "cpu", [BASE/"snapshots/BQ_F0_r2/labels.parquet"], ["fit.json"], ["encode_train"])
    for phase, previous, marker in (("validation", "fit", "validation_lock.json"), ("history","validation","complete.json")):
        raw = BASE/"standard_v1/snapshots"/phase
        code = "encode_"+phase
        stage(code, ["export",phase], "gpu", inputs[phase], [phase+"/index.json"], [previous])
        files = [*inputs[phase], raw/"labels.parquet",raw/"sessions.parquet", reference,
                 BASE/"replay_inputs_full/raw_open.parquet",BASE/"replay_inputs_full/eligibility.parquet"]
        stage(phase, ["evaluate",phase], "cpu", files, [marker], [code])
    worker.validate_jobs(worker.original.scan_jobs(WORKER)+jobs)
    worker.write(OUT/"jobs.json", jobs)


if __name__ == "__main__":
    if not (OUT/"jobs.json").exists():
        prepare()
    for job in worker.read(OUT/"jobs.json"):
        worker.publish_job(WORKER, job)
    print(OUT/"jobs.json", flush=True)
