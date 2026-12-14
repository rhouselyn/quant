"""Publish immutable CPU stages to the existing system-hosted research worker."""
import ast
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import sys
from pathlib import Path

import durable_research_worker as worker

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
WORKER = ROOT / "outputs/research_worker_v1"
PROTOCOL = ROOT / "docs/research_20261202_rank_risk_protocol.md"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def register(attempt, reuse_fit=None):
    assert re.fullmatch("a[0-9]{3}", attempt)
    assert reuse_fit is None or re.fullmatch("a[0-9]{3}", reuse_fit)
    out = ROOT / "outputs/rank_risk_v1" / attempt
    source = out / "source"
    jobs_path = out / "jobs.json"
    if not jobs_path.exists():
        source.mkdir(parents=True, exist_ok=False)
        parts = ["import os, json, math", "from pathlib import Path", "import numpy as np",
                 "import pandas as pd", "import torch", "from torch import nn",
                 'ELIG_DIR = Path(os.environ["QUANT_PROJECT_ROOT"]) / "data/margin_eligibility"']
        functions = {"r1111_common": ["BOOTSTRAP_SEED"], "skipfill_short": ["load_eligibility"],
                     "directional_2018_experiment": ["groups_for"], "directional_three_seed": ["standard_scores", "stock_inputs"],
                     "attention_followup": ["LegPool"], "eval_weekly_architecture": ["pick_targets", "replay"],
                     "report_rolling_anchor_seeds": ["independently_calculated"], "replay_kit_risk": ["tail_mean", "paired"]}
        originals = {}
        for module, names in functions.items():
            file = SCRIPTS / (module + ".py")
            code = file.read_text(encoding="utf8")
            originals[str(file)] = sha(file)
            nodes = {getattr(n, "name", None): n for n in ast.parse(code).body}
            nodes.update({n.targets[0].id:n for n in ast.parse(code).body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)})
            parts.extend(ast.get_source_segment(code, nodes[name]) for name in names)
        (source / "rank_risk_parent.py").write_text("\n\n".join(parts)+"\n", encoding="utf8")
        shutil.copy2(SCRIPTS / "run_rank_risk.py", source)
        shutil.copy2(Path(__file__), source)
        shutil.copy2(PROTOCOL, source)
        manifest = ROOT / "docs/evidence/20261123_combination_baseline/manifest.json"
        ref = json.loads(manifest.read_text(encoding="utf8"))
        assert sha(manifest) == "09f2528b8cc6d21d4a2895c8476dcd12e9c5b07fa084c17e6380aad25888e8f8"
        for rel, expected in ref["files"].items():
            assert sha(ROOT / rel) == expected, rel
        o = ROOT / "outputs"
        data = o / "dataset_v2/snapshots/BQ_F0_r2"
        roster = o / "bce_old_roster_vectors_v1"
        paths = [*source.iterdir(), manifest, roster / "dates.json", o / "bce_resample_low_grid_v1/training_loss.csv",
                 o / "bce_final_audit_v1/complete_calendar_signals.csv", o / "p6_linear_frozen_bce_v1/weekly.parquet",
                 data / "weekly.parquet", data / "labels.parquet", data / "manifest.json",
                 *(ROOT / "data/margin_eligibility").glob("*Q*.json")]
        previous_job = None
        if reuse_fit:
            prev = out.parent / reuse_fit
            previous_job = f"rank_risk_{reuse_fit}_train"
            assert worker.read(WORKER / "queue/state" / (previous_job + ".json"))["state"] == "done"
            assert sha(prev / "training_state.pt") == worker.read(prev / "fit.json")["model_sha"]
            assert sha(prev / "validation_calendar.csv") == worker.read(prev / "preflight.json")["calendar_sha"]
            for name in ("preflight.json", "validation_calendar.csv", "fit.json", "training_state.pt"):
                shutil.copy2(prev / name, out / name)
                paths.append(out / name)
            paths.append(prev / "manifest.json")
        for seed in (42,43,44):
            paths.extend([roster / f"old_s{seed}_data.npz", o / "directional_2018" / ("features.npz" if seed==42 else f"features_s{seed}.npz"),
                          o / f"bce_resample_low_grid_v1/fixed_5_{seed}.pt"])
        for phase in ("validation", "test"):
            folder = o / f"p6_muon_linear_seeds_v1/orders/{phase}/P6_MUON_SQRELU_linear"
            paths.extend(folder / name for name in ("L20.parquet","S10.parquet","ranks.parquet"))
        identity = out / "manifest.json"
        worker.write(identity, dict(attempt=attempt, python=sys.version,
                     versions={s:importlib.metadata.version(s) for s in ("numpy","pandas","pyarrow","torch")},
                     files={str(p):sha(p) for p in paths}, source_provenance=originals,
                     reused_fit=reuse_fit, registered_baseline_files_verified=len(ref["files"])))
        jobs = []
        for stage, outputs in (("preflight", ["preflight.json", "validation_calendar.csv"]),
                               ("train", ["training_state.pt", "fit.json"]), ("validation", ["selection.json", "validation_metrics.csv"]),
                               ("history", ["test_metrics.csv", "complete.json"])):
            if previous_job and stage in ("preflight", "train"):
                continue
            job = dict(id=f"rank_risk_{attempt}_{stage}", priority=62, attempt="rank-risk-"+attempt,
                       resource="cpu", cwd=str(source), hash_manifest=str(identity), resume_safe=True,
                       commands=[[sys.executable, "-B", "-u", str(source/"run_rank_risk.py"), stage]],
                       needs_states=[jobs[-1]["id"]] if jobs else ([previous_job] if previous_job else []),
                       outputs=[str(out / p) for p in outputs],
                       env=dict(QUANT_PROJECT_ROOT=str(ROOT), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1"))
            jobs.append(job)
        worker.validate_jobs(worker.original.scan_jobs(WORKER) + jobs)
        worker.write(jobs_path, jobs)
    jobs = worker.read(jobs_path)
    for job in jobs:
        worker.publish_job(WORKER, job)
    print(jobs_path, flush=True)


if __name__ == "__main__":
    register(*sys.argv[1:])
