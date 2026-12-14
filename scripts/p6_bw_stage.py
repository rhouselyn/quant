"""Run one frozen seed42 stage in the BW Slurm attempt directory."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
import yaml


ROOT = Path.cwd()
ARMS = ("A", "T2", "T1", "E64", "E128", "Q32MATH", "Q40", "F416", "F421")
REFS = {"T2": ("A",), "T1": ("A", "T2"), "E64": ("A",), "E128": ("A", "E64"),
        "Q32MATH": ("A",), "Q40": ("Q32MATH",), "F416": ("Q32MATH", "Q40"),
        "F421": ("Q32MATH", "Q40")}
HERE = Path(__file__).resolve()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(arm):
    return ROOT / ("market" if arm in ("A", "T1", "T2") else "width")


def paths(arm):
    here = ROOT / "products" / arm
    return ROOT / "runs" / f"research_DEC_{arm}_F0_s42_a1", here / "validation.parquet", here / "selection/lock.json"


def config(arm):
    return yaml.safe_load((ROOT/"configs"/f"{arm}.yaml").read_text(encoding="utf8"))


def activate(arm):
    os.environ["P6_DEC_ARM"] = arm
    module_dirs = [str(source(arm)/"src"), str(source(arm)/"scripts")]
    sys.path[:0] = module_dirs
    os.environ["PYTHONPATH"] = os.pathsep.join(module_dirs)


def command(path, *args):
    subprocess.run([sys.executable, "-B", "-u", str(path), *map(str, args)], cwd=ROOT, check=True)


def device():
    version = importlib.metadata.version("torch")
    available, count = torch.cuda.is_available(), torch.cuda.device_count()
    if (version != "2.5.1+das.opt1.dtk25042" or not torch.version.hip or
            not available or count != 1):
        keys = ("SLURMD_NODENAME", "SLURM_JOB_GPUS", "ROCR_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
        allocation = {k: os.environ.get(k) for k in keys}
        raise RuntimeError(f"expected one BW, torch={version}, HIP={torch.version.hip}, "
                           f"available={available}, count={count}, allocation={allocation}")
    return dict(torch=version, hip=torch.version.hip, gpu=torch.cuda.get_device_name(0))


def check_support(run):
    ref = read(ROOT / "parent_train_verification.json")
    actual = read(run / "train_verification.json")
    for field in ("n_train_dates", "train_dates_sha256", "available_sha256", "valid_y_sha256", "y_sha256"):
        if actual[field] != ref[field]:
            raise ValueError(f"{run}: parent support differs at {field}")
    if actual["n_train_dates"] != 779:
        raise ValueError("unexpected training calendar")


def state(run):
    return torch.load(run/"training_state.pt", map_location="cpu", weights_only=True)


def check_finite_checkpoint(run, epochs):
    st = state(run)
    assert st["completed_epochs"] == epochs and len(st["cuda_rng"]) == 1
    assert all(torch.isfinite(p).all() for p in st["model"].values())
    buffers = [p["momentum_buffer"] for p in st["optimizer"]["state"].values() if "momentum_buffer" in p]
    assert buffers and all(torch.isfinite(x).all() for x in buffers) and any(x.abs().max() > 0 for x in buffers)
    return st


def equal_tree(x, y):
    if isinstance(x, torch.Tensor):
        assert x.dtype == y.dtype and torch.equal(x, y)
    elif isinstance(x, dict):
        assert x.keys() == y.keys()
        for key in x:
            equal_tree(x[key], y[key])
    elif isinstance(x, (list, tuple)):
        assert len(x) == len(y)
        for a, b in zip(x, y):
            equal_tree(a, b)
    else:
        assert x == y


def smoke(arm, folder, phase):
    from quant_mvp.hierarchy_engine import train
    device()
    cfg = config(arm)
    assert cfg["seed"] == 42 and cfg["batch_size"] == 16 and cfg["optimizer"] == "muon"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    epochs = 2 if phase in ("continuous", "resume") else 1
    run = folder / ("resumed" if phase in ("first", "resume") else phase)
    # On the first batch the zero-initialized return heads can leave all routed
    # encoder gradients zero. Check Muon after the heads have also taken a step.
    cfg.update(epochs=epochs, smoke_batches=2)
    train(cfg, run, defer_test=True, device="cuda", resume=run if phase == "resume" else None)
    torch.cuda.synchronize()
    check_support(run)
    check_finite_checkpoint(run, epochs)
    metrics = pd.read_csv(run/"training_metrics.csv")
    assert len(metrics) == epochs and np.isfinite(metrics.loss).all()
    print(f"{arm} {phase} finite loss {metrics.loss.iloc[-1]}, GPU peak {torch.cuda.max_memory_allocated()}", flush=True)


def preflight():
    stamp = device()
    gate = ROOT/"receipts/preflight.json"
    if gate.exists() and read(gate).get("arms") == list(ARMS):
        return
    gate.parent.mkdir(exist_ok=True)
    # Each trial uses the full 580-stock snapshot, two 16-anchor updates and internal validation.
    with tempfile.TemporaryDirectory(prefix="bw-gate-", dir=gate.parent) as temp:
        folder = Path(temp)
        for arm in ARMS:
            for phase in (("continuous", "first", "resume") if arm == "A" else ("single",)):
                command(HERE, "_smoke", arm, str(folder/arm), phase)
        a, b = (state(folder/"A"/f) for f in ("continuous", "resumed"))
        for key in ("identity","model","optimizer","best_model","best_epoch","teacher","requires_grad",
                    "python_rng","numpy_rng","torch_rng","cuda_rng","augmentation_rng"):
            equal_tree(a[key], b[key])
        first = torch.load(folder/"A/continuous/epoch_1.pt", weights_only=True, map_location="cpu")
        assert any(not torch.equal(first[k], v) for k, v in a["model"].items())
    save(gate, dict(passed=True, arms=ARMS, exact_continuous_resume=True, **stamp))


def executed(stage, arm):
    if not read(ROOT/"receipts/preflight.json")["passed"]:
        raise ValueError("device gate did not pass")
    run, scores, lock = paths(arm)
    scores.parent.mkdir(parents=True, exist_ok=True)
    cfg = config(arm)
    assert cfg["epochs"] == 8 and cfg.get("p6_dec_arm", "A") == arm and not cfg.get("smoke_batches")
    scripts = source(arm)/"scripts"
    if stage == "train":
        device()
        ready = (run/"training_state.pt").exists()
        if not ready or state(run)["completed_epochs"] < 8 or not (run/"resources.json").is_file():
            # The frozen driver appends trials.csv under --root. Isolate the per-arm writers.
            shutil.copyfile(ROOT/"base_dev.yaml", scores.parent/"base_dev.yaml")
            command(scripts/"run_weekly_architecture.py", "train", "--root", scores.parent, "--dev-data", ROOT/"train",
                    "--cfg", ROOT/"configs"/f"{arm}.yaml", "--run", run, "--device", "cuda", *(["--resume"] if ready else []))
        check_support(run)
        check_finite_checkpoint(run, 8)
        files = [run/"resources.json", run/"training_state.pt", run/"training_metrics.csv",
                 *(run/f"epoch_{i}.pt" for i in range(1,9))]
    elif stage == "score":
        device()
        if not scores.with_suffix(".json").is_file():
            with tempfile.TemporaryDirectory(dir=scores.parent) as t:
                tmp = Path(t)/scores.name
                command(scripts/"score_dataset_standard.py", "validation", "--run", run, "--snapshot", ROOT/"validation",
                        "--out", tmp, "--device", "cuda")
                assert digest(tmp) == read(tmp.with_suffix(".json"))["scores_sha256"]
                tmp.replace(scores)
                tmp.with_suffix(".json").replace(scores.with_suffix(".json"))
        assert digest(scores) == read(scores.with_suffix(".json"))["scores_sha256"]
        files = [scores, scores.with_suffix(".json")]
    elif stage == "select":
        if not lock.exists():
            command(scripts/"evaluate_dataset_three_year.py", "select", "--run", run, "--snapshot", ROOT/"validation",
                    "--scores", scores, "--out", lock.parent, "--tape", ROOT/"tape/raw_open.parquet",
                    "--eligibility", ROOT/"tape/eligibility.parquet")
        assert read(lock)["validation_scores_sha256"] == digest(scores) and read(lock)["validation_weeks"] == 153
        files = [lock]
    else:
        raise ValueError(stage)
    save(ROOT/"receipts"/f"{arm}-{stage}.json", dict(stage=stage, arm=arm, files={str(p.relative_to(ROOT)):digest(p) for p in files}))


def report():
    import evaluate_dataset_three_year as replay
    import p6_dec_compare as paired
    for arm in ARMS:
        lock = paths(arm)[2]
        receipt = read(ROOT / "receipts" / f"{arm}-select.json")
        if (receipt["arm"] != arm or receipt["stage"] != "select" or
                receipt["files"][str(lock.relative_to(ROOT))] != digest(lock)):
            raise ValueError(f"invalid selection receipt for {arm}")
    grid, calendar, _ = replay.phase_proxy(ROOT/"validation",replay.snapshot(ROOT/"validation"),
            ROOT/"tape/raw_open.parquet", ROOT/"tape/eligibility.parquet", phase="validation")
    paired.member = lambda _out, arm, _seed: paths(arm)
    metrics, results, ledgers = [], [], []
    for arm in ARMS:
        reference = REFS.get(arm, ("A",))[0]
        ledger = paired.ledger(ROOT, arm, 42, grid, calendar, read(paths(reference)[2]))
        ledgers.append(ledger)
        for (mode,book,fee), g in ledger.groupby(paired.KEYS[:-1]):
            metrics.append(dict(arm=arm,mode=mode,book=book,fee=int(fee),**replay.metrics(g.sort_values("date"))))
    out = ROOT/"report"
    out.mkdir(exist_ok=True)
    weekly = pd.concat(ledgers, ignore_index=True)
    for cmp, refs in REFS.items():
        for ref in refs:
            for mode in ("locked", "epoch8", "parent_lock"):
                # A diagnostic contrast must use the same forced window for both operands.
                target = weekly[weekly.arm.eq(cmp) & weekly["mode"].eq(mode)]
                if mode == "parent_lock" and ref != REFS[cmp][0]:
                    continue
                base_mode = "locked" if mode == "parent_lock" else mode
                base = weekly[weekly.arm.eq(ref) & weekly["mode"].eq(base_mode)]
                for (book,fee), subset in target.groupby(["book","fee"]):
                    x = subset.set_index("date").net.sort_index()
                    y = base[base.book.eq(book) & base.fee.eq(fee)].set_index("date").net.sort_index()
                    if not x.index.equals(y.index) or len(x)!=153:
                        raise ValueError("misaligned weekly comparison")
                    d = (x-y).to_numpy()*10000
                    idx = paired.interval(d)
                    lo, hi = np.quantile(d[idx].mean(1),[.025,.975])
                    results.append(dict(candidate=cmp,reference=ref,mode=mode,book=book,fee=int(fee),
                                        mean_bps=d.mean(),lo_bps=lo,hi_bps=hi))
    paired.table(out/"weekly.parquet", weekly)
    paired.table(out/"metrics.csv", pd.DataFrame(metrics))
    paired.table(out/"paired.csv", pd.DataFrame(results))
    save(out/"complete.json", dict(weeks=153, arms=ARMS, seed=42,
             files={n:digest(out/n) for n in ("weekly.parquet","metrics.csv","paired.csv")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preflight", "_smoke", "train", "score", "select", "report"))
    parser.add_argument("arm", choices=(*ARMS, "ALL"))
    parser.add_argument("extra", nargs="*")
    args = parser.parse_args()
    if args.stage in ("preflight","report") and args.arm == "ALL":
        activate("A")
        (preflight if args.stage == "preflight" else report)()
    elif args.stage == "_smoke" and args.arm in ARMS and len(args.extra)==2:
        activate(args.arm)
        smoke(args.arm, Path(args.extra[0]), args.extra[1])
    elif args.stage in ("train","score","select") and args.arm in ARMS:
        activate(args.arm)
        executed(args.stage, args.arm)
    else:
        parser.error("preflight and report take ALL; train, score, select take one arm")
