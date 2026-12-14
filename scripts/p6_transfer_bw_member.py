"""Train and score a registered P6 transfer member on one BW device."""
import argparse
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
PARENT = Path("/public/home/houselyn/quant-p6-dec-20261211-a004")
HISTORY = PARENT.parent / "quant-p6-history-20261211-a001/history"
GATE_SEEDS = {"T2": 43, "F432": 43, "SERIAL_ID": 45}
sys.path.insert(0, str(PARENT))
import p6_bw_stage as bw

# Reuse the father's support and architecture modules in place. Its command()
# changes cwd to ROOT, so use a separate launcher for this attempt's writes.
bw.ROOT = PARENT


def call(script, *args):
    subprocess.run([sys.executable, "-B", "-u", str(script), *map(str, args)],
                   cwd=ROOT, check=True)


def smoke(arm, cfg, directory, phase):
    from quant_mvp.hierarchy_engine import train
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    epochs = 1 if phase == "first" else 2
    run = directory / ("continuous" if phase == "continuous" else "resumed")
    train(dict(cfg, epochs=epochs, smoke_batches=2), run, defer_test=True, device="cuda",
          resume=run if phase == "resume" else None)
    torch.cuda.synchronize()
    bw.check_support(run)
    state = bw.check_finite_checkpoint(run, epochs)
    metrics = pd.read_csv(run / "training_metrics.csv")
    assert len(metrics) == epochs and np.isfinite(metrics.loss).all()
    model = state["model"]
    if arm in ("SERIAL_ID", "F432"):
        for layer in range(cfg["n_layers"]):
            key = f"encoder.blocks.{layer}.ffn."
            if arm == "F432":
                assert tuple(model[key+"0.weight"].shape) == (432, 128)
            else:
                assert tuple(model[key+"first.weight"].shape) == (192, 128)
                assert tuple(model[key+"second.weight"].shape) == (192, 192)
    print(f"{arm} {phase} passed at epoch {epochs}", flush=True)


def gate(arm, seed, config, receipt, stamp):
    assert seed == GATE_SEEDS[arm]
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=receipt.parent) as temp:
        work = Path(temp)
        for phase in ("continuous", "first", "resume"):
            call(Path(__file__).resolve(), "_smoke", arm, seed, work, phase)
        a, b = (bw.state(work / x) for x in ("continuous", "resumed"))
        for key in ("identity", "model", "optimizer", "best_model", "best_epoch",
                    "teacher", "requires_grad", "python_rng", "numpy_rng", "torch_rng",
                    "cuda_rng", "augmentation_rng"):
            bw.equal_tree(a[key], b[key])
    bw.save(receipt, dict(passed=True, exact_continuous_resume=True, arm=arm, seed=seed,
                          config_sha256=bw.digest(config), **stamp))


def score(run, output, snapshot, stage, script, lock=None):
    from score_dataset_standard import verify_financial_scores
    meta = output.with_suffix(".json")
    if not meta.exists():
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            temporary = Path(temp) / output.name
            call(script, stage, "--run", run, "--snapshot", snapshot,
                 "--out", temporary, "--device", "cuda", *(("--lock", lock) if lock else ()))
            assert bw.read(temporary.with_suffix(".json"))["scores_sha256"] == bw.digest(temporary)
            temporary.replace(output)
            temporary.with_suffix(".json").replace(meta)
    epochs = bw.read(lock)["epochs"] if lock else list(range(1, 9))
    cfg = yaml.safe_load((run/"config.yaml").read_text(encoding="utf8"))
    verify_financial_scores(output, run, cfg, epochs)
    values = bw.read(meta)
    assert values["snapshot_id"] == bw.read(snapshot / "manifest.json")["snapshot_id"]
    assert values["stage"] == stage and values["lock_sha256"] == (bw.digest(lock) if lock else None)


def replay_member(folder, run, lock, cfg, arm, seed):
    import evaluate_dataset_three_year as ev
    from p6_dec_compare import FEES, fused_score, table
    rows = []
    for name, snapshot, expected in (("validation", PARENT/"validation", 153),
                                     ("test", HISTORY, 297)):
        snap = ev.snapshot(snapshot)
        grid, cal, _ = ev.phase_proxy(snapshot, snap, PARENT/"tape/raw_open.parquet",
                                      PARENT/"tape/eligibility.parquet", phase=name)
        assert len(cal) == expected
        start = ev.START if name == "validation" else ev.TEST_START
        end = ev.TEST_START if name == "validation" else pd.Timestamp(snap["end_exclusive"]).tz_localize(None).normalize()
        score_path = folder / ("validation.parquet" if name == "validation" else "history.parquet")
        epochs = list(range(1,9)) if name == "validation" else lock["epochs"]
        raw = ev.valid_scores(score_path, start, end, epochs, cfg)
        panel = ev.score_pair(grid, fused_score(raw, lock["long_epochs"]),
                              fused_score(raw, lock["short_epochs"]), cal)
        for fee, borrow in FEES:
            for book in ("L20", "S10", "LS50"):
                w, _ = ev.run_book(panel, cal, ev.SCOPES[book], fee, borrow)
                assert w.date.equals(cal.date) and np.isfinite(w.net).all()
                rows.append(w.assign(arm=arm, seed=seed, phase=name, book=book,
                                     fee=fee, mode="locked"))
    table(folder/"weekly.parquet", pd.concat(rows, ignore_index=True))


def member(arm, seed, config, cfg, receipt, stamp):
    gate = bw.read(receipt)
    assert gate["passed"] and gate["exact_continuous_resume"] and gate["arm"] == arm
    assert gate["config_sha256"] == bw.digest(ROOT/"configs"/f"{arm}-{GATE_SEEDS[arm]}.yaml")
    folder = ROOT/"members"/f"{arm}-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    scripts = bw.source(arm)/"scripts"
    run = folder/"runs"/f"research_DEC_{arm}_F0_s{seed}_a1"
    saved = run/"training_state.pt"
    if not saved.exists() or bw.state(run)["completed_epochs"] < 8 or not (run/"resources.json").exists():
        if run.exists() and not saved.exists():
            # Preserve interrupted initialization even when there is no first committed epoch.
            run.rename(run.with_name(run.name+f".uncommitted-{os.getpid()}"))
        shutil.copyfile(PARENT/"base_dev.yaml", folder/"base_dev.yaml")
        call(scripts/"run_weekly_architecture.py", "train", "--root", folder, "--dev-data",
             PARENT/"train", "--cfg", config, "--run", run, "--device", "cuda",
             *(("--resume",) if saved.exists() else ()))
    bw.check_finite_checkpoint(run, 8)
    bw.check_support(run)
    assert yaml.safe_load((run/"config.yaml").read_text(encoding="utf8")) == cfg
    val = folder/"validation.parquet"
    score(run, val, PARENT/"validation", "validation", scripts/"score_dataset_standard.py")
    lock_path = folder/"selection/lock.json"
    if not lock_path.exists():
        call(scripts/"evaluate_dataset_three_year.py", "select", "--run", run, "--snapshot",
             PARENT/"validation", "--scores", val, "--out", lock_path.parent,
             "--tape", PARENT/"tape/raw_open.parquet", "--eligibility", PARENT/"tape/eligibility.parquet")
    lock = bw.read(lock_path)
    assert (lock["seed"], lock["budget"], lock["validation_weeks"]) == (seed, 8, 153)
    assert lock["validation_scores_sha256"] == bw.digest(val)
    assert lock["config_sha256"] == bw.digest(run/"config.yaml")
    assert lock["preprocessing_sha256"] == bw.digest(run/"preprocessing.json")
    hist = folder/"history.parquet"
    score(run, hist, HISTORY, "test", scripts/"score_dataset_standard.py", lock_path)
    replay_member(folder, run, lock, cfg, arm, seed)
    outputs = [val, val.with_suffix(".json"), hist, hist.with_suffix(".json"), lock_path,
               folder/"weekly.parquet", run/"resources.json", run/"training_state.pt",
               run/"config.yaml", run/"preprocessing.json", run/"training_metrics.csv",
               *(run/f"epoch_{e}.pt" for e in range(1,9))]
    bw.save(folder/"complete.json", dict(arm=arm,seed=seed,job=os.environ["SLURM_JOB_ID"],
            node=os.environ["SLURMD_NODENAME"],config_sha256=bw.digest(config),
            long_epochs=lock["long_epochs"],short_epochs=lock["short_epochs"],
            files={f.relative_to(folder).as_posix():bw.digest(f) for f in outputs}, **stamp))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("gate", "_smoke", "member"))
    parser.add_argument("arm", choices=tuple(GATE_SEEDS))
    parser.add_argument("seed", type=int)
    parser.add_argument("extra", nargs="*")
    args = parser.parse_args()
    arm, seed = args.arm, args.seed
    assert GATE_SEEDS[arm] <= seed <= 46
    bw.activate(arm)
    config = ROOT/"configs"/f"{arm}-{seed}.yaml"
    cfg = yaml.safe_load(config.read_text(encoding="utf8"))
    assert (cfg["p6_dec_arm"], cfg["seed"], cfg["epochs"], cfg["batch_size"], cfg["optimizer"]) == (arm, seed, 8, 16, "muon")
    stamp = bw.device()
    receipt = ROOT/"receipts"/f"gate-{arm}.json"
    if args.action == "gate":
        gate(arm, seed, config, receipt, stamp)
    elif args.action == "_smoke":
        smoke(arm, cfg, Path(args.extra[0]), args.extra[1])
    else:
        member(arm, seed, config, cfg, receipt, stamp)
