"""Run the P6 SELF branch normalization ablation in the durable research queue."""
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
OUT = ROOT / "outputs/p6_self_norm_v1/a001"
SOURCE = OUT / "source"
PARENT = ROOT / "outputs/dyt_cs_followup_v1"
WORKER = ROOT / "outputs/research_worker_v1"
DATA = ROOT / "outputs/dataset_v2"
TRAIN = DATA / "snapshots/BQ_F0_r2"
VAL = DATA / "standard_v1/snapshots/validation"
TAPE = DATA / "replay_inputs_full/raw_open.parquet"
ELIG = TAPE.with_name("eligibility.parquet")
RUN = OUT / "runs/research_DYT_SELF_NORM_F0_s42_a1"
CFG = OUT / "candidate.yaml"
SCORES = OUT / "validation.parquet"
LOCK = OUT / "selection/lock.json"
CONTROL = OUT / "control.json"
if Path(__file__).resolve().parent == SOURCE.resolve():
    sys.path[:0] = [str(SOURCE / "src"), str(SOURCE / "scripts")]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path, operation):
    tmp = path.with_name("partial_" + path.name)
    operation(tmp)
    tmp.replace(path)


def note(path, value):
    save(path, lambda tmp: tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8"))


def command(script, *args):
    subprocess.run([sys.executable, "-B", "-u", str(SOURCE / "scripts" / script), *map(str, args)],
                   cwd=ROOT, check=True, creationflags=subprocess.CREATE_NO_WINDOW)


def preflight(device):
    import numpy as np
    import torch
    import yaml
    from quant_mvp import cross_section
    from quant_mvp.financial_return import build_model, date_mean_nll, within_group_pair_loss
    assert Path(cross_section.__file__).resolve().is_relative_to(SOURCE.resolve())

    torch.set_num_threads(4)
    cfg = yaml.safe_load(CFG.read_text(encoding="utf8"))
    prep = read(Path(read(CONTROL)["run"]) / "preprocessing.json")
    ids = np.array(prep["industry_ids"])
    torch.manual_seed(42)
    control = build_model(dict(cfg, self_refiner_dyt=False), ids, prep)
    torch.manual_seed(42)
    model = build_model(cfg, ids, prep)
    a, b = control.state_dict(), model.state_dict()
    assert set(b) - set(a) == {"cs_refiner.norm1.alpha", "cs_refiner.norm2.alpha"}
    assert not set(a) - set(b)
    for name, value in a.items():
        torch.testing.assert_close(value, b[name], atol=0, rtol=0)
    counts = [sum(isinstance(m, cross_section.DynamicTanh) for m in net.modules()) for net in (control, model)]
    assert counts == [11, 13]
    receipt = dict(pass_=True, dyt_counts=counts, identical_shared_initialization=True)
    del control, a, b
    if device == "cuda":
        model = model.cuda().train()
        x = torch.randn(2, len(ids), 40, 30, device=device)
        market = torch.randn(2, 6, device=device)
        mask = torch.ones(2, len(ids), dtype=torch.bool, device=device)
        y = torch.randn(2, len(ids), device=device) * .03
        output = model(x, None, market, mask)
        loss = date_mean_nll(output, y, mask, "normal_log", mean_s_ref=model.s_ref)
        loss = loss + .1 * within_group_pair_loss(output, y, mask, model.s_ref)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        grads = [float(norm.alpha.grad) for norm in (model.cs_refiner.norm1, model.cs_refiner.norm2)]
        assert all(np.isfinite(g) and g != 0 for g in grads)
        receipt.update(loss=float(loss.detach()), alpha_gradients=grads)
    note(OUT / (device + "_preflight.json"), receipt)
    print("preflight", device, receipt, flush=True)


def train():
    import torch

    state = RUN / "training_state.pt"
    saved = torch.load(state, map_location="cpu", weights_only=True) if state.exists() else None
    if saved is None or saved["completed_epochs"] < 8 or not (RUN / "resources.json").is_file():
        command("run_weekly_architecture.py", "train", "--root", OUT, "--dev-data", TRAIN,
                "--cfg", CFG, "--run", RUN, "--device", "cuda", *(["--resume"] if saved else []))
    assert torch.load(state, map_location="cpu", weights_only=True)["completed_epochs"] == 8
    assert all((RUN / f"epoch_{i}.pt").is_file() for i in range(1, 9))


def score():
    meta = SCORES.with_suffix(".json")
    if SCORES.is_file() and meta.is_file():
        assert read(meta)["scores_sha256"] == sha(SCORES)
        return
    partial = SCORES.with_name("partial_" + SCORES.name)
    partial.unlink(missing_ok=True)
    partial.with_suffix(".json").unlink(missing_ok=True)
    command("score_dataset_standard.py", "validation", "--run", RUN, "--snapshot", VAL,
            "--out", partial, "--device", "cuda")
    assert read(partial.with_suffix(".json"))["scores_sha256"] == sha(partial)
    partial.replace(SCORES)
    partial.with_suffix(".json").replace(meta)


def select():
    if not LOCK.exists():
        command("evaluate_dataset_three_year.py", "select", "--run", RUN, "--scores", SCORES,
                "--snapshot", VAL, "--out", LOCK.parent, "--tape", TAPE, "--eligibility", ELIG)
    assert read(LOCK)["validation_scores_sha256"] == sha(SCORES)


def report():
    import numpy as np
    import pandas as pd
    import yaml
    import evaluate_dataset_three_year as replay
    from r1111_common import moving_block_bootstrap

    controls = read(CONTROL)
    members = {"control": (Path(controls["run"]), Path(controls["validation_scores"]), Path(controls["lock"])),
               "candidate": (RUN, SCORES, LOCK)}
    snapshot = replay.snapshot(VAL)
    panel, schedule, _ = replay.phase_proxy(VAL, snapshot, TAPE, ELIG, phase="validation")
    assert len(schedule) == 153
    predictions, results, ledgers = [], [], []
    for arm, (run, file, lock_path) in members.items():
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf8"))
        lock = read(lock_path)
        replay.verify_financial_scores(file, run, cfg, list(range(1, 9)))
        assert lock["validation_scores_sha256"] == sha(file) and lock["validation_snapshot_id"] == snapshot["snapshot_id"]
        forecasts = replay.valid_scores(file, replay.START, replay.TEST_START, list(range(1, 9)), cfg)
        row = pd.read_csv(run / "training_metrics.csv").query("epoch == 8").iloc[0]
        predictions.append(dict(arm=arm, nll=row.val_nll, rank_ic=row.val_rank_ic))
        for mode, windows in (("locked", [lock["long_epochs"], lock["short_epochs"]]), ("epoch8", [[8], [8]])):
            legs = [replay.fuse_probability_epochs(forecasts, window, run.name) for window in windows]
            frame = replay.score_pair(panel, *legs, schedule)
            for book in ("L20", "S10", "LS50"):
                for fee, borrow in ((10, .0835), (30, .12)):
                    weekly, _ = replay.run_book(frame, schedule, replay.SCOPES[book], fee, borrow)
                    labels = dict(arm=arm, mode=mode, book=book, fee=fee)
                    results.append(dict(**labels, **replay.metrics(weekly)))
                    ledgers.append(weekly.assign(**labels))
    metrics = pd.DataFrame(results)
    weeks = pd.concat(ledgers, ignore_index=True)
    pairs = []
    for keys, group in weeks.groupby(["mode", "book", "fee"]):
        aligned = group.pivot(index=["date", "entry_at", "exit_at"], columns="arm", values="net")
        assert len(aligned) == 153 and np.isfinite(aligned).all().all()
        delta = (aligned.candidate - aligned.control).to_numpy() * 10000
        ci = moving_block_bootstrap(delta, blocks=(8,), reps=5000)["L8"]
        pairs.append(dict(zip(["mode", "book", "fee"], keys), delta_bps=delta.mean(), lo_bps=ci["lo"], hi_bps=ci["hi"]))
    main = metrics.query("mode == 'locked' and book == 'LS50'").set_index(["arm", "fee"])
    ref = pd.read_csv(PARENT / "report/metrics.csv").query("arm == 'DYT_SELF' and phase == 'validation' and book == 'LS50' and seed == 42").set_index("trade_bps")
    cols = ["cagr", "mean_bps", "max_drawdown"]
    np.testing.assert_allclose(main.loc["control", cols].sort_index(), ref[cols].sort_index(), atol=1e-10, rtol=0)
    gates = {}
    for fee in (10, 30):
        c, b = main.loc[("candidate", fee)], main.loc[("control", fee)]
        gates[str(fee)] = dict(cagr=bool(c.cagr >= b.cagr), bps=bool(c.mean_bps >= b.mean_bps),
                               drawdown=bool(c.max_drawdown <= b.max_drawdown))
    for name, frame in (("metrics.csv", metrics), ("paired.csv", pd.DataFrame(pairs)),
                        ("epoch8_prediction.csv", pd.DataFrame(predictions))):
        save(OUT / name, lambda tmp: frame.to_csv(tmp, index=False))
    save(OUT / "weekly.parquet", lambda tmp: weeks.to_parquet(tmp, index=False))
    note(OUT / "complete.json", dict(gates=gates, eligible=all(all(g.values()) for g in gates.values()),
         validation_weeks=153, score_sha=sha(SCORES), lock_sha=sha(LOCK),
         artifacts={name: sha(OUT / name) for name in ("metrics.csv", "paired.csv", "weekly.parquet", "epoch8_prediction.csv")}))
    print(main[cols].to_string(), flush=True)


def prepare(worker):
    import yaml

    control = next(s for s in read(PARENT / "specs.json") if s["arm"] == "DYT_SELF" and s["seed"] == 42)
    parent = read(PARENT / "input_manifest.json")
    original = PARENT / "frozen_source"
    shutil.copytree(original, SOURCE, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for path in SOURCE.rglob("*.py"):
        expected = parent["files"].get(str(original / path.relative_to(SOURCE)))
        if expected:
            assert sha(path) == expected, path
    refiner = SOURCE / "src/quant_mvp/cross_section.py"
    code = refiner.read_text(encoding="utf8")
    anchor = "            model.cs_refiner = CrossSectionRefiner(cfg['embedding_dim'], mapping, cfg.get('dropout', .1))"
    assert code.count(anchor) == 1
    refiner.write_text(code.replace(anchor, anchor + """
            if cfg.get('self_refiner_dyt', False):
                if mapping != 'self':
                    raise ValueError('SELF branch DyT requires the self mapping')
                replace_layernorm(model.cs_refiner)"""), encoding="utf8")
    protocol = ROOT / "docs/research_20261210_p6_self_norm_protocol.md"
    shutil.copy2(protocol, SOURCE)
    runner = SOURCE / Path(__file__).name
    shutil.copy2(Path(__file__), runner)
    shutil.copy2(PARENT / "base_dev.yaml", OUT)
    frozen = PARENT / "configs/DYT_SELF_s42.yaml"
    assert sha(frozen) == parent["files"][str(frozen)]
    cfg = yaml.safe_load(frozen.read_text(encoding="utf8"))
    cfg["self_refiner_dyt"] = True
    CFG.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf8")
    note(CONTROL, control)
    dependencies = [*filter(Path.is_file, SOURCE.rglob("*")), CFG, CONTROL, OUT / "base_dev.yaml",
                    frozen, TAPE, ELIG, PARENT / "report/metrics.csv"]
    for d in (VAL, TRAIN):
        snap = d / "manifest.json"
        dependencies.append(snap)
        for name, digest in read(snap)["files"].items():
            assert sha(d / name) == digest
            dependencies.append(d / name)
    ctrl_run = Path(control["run"])
    val = Path(control["validation_scores"])
    dependencies += [val, val.with_suffix(".json"), Path(control["lock"]),
                     *(ctrl_run / name for name in ("config.yaml", "preprocessing.json", "training_metrics.csv"))]
    manifest = OUT / "input_manifest.json"
    note(manifest, dict(python=sys.version, files={str(p): sha(p) for p in dependencies},
                       versions={n: importlib.metadata.version(n) for n in ("numpy", "pandas", "torch", "PyYAML", "pyarrow")}))
    stages = (("cpu", "cpu", [OUT / "cpu_preflight.json"]), ("cuda", "gpu", [OUT / "cuda_preflight.json"]),
              ("train", "gpu", [RUN / "training_state.pt", RUN / "resources.json", RUN / "epoch_8.pt"]),
              ("score", "gpu", [SCORES, SCORES.with_suffix(".json")]), ("select", "cpu", [LOCK]),
              ("report", "cpu", [OUT / "complete.json", OUT / "metrics.csv", OUT / "paired.csv", OUT / "weekly.parquet"]))
    jobs = []
    for name, device, outputs in stages:
        jobs.append(dict(id=f"p6_self_norm_a001_{name}", attempt="p6-self-norm-a001", priority=70,
                         resource=device, cwd=str(SOURCE), hash_manifest=str(manifest), resume_safe=True,
                         env=dict(QUANT_PROJECT_ROOT=str(ROOT), PYTHONPATH=os.pathsep.join(map(str, (SOURCE / "src", SOURCE / "scripts"))),
                                  PYTHONDONTWRITEBYTECODE="1", USE_TF="0", USE_FLAX="0", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4"),
                         commands=[[sys.executable, "-B", "-u", str(runner), name]],
                         needs_states=[jobs[-1]["id"]] if jobs else [], outputs=[str(p) for p in outputs]))
    worker.validate_jobs(worker.original.scan_jobs(WORKER) + jobs)
    note(OUT / "jobs.json", jobs)


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "publish":
        import durable_research_worker as worker

        if not (OUT / "jobs.json").is_file():
            prepare(worker)
        for job in read(OUT / "jobs.json"):
            worker.publish_job(WORKER, job)
        print(OUT / "jobs.json", flush=True)
    elif action in ("cpu", "cuda"):
        preflight(action)
    else:
        {"train": train, "score": score, "select": select, "report": report}[action]()
