"""Compare two real P6 updates with an epoch-boundary process restart."""

import csv
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

import torch
import yaml


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_state(path, epoch):
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["completed_epochs"] == epoch, path
    assert state["optimizer"]["state"] and state["teacher"], path
    assert len(state["cuda_rng"]) == 1, path
    assert all(torch.isfinite(value).all() for value in state["model"].values()), path
    return state


def assert_equal(ref, actual):
    if isinstance(ref, torch.Tensor):
        assert ref.dtype == actual.dtype and torch.equal(ref, actual)
    elif isinstance(ref, dict):
        assert ref.keys() == actual.keys()
        for key, value in ref.items():
            assert_equal(value, actual[key])
    elif isinstance(ref, (list, tuple)):
        assert len(ref) == len(actual)
        for first, second in zip(ref, actual):
            assert_equal(first, second)
    else:
        assert ref == actual


def verify(out):
    paths = {
        "continuous": out / "continuous/training_state.pt",
        "interrupted": out / "interrupted-epoch1.pt",
        "resumed": out / "resumed/training_state.pt",
    }
    reference = load_state(paths["continuous"], 2)
    interrupted = load_state(paths["interrupted"], 1)
    resumed = load_state(paths["resumed"], 2)
    model_key = "encoder.input_proj.0.weight"
    assert not torch.equal(interrupted["model"][model_key], resumed["model"][model_key])
    assert_equal(torch.load(out / "continuous/epoch_1.pt", map_location="cpu", weights_only=True),
                 interrupted["model"])
    fields = ("identity", "model", "optimizer", "teacher", "best_model", "best_epoch",
              "requires_grad", "python_rng", "numpy_rng", "torch_rng", "cuda_rng", "augmentation_rng")
    for field in fields:
        try:
            assert_equal(reference[field], resumed[field])
        except AssertionError as error:
            raise AssertionError(f"Continuous and resumed state diverge in {field}") from error

    losses = {}
    for arm in ("continuous", "resumed"):
        run = out / arm
        with (run / "training_metrics.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [int(row["epoch"]) for row in rows] == [1, 2]
        losses[arm] = [float(row["loss"]) for row in rows]
        assert all(math.isfinite(value) for value in losses[arm])
        for epoch in (1, 2):
            assert json.loads((run / f"updates_{epoch}.json").read_text())["updates"] == 1
    assert losses["continuous"] == losses["resumed"]

    report = {
        "status": "PASS", "device": torch.cuda.get_device_name(0), "torch": version("torch"),
        "hip": torch.version.hip, "python": sys.version, "visible_cards": 1,
        "seed": 42, "batch_anchors": 16, "stock_universe": 580, "losses": losses,
        "updates_per_run": 2, "resume_from_epoch": 1, "exactly_equal": fields,
        "state_sha256": {name: digest(path) for name, path in paths.items()},
    }
    tmp = out / "verification.json.tmp"
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(out / "verification.json")
    print(json.dumps(report), flush=True)


def main(mode, bundle, out):
    assert version("torch") == "2.5.1+das.opt1.dtk25042" and torch.version.hip
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print(f"{mode}: {torch.__version__} HIP {torch.version.hip} {torch.cuda.get_device_name(0)}", flush=True)
    if mode == "preflight":
        manifest = bundle / "bundle.json"
        assert digest(manifest) == "ee1c346294f610a1403befb6b412e2b4a09696e6d058a0be8313770110778a90"
        for name, expected in json.loads(manifest.read_text()).items():
            assert digest(bundle / name) == expected, name
        x = torch.ones((8, 8), device="cuda", requires_grad=True)
        loss = (x @ x).sum()
        loss.backward()
        torch.cuda.synchronize()
        assert loss.item() == 512 and x.grad.eq(16).all().item()
        return
    if mode == "verify":
        verify(out)
        return

    sys.path.insert(0, str(bundle / "src"))
    from quant_mvp.hierarchy_engine import train

    cfg = yaml.safe_load((bundle / "base.yaml").read_text())
    for key in ("cache_path", "universe_path", "market_path", "labels_path", "snapshot_manifest"):
        cfg[key] = str(bundle / cfg[key])
    cfg.update(epochs=1 if mode == "first" else 2, smoke_batches=1, seed=42,
               p6_main_support="wide", p6_contrast_support="wide", ema_decay=.99)
    run = out / ("continuous" if mode == "continuous" else "resumed")
    train(cfg, run, defer_test=True, device="cuda", resume=run if mode == "resume" else None)
    torch.cuda.synchronize()


if __name__ == "__main__":
    _, mode, bundle, out = sys.argv
    assert mode in {"preflight", "continuous", "first", "resume", "verify"}
    main(mode, Path(bundle).resolve(strict=True), Path(out).resolve(strict=True))
