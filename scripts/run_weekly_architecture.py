"""Weekly-architecture batch runner (runbook §3; followup §1.1 extensions).

``train`` trains one arm from a derived YAML into a fresh run dir with
per-epoch checkpoints; ``scores`` reloads every epoch checkpoint and exports
the dev-window scores; ``history-scores`` runs locked (or explicitly unlocked
via ``--epochs``) read-only inference on the full frozen inputs and writes
ONLY to ``--out`` (atomically, via a .partial dir) — never the run dir.

Followup batch (§1.1): ``--root`` relocates the batch (trials.csv, base_dev.yaml,
registry), ``--dev-data`` relocates the dev snapshot the config must point at,
``--device`` pins cpu/cuda (auto keeps the legacy behaviour and the CUDA
training requirement).  The legacy defaults reproduce the previous CLI.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import pandas as pd
import torch
import yaml

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from quant_mvp.hierarchy import HierarchicalRanker
from quant_mvp.financial_return import build_model, is_financial, score_columns
from quant_mvp.hierarchy_data import arrays
from quant_mvp.hierarchy_engine import predict, train
from quant_mvp.training_state import require_committed_epochs
from r1111_common import sha256

LEGACY_ROOT = root / "outputs/weekly_architecture_v1"
TRIAL_COLUMNS = ["trial_id", "arm", "attempt", "parents", "seed", "phase", "changes",
                 "eval_epochs", "command", "data_sha256", "source_sha256", "state",
                 "reason", "wall_s", "peak_cuda_mib"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "scores", "history-scores"])
    parser.add_argument("--cfg", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--lock", type=Path, help="recheck_lock.json for history-scores")
    parser.add_argument("--score-snapshot", type=Path, help="v2 scoring snapshot manifest")
    parser.add_argument("--out", type=Path, help="output dir for history-scores")
    parser.add_argument("--epochs", type=int, nargs="+",
                        help="exploratory (unlocked) history export: epochs to score")
    parser.add_argument("--root", type=Path, default=None,
                        help="batch root for trials.csv/base/registry (default: legacy weekly_architecture_v1)")
    parser.add_argument("--dev-data", type=Path, default=None,
                        help="dev snapshot dir the config must point at (default: <root>/dev_data)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--resume", action="store_true", help="resume this run from its complete training_state.pt")
    return parser.parse_args(argv)


def resolve_device(name):
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        assert torch.cuda.is_available(), "--device cuda requested but CUDA is unavailable"
        return torch.device("cuda")
    # auto: legacy behaviour (scores inference may fall back to cpu; train
    # keeps its explicit CUDA requirement below).
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def validate_dev_paths(cfg, dev_data):
    """§1.1: weekly/market/universe must each resolve into the dev snapshot."""
    assert cfg["save_epoch_checkpoints"] and not cfg["save_epoch_scores"]
    for key, name in (("cache_path", "weekly.parquet"),
                      ("market_path", "market_features.csv"),
                      ("universe_path", "universe.csv")):
        assert Path(cfg[key]).resolve() == (Path(dev_data) / name).resolve(), \
            f"{key} must resolve into the dev snapshot {dev_data}: {cfg[key]}"
    if cfg.get("dataset_schema_version") == 2:
        paths = [("labels_path", "labels.parquet"), ("snapshot_manifest", "manifest.json")]
        if cfg.get("industry_ids_path"):
            paths.append(("industry_ids_path", "industry_ids.parquet"))
        for key, name in paths:
            if Path(cfg[key]).resolve() != (Path(dev_data) / name).resolve():
                raise ValueError(f"{key} must be in the development snapshot")
        manifest = verified_snapshot(cfg["snapshot_manifest"])
        if cfg.get("industry_ids_path") and "industry_ids.parquet" not in manifest["files"]:
            raise ValueError("dated industry file must be covered by the snapshot hash")
        if cfg.get("industry_ids_path") and cfg["unknown_industry_id"] != manifest["unknown_industry_id"]:
            raise ValueError("dated industry vocabulary differs from config")
        verify_v2_split(cfg, manifest, Path(dev_data))


def verify_v2_split(cfg, manifest, directory):
    dates = pd.DatetimeIndex(pd.read_parquet(directory / "sessions.parquet", columns=["date"]).date)
    fit, select, outer = [pd.Timestamp(cfg[k]) for k in ("fit_cutoff", "selection_at", "outer_start")]
    if not (fit < select <= outer) or pd.Timestamp(manifest["end_exclusive"]) > outer:
        raise ValueError("development data extends into the outer range or has invalid cutoffs")
    train_end = dates.searchsorted(fit.tz_localize(None))
    if (not dates.is_monotonic_increasing or not dates.is_unique
            or not 0 < train_end < len(dates)
            or cfg["train_end"] != train_end
            or not train_end < cfg["valid_end"] <= len(dates)
            or dates[-1] >= outer.tz_localize(None)):
        raise ValueError("development indices do not match the registered cutoffs")


def verified_snapshot(path):
    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["schema_version"] != 2:
        raise ValueError("expected v2 snapshot")
    required = {"weekly.parquet", "labels.parquet", "sessions.parquet",
                "market_features.csv", "universe.csv"}
    if not required.issubset(manifest["files"]):
        raise ValueError("incomplete v2 snapshot manifest")
    for name, digest in manifest["files"].items():
        if Path(name).name != name or sha256(path.parent / name) != digest:
            raise ValueError(f"snapshot file differs: {name}")
    return manifest


def data_hash_key(dev_data):
    return (Path(dev_data) / "weekly.parquet").as_posix()


def log_trial(batch, dev_data, args, cfg, state, reason="", wall_s="", peak=""):
    """Append one trials.csv row (dedup by trial_id), batch-rooted (§1.1).

    New-batch rows split ``arm``/``attempt`` (run name ``<arm>_s<seed>_a<n>``)
    and take ``seed`` from the config; the legacy layout is preserved when the
    batch root is the old one.  The first row creates the CSV with the full
    column list explicitly.
    """
    batch, run = Path(batch), Path(args.run)
    path = batch / "trials.csv"
    name = run.name
    legacy = batch.resolve() == LEGACY_ROOT.resolve()
    if legacy:
        arm = name.rsplit("_s", 1)[0] if "_s" in name else name
        seed = name.rsplit("_s", 1)[1] if "_s" in name else cfg.get("seed")
        attempt = ""
        columns = [c for c in TRIAL_COLUMNS if c != "attempt"]
    else:
        arm, _, attempt = name.partition("_a")
        seed = cfg.get("seed")
        columns = TRIAL_COLUMNS
    base = yaml.safe_load((batch / "base_dev.yaml").read_text(encoding="utf-8"))
    changes = {k: v for k, v in cfg.items()
               if json.dumps(v, sort_keys=True) != json.dumps(base.get(k), sort_keys=True)
               and k != "seed"}
    if cfg.get("dataset_schema_version") == 2:
        data_hash = sha256(cfg["snapshot_manifest"])
        source_hash = cfg["source_sha256"]
    else:
        hashes = json.loads((batch / "registry/data_sha256.json").read_text())
        data_hash = hashes[data_hash_key(dev_data)][:16]
        source_hash = name
    row = dict(trial_id=f"{name}#{state}", arm=arm, attempt=attempt,
               parents="", seed=seed, phase="dev",
               changes=json.dumps(changes, sort_keys=True), eval_epochs="",
               command=f"run_weekly_architecture.py {args.stage} --cfg {args.cfg} --run {run}",
               data_sha256=data_hash, source_sha256=source_hash, state=state, reason=reason,
               wall_s=wall_s, peak_cuda_mib=peak)
    if path.exists():
        existing = pd.read_csv(path)
        existing = existing[existing.trial_id != row["trial_id"]]
        row = {c: row[c] for c in existing.columns}
        updated = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    else:
        updated = pd.DataFrame([row], columns=columns)
    tmp = path.with_suffix(".tmp")
    updated.to_csv(tmp, index=False)
    tmp.replace(path)


def export_dev_scores(cfg, run, device):
    """``scores`` stage: per-epoch dev-window scores into the run dir."""
    started = time.perf_counter()
    require_committed_epochs(run,range(1,cfg['epochs']+1))
    probability = {}
    if is_financial(cfg):
        from score_dataset_standard import financial_run_identity
        probability = financial_run_identity(run,cfg,json.loads((run/'preprocessing.json').read_text(encoding='utf-8')))
    if cfg.get("dataset_schema_version") == 2:
        cfg = dict(cfg, scores_only=True, frozen_preprocessing=json.loads(
            (run / "preprocessing.json").read_text(encoding="utf-8")))
    data = arrays(cfg)
    dates = pd.DatetimeIndex(data[6])
    if cfg.get("dataset_schema_version") == 2:
        if dates.max() >= pd.Timestamp(cfg["outer_start"]).tz_localize(None):
            raise ValueError("outer decision dates in inner snapshot")
    else:
        assert dates.max() < pd.Timestamp("2021-01-08")
    model = build_model(cfg, data[8], data[9]).to(device)
    frames = []
    for epoch in range(1, cfg["epochs"] + 1):
        state = torch.load(run / f"epoch_{epoch}.pt", map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)
        frame = predict(model, data, cfg, cfg["train_end"], cfg["valid_end"], device)
        columns = score_columns(frame)
        if "score_h2" in frame:
            columns.append("score_h2")
        frames.append(frame[columns].assign(epoch=epoch))
    scores = pd.concat(frames, ignore_index=True)
    assert not scores.duplicated(["epoch", "date", "symbol"]).any()
    if cfg.get("dataset_schema_version") != 2:
        assert pd.to_datetime(scores.date).max() <= dates[-3]
    tmp = run / "dev_scores.partial.parquet"
    scores.to_parquet(tmp, index=False)
    tmp.replace(run / "dev_scores.parquet")
    if probability:
        write = dict(probability,stage='inner_validation',epochs=list(range(1,cfg['epochs']+1)),
                     config_sha256=sha256(run/'config.yaml'),preprocessing_sha256=sha256(run/'preprocessing.json'),
                     checkpoint_sha256={str(e):sha256(run/f'epoch_{e}.pt') for e in range(1,cfg['epochs']+1)},
                     scores_sha256=sha256(run/'dev_scores.parquet'))
        (run/'dev_scores.json').write_text(json.dumps(write,indent=2),encoding='utf-8')
    return time.perf_counter() - started


def export_v2_outer(cfg, args, device):
    if is_financial(cfg):
        raise ValueError("financial_return_v1 uses score_dataset_standard.py for locked history")
    if not args.lock or not args.out or not args.score_snapshot or args.epochs:
        raise ValueError("v2 history-scores needs --lock, --score-snapshot and --out")
    if args.out.exists():
        raise FileExistsError(args.out)
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    manifest = verified_snapshot(args.score_snapshot)
    expected = dict(config_sha256=sha256(args.cfg),
                    preprocessing_sha256=sha256(args.run / "preprocessing.json"),
                    snapshot_id=manifest["snapshot_id"])
    if any(lock.get(k) != v for k, v in expected.items()):
        raise ValueError("outer scoring lock does not match configuration, preprocessing or snapshot")
    epochs = lock["epochs"]
    require_committed_epochs(args.run,epochs)
    if not epochs or sorted(set(epochs)) != epochs or any(not 1 <= e <= cfg["epochs"] for e in epochs):
        raise ValueError("invalid locked checkpoint members")
    if any(lock["checkpoint_sha256"].get(str(e)) != sha256(args.run / f"epoch_{e}.pt")
           for e in epochs):
        raise ValueError("locked checkpoint differs")
    # Read feature data only. The evaluator joins outcomes after the score has been frozen.
    directory = args.score_snapshot.parent.resolve()
    cfg = dict(cfg, cache_path=str(directory / "weekly.parquet"),
               market_path=str(directory / "market_features.csv"),
               universe_path=str(directory / "universe.csv"), scores_only=True,
               frozen_preprocessing=json.loads((args.run / "preprocessing.json").read_text(encoding="utf-8")))
    if cfg.get("industry_ids_path"):
        if "industry_ids.parquet" not in manifest["files"]:
            raise ValueError("outer snapshot lacks dated industry evidence")
        inner = verified_snapshot(cfg["snapshot_manifest"])
        if inner["industry_vocabulary"] != manifest["industry_vocabulary"]:
            raise ValueError("outer snapshot changed the industry vocabulary")
        cfg["industry_ids_path"] = str(directory / "industry_ids.parquet")
    data = arrays(cfg)
    dates = pd.DatetimeIndex(data[6])
    start, end = [dates.searchsorted(pd.Timestamp(cfg[k]).tz_localize(None))
                  for k in ("outer_start", "outer_end")]
    if start < cfg["valid_end"] or start >= end:
        raise ValueError("invalid outer decision range")
    model = build_model(cfg, data[8], data[9]).to(device)
    frames = []
    for epoch in epochs:
        model.load_state_dict(torch.load(args.run / f"epoch_{epoch}.pt", map_location=device,
                                         weights_only=True), strict=True)
        frame = predict(model, data, cfg, start, end, device)
        frames.append(frame[["date", "symbol", "score"]].assign(epoch=epoch))
    staging = args.out.with_name(args.out.name + ".partial")
    staging.mkdir(parents=True)
    pd.concat(frames, ignore_index=True).to_parquet(staging / "history_scores.parquet", index=False)
    (staging / "history_meta.json").write_text(json.dumps({
        **expected, "epochs": epochs, "lock_sha256": sha256(args.lock),
        "scope": "exposed_historical_replay",
    }, indent=2), encoding="utf-8")
    staging.rename(args.out)


def export_history_scores(cfg, cfg_path, run, lock_path, out, device, epochs=None):
    """Locked (or explicitly unlocked) read-only inference on the full inputs.

    Writes only under ``out`` (atomically: a .partial dir is renamed on
    success) — the run dir is never touched, so re-running a history export
    cannot rewrite a legacy run's dev_scores.parquet (followup §1.1).
    """
    if is_financial(cfg):
        raise ValueError('financial_return_v1 uses score_dataset_standard.py for locked history')
    import hashlib
    assert out is not None
    if Path(out).exists():
        raise FileExistsError(f'history output already exists: {out}')
    if lock_path is not None:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        entry = next(e for e in lock["runs"] if Path(e["run"]).name == run.name)
        cfg_sha = hashlib.sha256(Path(cfg_path).read_bytes()).hexdigest()
        assert cfg_sha == entry["config_sha256"], "locked config hash mismatch"
        epochs = entry["epochs"]
        locked = True
    else:
        # Exploratory, UNLOCKED export for arms that were never promoted.  The
        # numbers must be reported as descriptive: reading the test window for
        # many arms destroys its value as a holdout for future choices.
        assert epochs, "unlocked history export needs --epochs"
        entry, epochs, locked = None, [int(e) for e in epochs], False
    require_committed_epochs(run,epochs)
    full_cfg = dict(cfg)
    base_dir = "data/sw_580_observed_features_2000_fri_path30"
    full_cfg.update(cache_path=f"{base_dir}/weekly.parquet",
                    market_path=f"{base_dir}/market_features.csv",
                    universe_path=f"{base_dir}/universe.csv")
    full_panel = pd.read_parquet(full_cfg["cache_path"], columns=["date"])
    full_cfg["n_days"] = int(pd.to_datetime(full_panel["date"]).nunique())
    data = arrays(full_cfg)
    dates = pd.DatetimeIndex(data[6])
    assert dates[1096] == pd.Timestamp("2021-01-08"), "history anchor mismatch"
    # prefix consistency with the dev snapshot on matured weeks, including the
    # symbol order and industry ids (followup §1.1)
    dev_data = arrays(cfg)
    for name, a, b in (("X", dev_data[0][:1094], data[0][:1094]),
                       ("available", dev_data[4][:1094], data[4][:1094]),
                       ("observed", dev_data[5][:1094], data[5][:1094]),
                       ("y", dev_data[1][:1094], data[1][:1094]),
                       ("valid_y", dev_data[2][:1094], data[2][:1094]),
                       ("symbols", dev_data[7], data[7]),
                       ("ids", dev_data[8], data[8])):
        assert np.array_equal(np.asarray(a), np.asarray(b)), f"prefix drift in {name}"
    model = HierarchicalRanker(full_cfg, data[8]).to(device)
    frames = []
    for epoch in epochs:
        ckpt = run / f"epoch_{epoch}.pt"
        if locked:
            assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == entry["checkpoint_sha256"][str(epoch)], \
                f"checkpoint hash mismatch epoch {epoch}"
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True), strict=True)
        frame = predict(model, data, full_cfg, 1096, len(dates) - 2, device)
        columns = score_columns(frame)
        if "score_h2" in frame:
            columns.append("score_h2")
        frames.append(frame[columns].assign(epoch=epoch))
    scores = pd.concat(frames, ignore_index=True)
    assert not scores.duplicated(["epoch", "date", "symbol"]).any()
    tmp = Path(out).with_suffix(Path(out).suffix + ".partial")
    tmp.mkdir(parents=True, exist_ok=False)
    scores.to_parquet(tmp / "history_scores.parquet", index=False)
    write = dict(lock_sha256=(hashlib.sha256(lock_path.read_bytes()).hexdigest() if locked else None),
                 locked=locked,
                 first_history_anchor="2021-01-08", last_scored_anchor=str(dates[-3].date()),
                 epochs=epochs)
    (tmp / "history_meta.json").write_text(json.dumps(write, indent=2), encoding="utf-8")
    for attempt in range(5):
        try:
            tmp.rename(Path(out))
            break
        except PermissionError:
            if sys.platform != 'win32' or Path(out).exists() or attempt == 4:
                raise
            time.sleep(0.2 * (attempt + 1))
    return locked, epochs


def main(argv=None):
    args = parse_args(argv)
    if args.resume and args.stage != 'train':
        raise ValueError('--resume is only valid for train')
    batch = args.root if args.root is not None else LEGACY_ROOT
    dev_data = args.dev_data if args.dev_data is not None else batch / "dev_data"
    cfg = yaml.safe_load(args.cfg.read_text(encoding="utf-8"))
    if args.stage == 'scores':
        require_committed_epochs(args.run, range(1, cfg['epochs'] + 1))
    assert cfg["save_epoch_checkpoints"] and not cfg["save_epoch_scores"]
    device = resolve_device(args.device)
    if args.stage == "history-scores":
        if is_financial(cfg):
            raise ValueError("financial_return_v1 uses score_dataset_standard.py for locked history")
        if cfg.get("dataset_schema_version") == 2:
            export_v2_outer(cfg, args, device)
            return
        # history config is the legacy run's own config; its full-panel paths
        # are overridden inside export_history_scores (§4.3)
        started = time.perf_counter()
        locked, epochs = export_history_scores(cfg, args.cfg, args.run, args.lock, args.out,
                                               device, epochs=args.epochs)
        print(f"history-scores ok: {args.run.name} -> {args.out} "
              f"(locked={locked} epochs={epochs} {time.perf_counter() - started:.0f}s)",
              flush=True)
        return
    validate_dev_paths(cfg, dev_data)
    if args.stage == "train":
        if args.device == "auto":
            # legacy default keeps the original CUDA training requirement
            assert torch.cuda.is_available(), "Use a matched GPU for full training"
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            result = train(cfg, args.run, defer_test=True, device=device,
                           resume=args.run if args.resume else None)
            assert result["status"] == "validation_complete"
        except Exception as exc:
            log_trial(batch, dev_data, args, cfg, "failed",
                      reason=str(exc)[:200],
                      wall_s=round(time.perf_counter() - started, 1))
            raise
        wall = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0.
        (args.run / "resources.json").write_text(
            json.dumps({"peak_cuda_mib": peak, "wall_s": wall}), encoding="utf-8")
        log_trial(batch, dev_data, args, cfg, "done",
                  wall_s=round(wall, 1), peak=round(peak, 1))
        print(f"train ok: {args.run.name} wall={wall:.0f}s peak={peak:.0f}MiB", flush=True)
    elif args.stage == "scores":
        # §1.1 fix: history-scores must never fall into this branch and rewrite
        # a run's dev_scores.parquet.
        wall = export_dev_scores(cfg, args.run, device)
        log_trial(batch, dev_data, args, cfg, "scores", reason=f"{wall:.0f}s")
        print(f"scores ok: {args.run.name} -> dev_scores.parquet", flush=True)
    else:
        raise AssertionError(f"unhandled stage {args.stage}")


if __name__ == "__main__":
    main()
