"""Prepare, verify and queue the paired B0 stock/market-input experiment."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256 as hash_bytes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

from eval_weekly_architecture import BOOKS, replay
from io_weekly_data import RELEASE, curve, daily_features, expiry_dates
from quant_mvp import hierarchy_data, hierarchy_engine as engine
from quant_mvp.dataset_store import load_dataset
from quant_mvp.long_only import performance
from quant_mvp.training_state import atomic_parquet_save, require_committed_epochs
from r1111_common import moving_block_bootstrap, sha256, write_json

BATCH = "stock_option_joint_v1"
ARMS = {"S": 0, "SI": 15, "SIO": 27}
SEEDS = (42, 43, 44)
EPOCHS = 8
FIRST_TRAIN = pd.Timestamp("2023-01-01")
FIRST_VALIDATION = pd.Timestamp("2025-01-01")
FIRST_HISTORICAL = pd.Timestamp("2026-01-01")
PRODUCTS = {"IO": "000300.SH", "HO": "000016.SH", "MO": "000852.SH"}
PREDECESSORS = ("p4_muon_seeds_v1", "backbone_short_ranknet_v1", "anchor_linear_seeds_v1",
                "bce_backbone_factor_v1")
TERMINAL = {"complete", "complete_with_failures", "failed", "halted", "dependency_failed"}
TZ = "Asia/Shanghai"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot_path(root):
    return root / "outputs/dataset_v2/standard_v1/snapshots/history"


def tape_path(root):
    return root / "outputs/dataset_v2/replay_inputs_full/raw_open.parquet"


def local_cut(date):
    return pd.Timestamp(date).tz_localize(TZ)


def stock_schedule(root):
    return (pd.read_parquet(snapshot_path(root) / "sessions.parquet")
            .set_index("date", verify_integrity=True).sort_index())


def market_inputs(root, schedule, index_paths):
    archive, _ = load_dataset(root / "data/ashare_v2", "option_daily", release=RELEASE, venues=["CFFEX"])
    archive["trade_date"] = pd.to_datetime(archive.trade_date)
    last = schedule.last_session
    published = last.dt.tz_localize(TZ) + pd.Timedelta(hours=18)
    assert published.dropna().le(schedule.decision_at.loc[last.notna()]).all()

    index_parts, option_parts = [], []
    for product, underlying in PRODUCTS.items():
        daily = pd.read_parquet(index_paths[product])
        daily["date"] = pd.to_datetime(daily.date, utc=True).dt.tz_localize(None)
        index = daily.set_index("date", verify_integrity=True).sort_index()
        assert index.loc[last.dropna(), "close"].gt(0).all()
        log_price = np.log(index.close.where(index.close.gt(0)))
        volume = index.volume.where(index.volume.gt(0))
        returns = log_price.diff()
        indexed = pd.DataFrame({"ret5": log_price.diff(5), "ret22": log_price.diff(22),
                                "rv5": 252 * returns.pow(2).rolling(5).mean(),
                                "rv22": 252 * returns.pow(2).rolling(22).mean(),
                                "volume_rel22": np.log(volume / volume.rolling(22).mean())})
        index_parts.append(indexed.reindex(last).set_axis(schedule.index).add_prefix(f"{product}_"))

        chain = archive.loc[archive.underlying.eq(underlying)].copy()
        months = chain.symbol.str.extract(rf"^{product}(\d{{4}})-")[0]
        assert months.notna().all() and not chain.duplicated(["trade_date", "symbol"]).any()
        sessions = pd.DatetimeIndex(chain.trade_date.unique()).sort_values()
        chain["expiry"] = months.map(expiry_dates(months.unique(), sessions))
        chain = chain.loc[chain.trade_date.isin(last)].copy()
        _, _, surface = curve(chain, index.close)
        features = daily_features(chain, surface, index)[["iv30", "skew30", "term"]]
        weekly = features.reindex(last).set_axis(schedule.index)
        weekly["option_complete"] = weekly.notna().all(axis=1).astype(np.float32)
        option_parts.append(weekly.add_prefix(f"{product}_"))

    raw = pd.concat(index_parts + option_parts, axis=1)
    assert raw.shape[1] == ARMS["SIO"] and raw.columns.is_unique
    continuous = raw.columns[~raw.columns.str.endswith("option_complete")]
    fit = raw.loc[(raw.index >= FIRST_TRAIN) & (raw.index < FIRST_VALIDATION), continuous]
    center, scale = fit.mean(), fit.std(ddof=0)
    assert (fit.notna().sum() >= 30).all() and scale.gt(0).all()
    scaled = raw.copy()
    scaled[continuous] = ((raw[continuous] - center) / scale).clip(-6, 6).fillna(0)
    return raw, scaled.astype(np.float32), {"mean": center.to_dict(), "std": scale.to_dict()}


def phase_schedule(schedule, start, cutoff):
    return schedule.loc[(schedule.index >= start) & schedule.decision_at.lt(schedule.entry_at)
                        & schedule.entry_at.lt(schedule.exit_at)
                        & (schedule.exit_at.dt.normalize() + pd.Timedelta(hours=18)).lt(cutoff)]


def prepare(root, out):
    if (out / "manifest.json").exists():
        verify(out)
        return
    snapshot = snapshot_path(root)
    manifest = read(snapshot / "manifest.json")
    assert (manifest["quality_level"], manifest["evidence_mode"], manifest["n_stocks"]) == ("Q1", "latest_history", 580)
    for name, expected in manifest["files"].items():
        assert sha256(snapshot / name) == expected, name
    original = root / "outputs/dataset_v2/exploratory_F0/runs/research_B0_F0_s42_a1/config.yaml"
    cfg = yaml.safe_load(original.read_text(encoding="utf-8"))
    assert cfg["n_features"] == 30 and cfg["lookback"] == 40 and cfg["matched_lookbacks"] == [20, 40, 80]
    assert cfg["feature_names"] == manifest["features"] and not cfg.get("pretrained_temporal")
    schedule = stock_schedule(root)
    dates = schedule.index
    start, fit_end = dates.searchsorted([FIRST_TRAIN, FIRST_VALIDATION])
    validation = phase_schedule(schedule.loc[schedule.index < FIRST_HISTORICAL], FIRST_VALIDATION,
                                local_cut(FIRST_HISTORICAL))
    history = phase_schedule(schedule, FIRST_HISTORICAL, pd.Timestamp(manifest["end_exclusive"]))
    valid_end = dates.get_loc(validation.index[-1]) + 1
    assert 40 <= len(validation) <= 53 and 35 <= len(history) <= 53 and start >= 80
    cfg.update(cache_path=str(snapshot / "weekly.parquet"), labels_path=str(snapshot / "labels.parquet"),
               market_path=str(snapshot / "market_features.csv"), universe_path=str(snapshot / "universe.csv"),
               snapshot_manifest=str(snapshot / "manifest.json"), train_end=int(fit_end),
               fit_cutoff=local_cut(FIRST_VALIDATION).isoformat(), selection_at=local_cut(FIRST_HISTORICAL).isoformat(),
               outer_start=local_cut(FIRST_HISTORICAL).isoformat(), outer_end=manifest["end_exclusive"],
               evidence_scope=BATCH, epochs=EPOCHS, save_epoch_scores=False, save_epoch_checkpoints=True)
    data = hierarchy_data.arrays(cfg)
    assert pd.DatetimeIndex(data[6]).equals(dates)
    assert data[10:13] == (None, None, None) and not data[2][dates >= FIRST_HISTORICAL].any()
    context_start = start - 80
    index_paths = {"IO": root / "outputs/io_weekly_v1/index_sina.parquet",
                   **{p: root / f"outputs/io_ho_mo_hedge_v1/{p}_index.parquet" for p in ("HO", "MO")}}
    raw, scaled, stats = market_inputs(root, schedule.iloc[context_start:], index_paths)
    raw.insert(0, "source_session", schedule.last_session.reindex(raw.index))
    atomic_parquet_save(raw.reset_index(), out / "weekly_market_raw.parquet")
    np.savez(out / "inputs.npz", X=data[0][context_start:], y=data[1][context_start:],
             label_valid=data[2][context_start:], market=data[3][context_start:],
             available=data[4][context_start:], observed=data[5][context_start:],
             dates=dates[context_start:].to_numpy(), symbols=np.asarray(data[7]), ids=data[8],
             extra=scaled.to_numpy())
    cfg.update(train_end=int(fit_end - context_start), valid_end=int(valid_end - context_start),
               n_days=int(valid_end - context_start), min_train_anchor=80,
               n_features=30 + scaled.shape[1], feature_names=cfg["feature_names"] + scaled.columns.tolist())
    preprocessing = dict(data[9], calendar=[str(d.date()) for d in dates[context_start:valid_end]],
                         train_end=cfg["train_end"], feature_names=cfg["feature_names"], shared_market_scaling=stats,
                         feature_mean=data[9]["feature_mean"] + [stats["mean"].get(k, 0.) for k in scaled],
                         feature_std=data[9]["feature_std"] + [stats["std"].get(k, 1.) for k in scaled])
    write_json(out / "preprocessing.json", preprocessing)
    write_json(out / "base_config.json", cfg)
    inputs = data_for(out, "SIO")
    train_dates = pd.DatetimeIndex(inputs[6][engine.training_anchors(cfg, inputs[2], inputs[4])])
    assert 85 <= len(train_dates) <= 104 and train_dates.min() >= FIRST_TRAIN
    phases = {name: list(days.strftime("%Y-%m-%d")) for name, days in
              (("train", train_dates), ("validation", validation.index), ("historical", history.index))}
    write_json(out / "dates.json", phases)
    coverage = {name: {column: int(raw.loc[days, column].sum() if column.endswith("option_complete")
                                   else raw.loc[days, column].notna().sum()) for column in scaled}
                for name, days in phases.items()}
    write_json(out / "coverage.json", coverage)

    source = out / "source"
    scripts = [Path(__file__).name, "eval_weekly_architecture.py", "io_weekly_data.py", "r1111_common.py"]
    for path in [*(root / "src/quant_mvp").glob("*.py"), *(root / "scripts" / name for name in scripts)]:
        destination = source / path.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    artifacts = [out / name for name in ("inputs.npz", "weekly_market_raw.parquet", "preprocessing.json",
                                         "base_config.json", "dates.json", "coverage.json")]
    sources = [original, root / "docs/research_20261119_stock_option_joint_protocol.md",
               snapshot / "manifest.json", *(snapshot / name for name in manifest["files"]), tape_path(root),
               root / "data/ashare_v2/manifests" / f"{RELEASE}.json", *index_paths.values()]
    write_json(out / "manifest.json", {"files": {str(p): sha256(p) for p in
                                                artifacts + sources + list(source.rglob("*.py"))}})
    verify(out)
    state(out, "prepared", weeks={key: len(value) for key, value in phases.items()})


def verify(out):
    for path, expected in read(out / "manifest.json")["files"].items():
        if sha256(path) != expected:
            raise ValueError(f"Frozen input or source changed: {path}")


def data_for(out, arm, *, full=False):
    cfg = read(out / "base_config.json")
    with np.load(out / "inputs.npz") as data:
        end = len(data["dates"]) if full else cfg["valid_end"]
        stock = data["X"][:end]
        extra = data["extra"][:end].copy()
        extra[:, ARMS[arm]:] = 0
        shared = np.broadcast_to(extra[:, None, :], (*stock.shape[:2], extra.shape[1]))
        return (np.concatenate([stock, shared], axis=2), data["y"][:end], data["label_valid"][:end],
                data["market"][:end], data["available"][:end], data["observed"][:end], data["dates"][:end],
                data["symbols"].tolist(), data["ids"], read(out / "preprocessing.json"), None, None, None)


def train(out, arm, seed, *, smoke=False):
    cfg = dict(read(out / "base_config.json"), seed=seed, shared_input_arm=arm,
               shared_input_sha256=sha256(out / "inputs.npz"))
    run = out / ("cpu_smoke" if smoke else "runs") / f"{arm}_s{seed}"
    checkpoint = run / "training_state.pt"
    device = "cpu" if smoke else "cuda"
    if smoke:
        cfg.update(epochs=1, batch_size=1, smoke_batches=1, valid_end=cfg["train_end"] + 1, torch_num_threads=4)
    data = data_for(out, arm)
    engine.arrays = lambda options: data
    initial = engine.build_model

    def record_init(options, ids, preprocessing):
        model = initial(options, ids, preprocessing)
        digest = hash_bytes(b"".join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
        write_json(out / ("cpu_initial" if smoke else "initial") / f"{arm}_s{seed}.json", {"sha256": digest})
        return model

    if checkpoint.exists():
        epochs = torch.load(checkpoint, map_location="cpu", weights_only=True)["completed_epochs"]
        assert epochs <= cfg["epochs"]
    else:
        epochs = 0
        if run.exists():
            run.rename(run.with_name(f"{run.name}.uncommitted-{time.time_ns()}"))
    if epochs < cfg["epochs"]:
        engine.build_model = record_init
        try:
            if not smoke and not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            engine.train(cfg, run, defer_test=True, resume=run if checkpoint.exists() else None, device=device)
        finally:
            engine.build_model = initial
    require_committed_epochs(run, [cfg["epochs"]])
    train_dates = read(run / "training_protocol.json")["training_dates"]
    assert train_dates == read(out / "dates.json")["train"]
    assert len(pd.read_csv(run / "training_metrics.csv")) == cfg["epochs"]
    return run


def check(root, out):
    reference = data_for(out, "S")
    index, options = (data_for(out, arm) for arm in ("SI", "SIO"))
    for candidate in (index, options):
        np.testing.assert_array_equal(reference[0][:, :, :30], candidate[0][:, :, :30])
        for i in range(1, 9):
            np.testing.assert_array_equal(reference[i], candidate[i])
    assert not reference[0][:, :, 30:].any() and not index[0][:, :, 45:].any()
    np.testing.assert_array_equal(index[0][:, :, :45], options[0][:, :, :45])
    assert options[0][:, :, 45:].any() and np.isfinite(options[0]).all()
    np.testing.assert_array_equal(options[0][:, 0, 30:], options[0][:, -1, 30:])
    for arm in ARMS:
        run = train(out, arm, 42, smoke=True)
        weights = torch.load(run / "epoch_1.pt", map_location="cpu", weights_only=True)
        assert all(torch.isfinite(v).all() for v in weights.values())
    init = {read(out / "cpu_initial" / f"{arm}_s42.json")["sha256"] for arm in ARMS}
    assert len(init) == 1
    frame = replay_input(root, "validation", read(out / "dates.json")["validation"][:2])
    dummy = frame.assign(score_long=np.arange(len(frame), dtype=float), score_short=0.)
    weekly, orders = replay(dummy, pd.DatetimeIndex(frame.date.unique()), BOOKS["L20"], cost_bps=10)
    assert len(weekly) == 2 and len(orders) == 40 and np.isfinite(weekly.net).all()
    write_json(out / "cpu_selfcheck.json", {"status": "passed", "train_smokes": 3,
                                         "common_initial_sha256": init.pop(), "replay_weeks_checked": 2})


def replay_input(root, phase, days):
    snapshot = snapshot_path(root)
    cutoff = (local_cut(FIRST_HISTORICAL) if phase == "validation" else
              pd.Timestamp(read(snapshot / "manifest.json")["end_exclusive"]))
    dates = pd.DatetimeIndex(days)
    schedule = stock_schedule(root).loc[dates]
    assert phase_schedule(schedule, dates[0], cutoff).index.equals(dates)
    labels = pd.read_parquet(snapshot / "labels.parquet", filters=[("date", "in", dates.tolist())])
    assert not labels.duplicated(["date", "symbol"]).any() and len(labels) == 580 * len(dates)
    for key in ("decision_at", "entry_at", "exit_at"):
        assert labels[key].eq(labels.date.map(schedule[key])).all(), key
    known = labels.valid & labels.label_available_at.ge(labels.exit_at) & labels.label_available_at.lt(cutoff)
    frame = labels[["date", "symbol"]].assign(realized_return=labels.ret.where(known), amount=0., short_ok=False,
                                               long_r=np.expm1(labels.ret.where(known)))
    opening = pd.read_parquet(tape_path(root), columns=["date", "symbol", "can_buy", "can_sell"],
                              filters=[("date", ">=", schedule.entry_date.min()),
                                       ("date", "<=", schedule.exit_date.max())])
    opening = opening.set_index(["date", "symbol"], verify_integrity=True)
    for key, time_key, action in (("long_entry", "entry_date", "can_buy"), ("long_close", "exit_date", "can_sell")):
        keys = pd.MultiIndex.from_arrays([labels.date.map(schedule[time_key]), labels.symbol])
        frame[key] = opening[action].reindex(keys).eq(True).to_numpy()
    frame["long_close"] = ~frame.long_close
    frame["exit_week"] = labels.date.map(schedule.exit_date).dt.to_period("W-FRI").dt.end_time.dt.normalize()
    return frame


def report(root, out):
    cfg = read(out / "base_config.json")
    dates = read(out / "dates.json")
    runs = {(arm, seed): out / "runs" / f"{arm}_s{seed}" for arm in ARMS for seed in SEEDS}
    common = ("train_dates_sha256", "available_sha256", "observed_sha256", "valid_y_sha256", "y_sha256",
              "infonce_pairs_sha256")
    support = [{k: read(run / "train_verification.json")[k] for k in common} for run in runs.values()]
    assert all(row == support[0] for row in support)
    for seed in SEEDS:
        assert len({read(out / "initial" / f"{arm}_s{seed}.json")["sha256"] for arm in ARMS}) == 1
    checkpoints = {key: run / f"epoch_{EPOCHS}.pt" for key, run in runs.items()}
    for run in runs.values():
        require_committed_epochs(run, [EPOCHS])
    lock = {"epoch": EPOCHS, "input_manifest": sha256(out / "manifest.json"),
            "checkpoints": {str(p): sha256(p) for p in checkpoints.values()}, "shared_support": support[0]}
    path = out / "checkpoint_lock.json"
    if path.exists():
        assert lock == read(path), "Locked epoch inputs changed"
    else:
        write_json(path, lock)
    frames = {phase: replay_input(root, phase, dates[phase]) for phase in ("validation", "historical")}
    books, orders, scores, metrics = [], [], [], []
    for arm in ARMS:
        data = data_for(out, arm, full=True)
        for seed in SEEDS:
            model = engine.build_model(cfg, data[8], data[9]).to("cuda")
            model.load_state_dict(torch.load(checkpoints[arm, seed], map_location="cpu", weights_only=True))
            for phase, source in frames.items():
                days = pd.DatetimeIndex(dates[phase])
                positions = pd.DatetimeIndex(data[6]).get_indexer(days)
                assert (positions >= cfg["train_end"]).all()
                prediction = engine.predict(model, data, cfg, int(positions[0]), int(positions[-1]) + 1, "cuda")
                prediction["date"] = pd.to_datetime(prediction.date)
                frame = source.merge(prediction[["date", "symbol", "score"]], on=["date", "symbol"],
                                     how="left", validate="one_to_one")
                assert frame.groupby("date").score.count().ge(20).all()
                rank_ic = frame.groupby("date")[["score", "realized_return"]].apply(
                    lambda group: group.score.corr(group.realized_return, method="spearman"))
                assert np.isfinite(rank_ic).all()
                tag = {"arm": arm, "seed": seed, "phase": phase}
                scores.append(frame[["date", "symbol", "score", "realized_return"]].assign(**tag))
                for cost in (10, 30):
                    weekly, trades = replay(frame.assign(score_long=frame.score, score_short=frame.score),
                                            days, BOOKS["L20"], cost_bps=cost)
                    assert len(weekly) == len(days) and weekly.intended_n.eq(20).all() and weekly.short_w.eq(0).all()
                    n_tail = int(np.ceil(.05 * len(weekly)))
                    meta = dict(tag, cost_bps=cost)
                    books.append(weekly.assign(**meta, rank_ic=weekly.date.map(rank_ic)))
                    orders.append(trades.assign(**meta))
                    metrics.append(dict(meta, **performance(weekly.net), ES95=-weekly.net.nsmallest(n_tail).mean(),
                                        rank_ic=rank_ic.mean(), turnover=weekly.turnover.mean(), weeks=len(days)))

    weekly = pd.concat(books, ignore_index=True)
    paired = []
    for (phase, cost), sample in weekly.groupby(["phase", "cost_bps"]):
        panel = sample.pivot(index="date", columns=["arm", "seed"], values="net")
        assert panel.notna().all().all()
        for candidate, control in (("SIO", "SI"), ("SI", "S")):
            diff = panel[candidate] - panel[control]
            by_seed = {seed: diff[seed] for seed in SEEDS}
            by_seed["mean"] = diff.mean(axis=1)
            for seed, values in by_seed.items():
                interval = moving_block_bootstrap(values, blocks=(4,))["L4"]
                paired.append(dict(phase=phase, cost_bps=cost, candidate=candidate, control=control,
                                   seed=seed, weeks=len(values), mean_bps=values.mean() * 1e4,
                                   lo_bps=interval["lo"] * 1e4, hi_bps=interval["hi"] * 1e4))
    report = out / "report"
    report.mkdir(exist_ok=True)
    for name, table in (("weekly", weekly), ("orders", pd.concat(orders)), ("scores", pd.concat(scores))):
        atomic_parquet_save(table, report / f"{name}.parquet")
    pd.DataFrame(metrics).to_csv(report / "metrics.csv", index=False)
    pd.DataFrame(paired).to_csv(report / "paired.csv", index=False)
    write_json(report / "complete.json", {"status": "complete", "runs": len(runs), "weekly_rows": len(weekly),
                                         "files": {p.name: sha256(p) for p in report.iterdir() if p.name != "complete.json"}})


def state(out, status, **details):
    note = dict(status=status, pid=os.getpid(), updated_at=datetime.now(timezone.utc).isoformat(), **details)
    write_json(out / "state.json", note)
    print(note, flush=True)


@contextmanager
def lock(path, *, wait_out=None):
    token = {"pid": os.getpid(), "task": BATCH}
    while True:
        try:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(token, stream)
            break
        except FileExistsError:
            if wait_out is None:
                raise
            state(wait_out, "waiting_gpu", lock=str(path))
            time.sleep(30)
    try:
        yield
    finally:
        if read(path) == token:
            path.unlink()


def supervise(root, out):
    with lock(out / "supervisor.lock"):
        try:
            assert read(out / "cpu_selfcheck.json")["status"] == "passed"
            if (out / "report/complete.json").exists():
                result = read(out / "report/complete.json")
                assert all(sha256(out / "report" / name) == digest for name, digest in result["files"].items())
                state(out, "complete", runs=result["runs"])
                return
            while True:
                notes = {name: read(root / "outputs" / name / "state.json") for name in PREDECESSORS}
                pending = [name for name, note in notes.items() if note["status"] not in TERMINAL]
                if not pending:
                    write_json(out / "predecessors_finished.json", notes)
                    break
                state(out, "waiting_dependencies", pending=pending,
                      predecessors={k: v["status"] for k, v in notes.items()})
                time.sleep(30)
            with lock(root / "outputs/dataset_v2/gpu.lock", wait_out=out):
                verify(out)
                for seed in SEEDS:
                    for arm in ARMS:
                        if shutil.disk_usage(root).free < 2 * 1024**3:
                            raise RuntimeError("Less than 2 GiB free on the workspace drive")
                        state(out, "training", arm=arm, seed=seed, runs=len(ARMS) * len(SEEDS))
                        with (out / f"{arm}_s{seed}.log").open("a", encoding="utf-8") as log:
                            subprocess.run([sys.executable, "-u", __file__, "train", "--root", str(root),
                                            "--arm", arm, "--seed", str(seed)], cwd=root, stdout=log,
                                           stderr=subprocess.STDOUT, check=True)
                state(out, "reporting")
                report(root, out)
            state(out, "complete", runs=len(ARMS) * len(SEEDS))
        except BaseException as error:
            state(out, "failed", error=repr(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "run", "train"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / "outputs" / BATCH
    out.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        prepare(root, out)
        return
    verify(out)
    frozen = out / "source/scripts" / Path(__file__).name
    if Path(__file__).resolve() != frozen:
        env = dict(os.environ, PYTHONPATH=str(out / "source/src"))
        subprocess.run([sys.executable, "-u", str(frozen), *sys.argv[1:], "--root", str(root)],
                       cwd=root, env=env, check=True)
    elif args.action == "check":
        check(root, out)
    elif args.action == "run":
        supervise(root, out)
    else:
        assert args.arm is not None and args.seed is not None
        train(out, args.arm, args.seed)


if __name__ == "__main__":
    main()
