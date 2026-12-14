"""Frozen four-week extension for DYT_SELF-SELF and G1-G0."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import yaml


ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
ATTEMPT = os.environ.get("DYT_CS_EXTENSION_ATTEMPT", "a001")
if ATTEMPT not in {"a001", "a002", "a003", "a004"}:
    raise ValueError(f"unsupported attempt: {ATTEMPT}")
OUT = ROOT / "outputs/dyt_cs_independent_extension_v1" / ATTEMPT
SOURCE = OUT / "source"
PROTOCOL = ROOT / "docs/research_20261204_dyt_cs_independent_extension_protocol.md"
WORKER = ROOT / "outputs/research_worker_v1"
PYTHON = ROOT / "outputs/pretrained_longshort_v1/venv/Scripts/python.exe"
SNAP = ROOT / "outputs/weekly_extension_v1/a001/snapshot"
EXECUTION = ROOT / "outputs/p6_reference_extension_v1/a001/execution.parquet"
HISTORY = ROOT / "outputs/dataset_v2/standard_v1/snapshots/history"
TAPE = ROOT / "outputs/dataset_v2/replay_inputs_full/raw_open.parquet"
ELIGIBILITY = ROOT / "outputs/dataset_v2/replay_inputs_full/eligibility.parquet"
NEW_DATES = pd.to_datetime(["2026-10-30", "2026-11-06", "2026-11-13", "2026-11-20"])
BRIDGE_DATES = pd.to_datetime(["2026-10-09", "2026-10-16", "2026-10-23"])
ALL_DATES = BRIDGE_DATES.append(NEW_DATES)
SEEDS = (42, 43, 44)
ARMS = ("SELF", "DYT_SELF", "ENTMAX15", "ENTMAX15_G1")
PAIRS = {"DYT_SELF_vs_SELF": ("DYT_SELF", "SELF"),
         "G1_vs_G0": ("ENTMAX15_G1", "ENTMAX15")}
BOOKS = {"L20": (20, 0, 1.0, 0.0), "S10": (0, 10, 0.0, 1.0),
         "LS50": (20, 10, 0.5, 0.5)}
FEES = ((10, 0.0835), (30, 0.12))


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.parquet")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def catalog():
    locations = {
        "SELF": (ROOT / "outputs/dyt_cs_v1/specs.json", "base"),
        "ENTMAX15": (ROOT / "outputs/dyt_cs_v1/specs.json", "base"),
        "DYT_SELF": (ROOT / "outputs/dyt_cs_followup_v1/specs.json", "followup"),
        "ENTMAX15_G1": (ROOT / "outputs/dyt_cs_industry_v1/specs.json", "industry"),
    }
    rows = []
    for arm, (path, family) in locations.items():
        matches = [row for row in read(path) if row["arm"] == arm]
        assert sorted(row["seed"] for row in matches) == list(SEEDS)
        rows.extend(dict(row, family=family) for row in matches)
    return sorted(rows, key=lambda row: (ARMS.index(row["arm"]), row["seed"]))


def library(family: str) -> Path:
    return {
        "base": ROOT / "outputs/dyt_cs_v1/frozen_source",
        "followup": ROOT / "outputs/dyt_cs_followup_v1/frozen_source",
        "industry": ROOT / "outputs/dyt_cs_industry_v1/frozen_source",
    }[family]


def frozen_files():
    files = [PROTOCOL, Path(__file__).resolve(), SNAP / "manifest.json", EXECUTION,
             HISTORY / "manifest.json", TAPE, ELIGIBILITY,
             ROOT / "outputs/weekly_extension_v1/a001/complete.json",
             ROOT / "outputs/p6_reference_extension_v1/a001/execution.json",
             ROOT / "outputs/dyt_cs_v1/specs.json",
             ROOT / "outputs/dyt_cs_followup_v1/specs.json",
             ROOT / "outputs/dyt_cs_industry_v1/specs.json",
             ROOT / "outputs/dyt_cs_v1/validation_locks.json",
             ROOT / "outputs/dyt_cs_followup_v1/validation_locks.json",
             ROOT / "outputs/dyt_cs_industry_v1/validation_locks.json",
             ROOT / "outputs/dyt_cs_followup_v1/report/weekly.parquet",
             ROOT / "outputs/dyt_cs_industry_v1/report/weekly.parquet"]
    for folder in (SNAP, HISTORY):
        manifest = read(folder / "manifest.json")
        files.extend(folder / name for name in manifest["files"])
    for lib in {library(row["family"]) for row in catalog()}:
        files.extend(lib.rglob("*.py"))
    for row in catalog():
        run = Path(row["run"])
        files.extend([Path(row["test_scores"]), Path(row["test_scores"]).with_suffix(".json"),
                      Path(row["lock"]), run / "config.yaml", run / "preprocessing.json",
                      run / "distribution.json", run / "training_state.pt"])
        files.extend(run / f"epoch_{epoch}.pt" for epoch in range(1, 9))
    if ATTEMPT == "a004":
        parent = ROOT / "outputs/dyt_cs_independent_extension_v1/a003"
        files.append(parent / "input_manifest.json")
        for row in catalog():
            score = parent / "scores" / f"{row['arm']}_s{row['seed']}.parquet"
            files.extend([score, score.with_suffix(".json")])
    return sorted(set(path.resolve() for path in files))


def publish() -> None:
    if OUT.exists():
        raise FileExistsError(f"attempt already exists: {OUT}")
    SOURCE.mkdir(parents=True)
    frozen_script = SOURCE / "run_dyt_cs_independent_extension.py"
    frozen_protocol = SOURCE / PROTOCOL.name
    shutil.copy2(Path(__file__).resolve(), frozen_script)
    shutil.copy2(PROTOCOL, frozen_protocol)
    files = frozen_files()
    files.remove(Path(__file__).resolve())
    files.remove(PROTOCOL.resolve())
    files.extend([frozen_script, frozen_protocol])
    manifest = {
        "attempt": f"dyt-cs-independent-extension-{ATTEMPT}",
        "python": sys.version,
        "versions": {name: importlib.metadata.version(name)
                     for name in ("numpy", "pandas", "torch", "PyYAML", "pyarrow")},
        "files": {str(path): sha(path) for path in sorted(set(files))},
        "comparisons": PAIRS,
        "seeds": list(SEEDS),
        "new_dates": [str(day.date()) for day in NEW_DATES],
    }
    atomic_json(OUT / "input_manifest.json", manifest)
    command = [str(PYTHON), "-B", "-u", str(frozen_script), "run"]
    job = {
        "id": f"dyt_cs_independent_extension_{ATTEMPT}",
        "attempt": f"dyt-cs-independent-extension-{ATTEMPT}",
        "priority": 300 if ATTEMPT == "a001" else 1,
        "resource": "cpu",
        "cwd": str(SOURCE),
        "hash_manifest": str((OUT / "input_manifest.json").resolve()),
        "resume_safe": True,
        "max_command_restarts": 3,
        "commands": [command],
        "outputs": [str((OUT / "complete.json").resolve())],
        "env": {"QUANT_PROJECT_ROOT": str(ROOT), "DYT_CS_EXTENSION_ATTEMPT": ATTEMPT,
                "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"},
    }
    atomic_json(OUT / "job.json", job)
    inbox = WORKER / "queue/inbox" / f"{job['id']}.json"
    tmp = inbox.with_suffix(".partial.json")
    tmp.write_text(json.dumps(job, indent=2), encoding="utf8")
    tmp.replace(inbox)
    print(json.dumps({"published": job["id"], "manifest": sha(OUT / "input_manifest.json")}, indent=2))


def verify_manifest() -> None:
    manifest = read(OUT / "input_manifest.json")
    for name, digest in manifest["files"].items():
        path = Path(name)
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"frozen input drift: {path}")
    complete = read(ROOT / "outputs/weekly_extension_v1/a001/complete.json")
    assert [row["week"] for row in complete["anchors"]] == [str(d.date()) for d in NEW_DATES]
    assert [row["valid"] for row in complete["anchors"]] == [580, 580, 579, 579]
    execution = pd.read_parquet(EXECUTION, columns=["date", "symbol"])
    execution["date"] = pd.to_datetime(execution.date)
    assert execution.groupby("date").size().reindex(ALL_DATES).eq(580).all()


def activate(family: str):
    lib = library(family)
    sys.path[:0] = [str(lib / "scripts"), str(lib / "src")]
    import score_dataset_standard as scoring
    return scoring


def score(arm: str, seed: int) -> None:
    row = next(row for row in catalog() if row["arm"] == arm and row["seed"] == seed)
    scoring = activate(row["family"])
    run, lock_path = Path(row["run"]), Path(row["lock"])
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf8"))
    preprocessing = read(run / "preprocessing.json")
    scoring.financial_run_identity(run, cfg, preprocessing)
    epochs = scoring.members(run, cfg, lock_path)
    lock = read(lock_path)
    assert epochs == lock["epochs"]
    cfg = dict(cfg, cache_path=str(SNAP / "weekly.parquet"),
               market_path=str(SNAP / "market_features.csv"),
               universe_path=str(SNAP / "universe.csv"), scores_only=True,
               frozen_preprocessing=preprocessing)
    torch.set_num_threads(4)
    data = scoring.arrays(cfg)
    index = pd.DatetimeIndex(data[6]).get_indexer(ALL_DATES)
    assert min(index) >= 0 and np.all(np.diff(index) == 1)
    model = scoring.build_model(cfg, data[8], data[9]).cpu().eval()
    parts = []
    for epoch in epochs:
        model.load_state_dict(torch.load(run / f"epoch_{epoch}.pt", map_location="cpu", weights_only=True),
                              strict=True)
        prediction = scoring.predict(model, data, cfg, int(index[0]), int(index[-1] + 1), torch.device("cpu"))
        parts.append(prediction[scoring.score_columns(prediction)].assign(epoch=epoch))
    frame = pd.concat(parts, ignore_index=True)
    frame["date"] = pd.to_datetime(frame.date)
    old = pd.read_parquet(row["test_scores"])
    old["date"] = pd.to_datetime(old.date)
    key = ["date", "symbol", "epoch"]
    left = frame.loc[frame.date.isin(BRIDGE_DATES)].set_index(key).sort_index()
    right = old.loc[old.date.isin(BRIDGE_DATES)].set_index(key).sort_index()
    assert left.index.equals(right.index)
    errors = {}
    for column in sorted(set(left.columns) & set(right.columns)):
        if pd.api.types.is_bool_dtype(left[column]):
            np.testing.assert_array_equal(left[column].to_numpy(), right[column].to_numpy(),
                                          err_msg=f"{arm}/{seed}/{column}")
            errors[column] = 0.0
        elif pd.api.types.is_numeric_dtype(left[column]):
            a, b = left[column].to_numpy(), right[column].to_numpy()
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=2e-5, equal_nan=True,
                                       err_msg=f"{arm}/{seed}/{column}")
            errors[column] = float(np.nanmax(np.abs(a - b))) if np.isfinite(a - b).any() else 0.0
        else:
            pd.testing.assert_series_equal(left[column], right[column], check_names=False)
    out = OUT / "scores" / f"{arm}_s{seed}.parquet"
    atomic_parquet(out, frame)
    atomic_json(out.with_suffix(".json"), {"arm": arm, "seed": seed, "family": row["family"],
        "epochs": epochs, "rows": len(frame), "bridge_rows": len(left), "bridge_max_abs": errors,
        "scores_sha256": sha(out), "run": str(run), "run_config_sha256": sha(run / "config.yaml"),
        "lock": str(lock_path), "lock_sha256": sha(lock_path),
        "snapshot_sha256": sha(SNAP / "manifest.json")})
    print(f"scored {arm} seed {seed}: {len(frame)} rows", flush=True)


def fused_scores(row, raw: pd.DataFrame, side: str):
    from quant_mvp.financial_scoring import fuse_probability_epochs
    lock = read(Path(row["lock"]))
    return fuse_probability_epochs(raw, lock[f"{side}_epochs"])


def report() -> None:
    activate("base")
    from evaluate_dataset_three_year import phase_proxy, snapshot, score_pair, run_book
    old_base, old_schedule, _ = phase_proxy(HISTORY, snapshot(HISTORY), TAPE, ELIGIBILITY, phase="test")
    assert len(old_schedule) == 297 and old_schedule.date.iloc[-1] == BRIDGE_DATES[-1]
    extension = pd.read_parquet(EXECUTION)
    extension["date"] = pd.to_datetime(extension.date)
    new_base = extension.loc[extension.date.isin(NEW_DATES)].copy()
    full_base = pd.concat([old_base, new_base], ignore_index=True)
    new_schedule = (new_base[["date", "decision_at", "entry_at", "exit_at"]]
                    .drop_duplicates().sort_values("date"))
    new_schedule["label_available_at"] = new_schedule.exit_at.dt.normalize() + pd.Timedelta(hours=18)
    coverage = new_base.loc[new_base.eligibility_known].groupby("date").venue.nunique()
    new_schedule["short_venue_count"] = new_schedule.date.map(coverage).fillna(0).astype(int)
    full_schedule = pd.concat([old_schedule, new_schedule], ignore_index=True)
    assert len(full_schedule) == 301 and list(full_schedule.date.iloc[-4:]) == list(NEW_DATES)
    np.testing.assert_array_equal(full_schedule.exit_at.iloc[:-1], full_schedule.entry_at.iloc[1:])

    weeks = []
    rows = catalog()
    for row in rows:
        extension_scores = pd.read_parquet(OUT / "scores" / f"{row['arm']}_s{row['seed']}.parquet")
        extension_scores["date"] = pd.to_datetime(extension_scores.date)
        receipt = read(OUT / "scores" / f"{row['arm']}_s{row['seed']}.json")
        assert sha(OUT / "scores" / f"{row['arm']}_s{row['seed']}.parquet") == receipt["scores_sha256"]
        old_scores = pd.read_parquet(row["test_scores"])
        old_scores["date"] = pd.to_datetime(old_scores.date)
        raw = pd.concat([old_scores.loc[old_scores.date.lt(NEW_DATES[0])],
                         extension_scores.loc[extension_scores.date.isin(NEW_DATES)]],
                        ignore_index=True)
        long_score, short_score = (fused_scores(row, raw, side) for side in ("long", "short"))
        source = score_pair(full_base, long_score, short_score, full_schedule)
        for book, budget in BOOKS.items():
            for fee, borrow in FEES:
                week = run_book(source, full_schedule, budget, fee, borrow)[0]
                weeks.append(week.assign(arm=row["arm"], seed=row["seed"], book=book,
                                         trade_bps=fee, borrow_annual=borrow))
    weekly = pd.concat(weeks, ignore_index=True)
    assert not weekly.duplicated(["arm", "seed", "book", "trade_bps", "date"]).any()
    np.testing.assert_allclose(weekly.net, weekly.gross_ret - weekly.trading_cost - weekly.borrow_cost,
                               rtol=0, atol=1e-12)

    for arm, source_report in (("SELF", "followup"), ("DYT_SELF", "followup"),
                               ("ENTMAX15", "industry"), ("ENTMAX15_G1", "industry")):
        path = ROOT / f"outputs/dyt_cs_{source_report}_v1/report/weekly.parquet"
        expected = pd.read_parquet(path)
        expected = expected.loc[expected.phase.eq("test") & expected.arm.eq(arm) & ~expected.ensemble]
        actual = weekly.loc[weekly.arm.eq(arm) & weekly.date.lt(NEW_DATES[0])]
        key = ["seed", "book", "trade_bps", "borrow_annual", "date"]
        expected = expected.set_index(key).sort_index()
        actual = actual.set_index(key).sort_index()
        assert expected.index.equals(actual.index), arm
        for column in ("net", "gross_ret", "trading_cost", "borrow_cost", "turnover", "long_w", "short_w"):
            np.testing.assert_allclose(actual[column], expected[column], rtol=0, atol=1e-12,
                                       err_msg=f"prefix {arm}/{column}")

    tail = weekly.loc[weekly.date.isin(NEW_DATES)].copy()
    atomic_parquet(OUT / "weekly_full.parquet", weekly)
    atomic_parquet(OUT / "weekly_new.parquet", tail)
    detail, summaries = [], []
    for pair, (candidate, control) in PAIRS.items():
        for (book, fee, borrow, seed), group in tail.loc[tail.arm.isin((candidate, control))].groupby(
                ["book", "trade_bps", "borrow_annual", "seed"]):
            values = group.pivot(index="date", columns="arm", values=["net", "gross_ret", "turnover",
                                                                        "trading_cost", "borrow_cost"]).sort_index()
            assert len(values) == 4 and values.notna().all().all()
            delta = values.xs("net", axis=1)[candidate] - values.xs("net", axis=1)[control]
            for day in values.index:
                detail.append({"pair": pair, "candidate": candidate, "control": control, "seed": seed,
                    "book": book, "trade_bps": fee, "borrow_annual": borrow, "date": day,
                    "candidate_net": values.loc[day, ("net", candidate)],
                    "control_net": values.loc[day, ("net", control)], "delta": delta.loc[day]})
            summaries.append({"pair": pair, "candidate": candidate, "control": control, "seed": seed,
                "book": book, "trade_bps": fee, "borrow_annual": borrow,
                "candidate_compound": float(np.prod(1 + values.xs("net", axis=1)[candidate]) - 1),
                "control_compound": float(np.prod(1 + values.xs("net", axis=1)[control]) - 1),
                "mean_delta": float(delta.mean()), "positive_weeks": int((delta > 0).sum()),
                "gross_delta": float((values.xs("gross_ret", axis=1)[candidate] - values.xs("gross_ret", axis=1)[control]).mean()),
                "turnover_delta": float((values.xs("turnover", axis=1)[candidate] - values.xs("turnover", axis=1)[control]).mean()),
                "trading_cost_delta": float((values.xs("trading_cost", axis=1)[candidate] - values.xs("trading_cost", axis=1)[control]).mean()),
                "borrow_cost_delta": float((values.xs("borrow_cost", axis=1)[candidate] - values.xs("borrow_cost", axis=1)[control]).mean())})
    detail = pd.DataFrame(detail)
    per_seed = pd.DataFrame(summaries)
    aggregate = []
    for keys, group in per_seed.groupby(["pair", "candidate", "control", "book", "trade_bps", "borrow_annual"]):
        row = dict(zip(["pair", "candidate", "control", "book", "trade_bps", "borrow_annual"], keys))
        row.update(mean_delta=float(group.mean_delta.mean()), positive_seeds=int(group.mean_delta.gt(0).sum()),
                   seed_count=len(group), candidate_compound_mean=float(group.candidate_compound.mean()),
                   control_compound_mean=float(group.control_compound.mean()),
                   gross_delta=float(group.gross_delta.mean()), turnover_delta=float(group.turnover_delta.mean()),
                   trading_cost_delta=float(group.trading_cost_delta.mean()),
                   borrow_cost_delta=float(group.borrow_cost_delta.mean()))
        aggregate.append(row)
    aggregate = pd.DataFrame(aggregate)
    gates = []
    for pair in PAIRS:
        view = aggregate.loc[aggregate.pair.eq(pair) & aggregate.book.eq("LS50")].set_index("trade_bps")
        main = view.loc[10]
        stress = view.loc[30]
        main_pass = bool(main.mean_delta > 0 and main.positive_seeds >= 2)
        stress_pass = bool(stress.mean_delta > 0 and stress.positive_seeds >= 2)
        decision = "directionally_supported" if main_pass and stress_pass else ("mixed" if main_pass else "not_confirmed")
        gates.append({"pair": pair, "decision": decision, "main_pass": main_pass,
                      "stress_pass": stress_pass, "main_mean_delta": float(main.mean_delta),
                      "main_positive_seeds": int(main.positive_seeds),
                      "stress_mean_delta": float(stress.mean_delta),
                      "stress_positive_seeds": int(stress.positive_seeds)})
    detail.to_csv(OUT / "paired_weekly.csv", index=False)
    per_seed.to_csv(OUT / "paired_seed_summary.csv", index=False)
    aggregate.to_csv(OUT / "paired_aggregate.csv", index=False)
    pd.DataFrame(gates).to_csv(OUT / "gates.csv", index=False)
    artifacts = ["weekly_full.parquet", "weekly_new.parquet", "paired_weekly.csv",
                 "paired_seed_summary.csv", "paired_aggregate.csv", "gates.csv"]
    atomic_json(OUT / "complete.json", {"status": "complete", "prefix_weeks": 297, "new_weeks": 4,
        "score_members": 12, "dates": [str(day.date()) for day in NEW_DATES], "gates": gates,
        "artifacts": {name: sha(OUT / name) for name in artifacts},
        "input_manifest_sha256": sha(OUT / "input_manifest.json")})
    print(pd.DataFrame(gates).to_string(index=False), flush=True)


def run() -> None:
    verify_manifest()
    atomic_json(OUT / "preflight.json", {"pass": True, "input_manifest_sha256": sha(OUT / "input_manifest.json")})
    frozen = Path(__file__).resolve()
    for row in catalog():
        receipt = OUT / "scores" / f"{row['arm']}_s{row['seed']}.json"
        parquet = receipt.with_suffix(".parquet")
        if ATTEMPT == "a004" and not (receipt.is_file() and parquet.is_file()):
            parent = ROOT / "outputs/dyt_cs_independent_extension_v1/a003/scores" / parquet.name
            parent_receipt = parent.with_suffix(".json")
            evidence = read(parent_receipt)
            if evidence.get("scores_sha256") != sha(parent):
                raise ValueError(f"parent score receipt mismatch: {parent}")
            receipt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(parent, parquet)
            shutil.copy2(parent_receipt, receipt)
        if receipt.is_file() and parquet.is_file() and read(receipt).get("scores_sha256") == sha(parquet):
            continue
        subprocess.run([sys.executable, "-B", "-u", str(frozen), "score", row["arm"], str(row["seed"])],
                       cwd=SOURCE, check=True)
    subprocess.run([sys.executable, "-B", "-u", str(frozen), "report"], cwd=SOURCE, check=True)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "publish":
        publish()
    elif command == "run":
        run()
    elif command == "score":
        verify_manifest()
        score(sys.argv[2], int(sys.argv[3]))
    elif command == "report":
        verify_manifest()
        report()
    else:
        raise SystemExit(f"unknown command: {command}")
