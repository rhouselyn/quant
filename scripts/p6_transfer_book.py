"""Replay one-leg P6 transfers with the frozen direction, rank heads and real orders."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
import torch


SEEDS = range(42, 47)
ARMS = ("T2", "F432", "SERIAL_ID")
PHASES = ("validation", "history")
CONTROLS = ("HYBRID", "P6_LINEAR")
FEES = ((10, .0835), (30, .12))
KEY = ["date", "symbol"]
FIELDS = ["net", "gross_ret", "trading_cost", "borrow_cost", "turnover", "long_w", "short_w"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def note(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def verify(folder):
    manifest = read(folder / "complete.json")
    for name, digest in manifest["files"].items():
        assert sha(folder / name) == digest, (folder, name)
    return manifest


def finish(folder, **info):
    files = {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file() and p.name != "complete.json"}
    note(folder / "complete.json", dict(files=files, **info))


def prepare(root, project):
    """Pin official controls and retain the exact panel used for their execution."""
    target = root / "book_inputs"
    if target.exists():
        verify(target)
        return
    hybrid = project / "outputs/hybrid_benchmark_v1/a001"
    official = project / "outputs/p6_muon_linear_seeds_v1"
    old = project / "outputs/rank_risk_v1/a005"
    hashes = read(hybrid / "manifest.json")["files"]
    rank_locks = read(official / "all_validation_locked.json")
    rules = read(official / "rule_lock.json")
    features = rules["features"]
    assert len(features) == 30 and rules["seeds"] == list(SEEDS) and rules["rho"] == .25
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        out = Path(scratch) / "inputs"
        out.mkdir()
        sources = {}

        def check(path, expected=None):
            actual = sha(path)
            if expected is not None:
                assert expected == actual, path
            sources[path.relative_to(project).as_posix()] = actual
            return path

        def pinned(path):
            return check(path, hashes[str(path)])

        check(official / "rule_lock.json")
        check(official / "all_validation_locked.json")
        note(out / "rules.json", rules)
        shutil.copyfile(pinned(hybrid / "source/rank_risk_parent.py"), out / "rank_risk_parent.py")
        for seed in SEEDS:
            h = official / f"P6_MUON_SQRELU/seed{seed}"
            lock = read(check(h / "validation_lock.json", rank_locks[f"P6_MUON_SQRELU/{seed}"]))
            shutil.copyfile(check(h / "heads.pt", lock["heads_sha256"]), out / f"head-{seed}.pt")
        old_receipt = read(check(old / "complete.json"))["files"]
        for phase in PHASES:
            legacy = "test" if phase == "history" else phase
            hr = read(check(hybrid / f"{legacy}.json"))["files"]
            calendar_path = (old / "validation_calendar.csv" if phase == "validation" else
                             project / "outputs/bce_final_audit_v1/complete_calendar_signals.csv")
            calendar = pd.read_csv(pinned(calendar_path), parse_dates=["date"])
            calendar = calendar.set_index("date")["logit" if phase == "validation" else "fixed_5"]
            assert len(calendar) == (153 if phase == "validation" else 295)
            order_dir = official / f"orders/{legacy}/P6_MUON_SQRELU_linear"
            frame = pd.read_parquet(pinned(order_dir / "L20.parquet"),
                                    columns=KEY + ["amount", "short_ok", "long_entry", "short_entry",
                                    "long_close", "short_close", "long_r", "short_r", "exit_week",
                                    "borrow_days", "entry_at", "exit_at", "encoder_score", *features])
            frame = frame.loc[frame.date.isin(calendar.index)].sort_values(KEY).copy()
            frame["available"] = np.isfinite(frame.pop("encoder_score"))
            assert not frame.duplicated(KEY).any() and frame.groupby("date").size().eq(580).all()
            frame.to_parquet(out / f"{phase}-frame.parquet", index=False)
            calendar.rename("logit").to_frame().to_parquet(out / f"{phase}-signal.parquet")
            hybrid_orders = f"{legacy}_orders.parquet"
            orders = pd.read_parquet(check(hybrid / hybrid_orders, hr[hybrid_orders])).assign(control="HYBRID")
            ranks = pd.read_parquet(pinned(order_dir / "ranks.parquet"), filters=[("long_n", "=", 0)])
            ranks = ranks.loc[ranks.date.isin(calendar.index)].copy()
            ranks = ranks.sort_values(["date", "side", "mean_rank", "symbol"])
            ranks["rank"] = ranks.groupby(["date", "side"]).cumcount() + 1
            ranks = ranks.loc[ranks["rank"] <= ranks.side.map({"long": 20, "short": 10})]
            ranks["side"] = ranks.side.map({"long": 1, "short": -1})
            rosters = pd.concat([orders, ranks.assign(control="P6_LINEAR")[orders.columns]], ignore_index=True)
            rosters.to_parquet(out / f"{phase}-orders.parquet", index=False)
            weeks = f"{legacy}_weeks.parquet"
            a = pd.read_parquet(check(hybrid / weeks, hr[weeks])).assign(control="HYBRID")
            b = pd.read_parquet(check(old / weeks, old_receipt[weeks]), filters=[("arm", "=", "top_equal")])
            cols = ["date", "control", "fee", *FIELDS]
            pd.concat([a[cols], b.assign(control="P6_LINEAR")[cols]]).to_parquet(
                out / f"{phase}-reference.parquet", index=False)
        finish(out, sources=sources)
        out.rename(target)


def member_score(score, lock_path, phase, seed, index):
    lock = read(lock_path)
    meta = read(score.with_suffix(".json"))
    assert lock["seed"] == seed and lock["validation_weeks"] == 153 and lock["budget"] == 8
    assert meta["scores_sha256"] == sha(score)
    expected_stage = "validation" if phase == "validation" else "test"
    assert meta["stage"] == expected_stage
    if phase == "validation":
        assert lock["validation_scores_sha256"] == meta["scores_sha256"]
    else:
        assert meta["lock_sha256"] == sha(lock_path)
    assert meta["config_sha256"] == lock["config_sha256"]
    assert meta["preprocessing_sha256"] == lock["preprocessing_sha256"]
    legs = [lock[f"{side}_epochs"] for side in ("long", "short")]
    epochs = sorted(set(legs[0]) | set(legs[1]))
    assert all(len(set(e)) == len(e) == 3 for e in legs)
    assert set(epochs).issubset(meta["epochs"])
    for epoch in epochs:
        assert lock["checkpoint_sha256"][str(epoch)] == meta["checkpoint_sha256"][str(epoch)]
    f = pd.read_parquet(score, columns=KEY + ["epoch", "score", "available"],
                        filters=[("epoch", "in", epochs)])
    f.date = pd.to_datetime(f.date)
    f = f.loc[f.date.isin(index.get_level_values("date"))]
    assert not f.duplicated(KEY + ["epoch"]).any()
    mat = f.pivot(index=KEY, columns="epoch", values="score").sort_index()
    mask = f.pivot(index=KEY, columns="epoch", values="available").sort_index()
    assert mat.index.equals(index) and set(mat.columns) == set(epochs)
    assert np.isfinite(mat).equals(mask) and mask.eq(mask.iloc[:, 0], axis=0).all().all()
    fused = {}
    for side, window in zip(("long", "short"), legs):
        val = pd.Series(np.mean(mat[window].to_numpy().T, axis=0), index=index, dtype=np.float64)
        # Full decision-time universe, population standard deviation after raw-unit fusion.
        fused[side] = val.groupby(level="date").transform(lambda s: (s-s.mean()) / (s.std(ddof=0)+1e-12))
    return pd.DataFrame(fused)


def rank_one(values, features, allowed, head, side):
    """Full eligible ordering, with the frozen .25*tanh correction only on the top pool."""
    ids = np.flatnonzero(allowed)
    # Frame sorted by symbol so stable sorting has the reference tie-break.
    ids = ids[np.argsort(-values[ids], kind="stable")]
    size, cutoff = (100, 20) if side == "long" else (50, 10)
    pool = ids[:size]
    if pool.size == 0:
        return ids, ids
    base = values[pool]
    boundary = base[min(len(pool), cutoff)-1]
    x = np.column_stack((features[pool], base, np.arange(1, len(pool)+1)/len(pool), base-boundary))
    assert np.isfinite(x).all()
    x = torch.tensor((x-head["center"].numpy()) / head["scale"].numpy(), dtype=torch.float32)
    state = head["state"]
    out = torch.nn.functional.linear(x, state["0.weight"], state["0.bias"]).flatten()
    corrected = base + .25 * torch.tanh(out).numpy()
    chosen = pool[np.lexsort((pool, -corrected))]
    return ids, np.concatenate((chosen, ids[size:]))


def ranked_names(rows, fused, heads, features):
    symbols = rows.symbol.to_numpy()
    assert rows.symbol.is_monotonic_increasing
    matrix = rows[features].to_numpy(float)
    known = rows.available.to_numpy(bool)
    amount = rows.amount.where(known & rows.amount.gt(0) & np.isfinite(rows.amount))
    short_ok = (amount.rank(pct=True).gt(.6) & rows.short_ok).to_numpy()
    groups = {"direct_long": [], "linear_long": [], "linear_short": []}
    for seed in SEEDS:
        scores = fused[seed]
        for side, mask in (("long", known), ("short", short_ok)):
            values = scores[side].to_numpy()
            np.testing.assert_array_equal(np.isfinite(values), known)
            direct, linear = rank_one(values if side == "long" else -values, matrix, mask, heads[seed][side], side)
            groups["linear_" + side].append(linear)
            if side == "long":
                groups["direct_long"].append(direct)
    result = {}
    for key, orders in groups.items():
        allowed = np.sort(orders[0])
        total = np.zeros(len(symbols), dtype=np.int64)
        for order in orders:
            np.testing.assert_array_equal(np.sort(order), allowed)
            total[order] += np.arange(len(order))
        ranked = allowed[np.argsort(total[allowed], kind="stable")]
        result[key] = symbols[ranked[:10 if key.endswith("short") else 20]].tolist()
    return result


def run_phase(root, out, arm, phase, parent, baseline_specs):
    data = root / "book_inputs"
    frame = pd.read_parquet(data / f"{phase}-frame.parquet")
    signal = pd.read_parquet(data / f"{phase}-signal.parquet").logit
    original = pd.read_parquet(data / f"{phase}-orders.parquet")
    references = pd.read_parquet(data / f"{phase}-reference.parquet")
    schedule = frame[["date", "entry_at", "exit_at"]].drop_duplicates()
    np.testing.assert_array_equal(schedule.date, signal.index)
    features = read(data / "rules.json")["features"]
    heads = {seed: torch.load(data / f"head-{seed}.pt", map_location="cpu", weights_only=True) for seed in SEEDS}
    index = frame.set_index(KEY).index
    fused = {}
    for seed in SEEDS:
        if baseline_specs is not None:
            spec = baseline_specs[seed]
            score = Path(spec["validation_scores" if phase == "validation" else "test_scores"])
            lock = Path(spec["lock"])
        else:
            folder = root / f"members/{arm}-{seed}"
            score, lock = folder / f"{phase}.parquet", folder / "selection/lock.json"
        selected = member_score(score, lock, phase, seed, index)
        fused[seed] = dict(tuple(selected.groupby(level="date")))
    rosters = {}
    for day, group in frame.groupby("date", sort=False):
        rosters[day] = ranked_names(group, {s: fused[s][day] for s in SEEDS}, heads, features)
    source = {(c, d, s): g.sort_values("rank").symbol.tolist() for (c, d, s), g in
              original.groupby(["control", "date", "side"])}
    weeks, events, lists, measurements = [], [], [], []
    for control in CONTROLS:
        for leg in ("BASE", "LONG", "SHORT"):
            if baseline_specs is not None and leg != "BASE":
                continue
            plans = {}
            for date, z in signal.items():
                old_long, old_short = (source.get((control, date, side), []) for side in (1, -1))
                candidate = rosters[date]
                if baseline_specs is not None:
                    assert candidate["linear_long"] == source.get(("P6_LINEAR", date, 1), []), date
                    assert candidate["linear_short"] == old_short, date
                l = (candidate["direct_long" if control == "HYBRID" else "linear_long"]
                     if leg == "LONG" else old_long)
                s = candidate["linear_short"] if leg == "SHORT" else old_short
                for sign, basket, prior in ((1, l, old_long), (-1, s, old_short)):
                    for n, symbol in enumerate(basket, 1):
                        lists.append((phase, control, leg, date, sign, n, symbol, symbol in prior))
                side, names, k = (1, l, 20) if z > 0 else (-1, s, 10)
                plans[date] = {(side, symbol): 1/k for symbol in names} if pd.notna(z) else {}
            for fee, borrow in FEES:
                w, e = parent.replay(frame, signal.index, (20, 10, 0., 0.), fee, borrow,
                                     target_picker=lambda g, *_: plans[g.date.iloc[0]])
                w = w.merge(schedule, on="date", validate="one_to_one")
                ref = references.loc[references.control.eq(control) & references.fee.eq(fee)].set_index("date").loc[w.date]
                if leg == "BASE":
                    np.testing.assert_allclose(w[FIELDS], ref[FIELDS], rtol=0, atol=1e-12)
                tag = dict(arm=arm, control=control, leg=leg, phase=phase)
                weeks.append(w.assign(fee=fee, **tag))
                if fee == 10:
                    events.append(e.assign(**tag))
                measurements.append(dict(fee=fee, weeks=len(w), **tag, **parent.independently_calculated(w),
                    mean_bps=w.net.mean()*1e4, **parent.paired(w.net.to_numpy(), ref.net.to_numpy())))
    pd.concat(weeks, ignore_index=True).to_parquet(out / f"{phase}-weeks.parquet", index=False)
    pd.concat(events, ignore_index=True).to_parquet(out / f"{phase}-events.parquet", index=False)
    pd.DataFrame(lists, columns=["phase","control","leg","date","side","rank","symbol","in_original"]
                 ).to_parquet(out / f"{phase}-rosters.parquet", index=False)
    pd.DataFrame(measurements).to_csv(out / f"{phase}-metrics.csv", index=False)


def replay(root, arm, baseline_specs=None):
    inputs = root / "book_inputs"
    verify(inputs)
    os.environ.setdefault("QUANT_PROJECT_ROOT", str(root))
    sys.path.insert(0, str(inputs))
    import rank_risk_parent as parent
    target = root / "book_results" / arm
    if target.exists():
        verify(target)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        tmp = Path(scratch) / "result"
        tmp.mkdir()
        for phase in PHASES:
            print(arm, phase, flush=True)
            run_phase(root, tmp, arm, phase, parent, baseline_specs)
        finish(tmp, arm=arm, inputs=sha(inputs / "complete.json"), controls=list(CONTROLS))
        tmp.rename(target)


def report(root):
    folder = root / "book_results"
    records = []
    for arm in ARMS:
        verify(folder / arm)
        for phase in PHASES:
            records.append(pd.read_csv(folder / arm / f"{phase}-metrics.csv"))
    table = pd.concat(records, ignore_index=True)
    keys = ["phase","control","fee"]
    metrics = ["cumulative","cagr","sharpe","max_drawdown","mean_bps"]
    base = table.loc[table.leg.eq("BASE")]
    assert base.groupby(keys)[metrics].nunique().eq(1).all().all()
    table = table.loc[table.leg.ne("BASE")].merge(base.drop_duplicates(keys)[keys+metrics], on=keys,
                                                   validate="many_to_one", suffixes=("", "_base"))
    for col in metrics:
        table["delta_" + col] = table[col] - table[col+"_base"]
    assert len(table) == 48
    path = folder / "paired.csv"
    tmp = path.with_suffix(".partial")
    table.to_csv(tmp, index=False)
    tmp.replace(path)
    note(folder / "complete.json", dict(files={path.name:sha(path)}, rows=len(table),
         controls=list(CONTROLS), arms={arm:sha(folder/arm/"complete.json") for arm in ARMS}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["prepare", "audit", "replay", "report"])
    cli.add_argument("--root", type=Path, default=Path.cwd())
    cli.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    cli.add_argument("--arm", choices=ARMS)
    args = cli.parse_args()
    root, project = args.root.resolve(), args.project.resolve()
    torch.set_num_threads(1)
    if args.action == "prepare":
        prepare(root, project)
    elif args.action == "audit":
        specs = read(project / "outputs/p6_muon_linear_seeds_v1/specs.json")
        replay(root, "parent_audit", {s["seed"]:s for s in specs})
    elif args.action == "report":
        report(root)
    elif args.arm:
        replay(root, args.arm)
    else:
        cli.error("replay requires --arm")
