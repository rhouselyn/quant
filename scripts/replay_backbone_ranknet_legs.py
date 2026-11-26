"""Cross locked B0 and RankNet legs without retraining or changing the BCE signal."""
from pathlib import Path

import numpy as np
import pandas as pd

from complementary_books_data import parquet, read, sha256, write
from complementary_books_report import condition, forecast, ledger, paired, summary
from run_backbone_complementarity import (FEES, HIST, OLD, ROOT, TAPE, evaluation_frame,
                                           fuse_epochs, nominal, score_pair, targets)


PARENT = ROOT / "outputs/backbone_ranknet_seeds_v1"
OUT = ROOT / "outputs/backbone_ranknet_legs_v1"
PROTOCOL = ROOT / "docs/research_20261119_ranknet_legs_protocol.md"
TRAINING = ROOT / "outputs/backbone_complementarity_v1/training_portfolios.json"
SEEDS = (43, 44, 45, 46)
MIXES = ("B0", "RANK_SHORT", "RANK_LONG", "RANK")


def load_scores():
    parent_files = read(PARENT / "complete.json")["input_hashes"]
    frozen_data = (OLD, TAPE, TAPE.with_name("eligibility.parquet"), HIST / "manifest.json", TRAINING)
    inputs = [Path(__file__), PROTOCOL, PARENT / "complete.json", *frozen_data]
    for name in ("input_manifest.json", "specs.json", "validation_locks.json", "weekly.parquet"):
        path = PARENT / name
        assert sha256(path) == parent_files[name]
        inputs.append(path)
    frozen = read(PARENT / "input_manifest.json")["inputs"]
    for path in frozen_data:
        assert sha256(path) == frozen[str(path)]
    for name in ("complementary_books_data.py", "complementary_books_report.py", "eval_weekly_architecture.py",
                 "evaluate_dataset_three_year.py", "run_backbone_complementarity.py", "eval_dataset_experiments.py",
                 "r1111_common.py"):
        path = ROOT / "scripts" / name
        original = ROOT / "outputs/backbone_complementarity_v1/source/scripts" / name
        assert sha256(path) == sha256(original), name
        inputs.append(path)
    locks = read(PARENT / "validation_locks.json")
    specs = read(PARENT / "specs.json")
    assert {(s["seed"], s["arm"]) for s in specs} == {(s, a) for s in SEEDS for a in ("B0", "RANK")}
    scores = {}
    for spec in specs:
        seed, arm = spec["seed"], spec["arm"]
        past, lock_path, old_lock, run = (Path(spec[k]) for k in ("history", "lock", "history_lock", "run"))
        lock, meta = read(lock_path), read(past.with_suffix(".json"))
        assert locks[f"{seed}/{arm}"] == sha256(lock_path) and lock == read(old_lock)
        assert lock["seed"] == seed and lock["validation_weeks"] == 153
        assert meta["scores_sha256"] == sha256(past) and meta["lock_sha256"] == sha256(old_lock)
        assert meta["snapshot_id"] == read(HIST / "manifest.json")["snapshot_id"]
        for e, digest in lock["checkpoint_sha256"].items():
            assert meta["checkpoint_sha256"][e] == digest == sha256(run / f"epoch_{e}.pt")
        raw = pd.read_parquet(past)
        raw.date = pd.to_datetime(raw.date)
        scores[seed, arm] = tuple(fuse_epochs(raw, lock[f"{leg}_epochs"]) for leg in ("long", "short"))
        inputs += [past, past.with_suffix(".json"), lock_path, old_lock]
    write(OUT / "input_manifest.json", {str(path): sha256(path) for path in inputs})
    return scores


def portfolios(frame, schedule, b0, rank):
    base = targets(score_pair(frame, *b0, schedule))
    source = score_pair(frame, *rank, schedule)
    both = targets(source)
    short = targets(score_pair(frame, b0[0], rank[1], schedule))
    long = {}
    for date, rows in source.groupby("date", sort=True):
        fixed_short = base[date][1]
        eligible = rows.loc[np.isfinite(rows.score_long) & np.isfinite(rows.score_short)
                            & ~rows.symbol.isin(fixed_short)]
        new_long = eligible.sort_values(["score_long", "symbol"], ascending=[False, True]).head(20)
        long[date] = (tuple(new_long.symbol), fixed_short)
        assert short[date][0] == base[date][0] and long[date][1] == base[date][1]
        assert not (set(long[date][0]) & set(fixed_short))
        assert not (set(short[date][0]) & set(short[date][1]))
    return dict(zip(MIXES, (base, short, long, both)))


def comparisons(weekly):
    result = []
    for (signal, fee), group in weekly.groupby(["signal", "fee"]):
        table = group.pivot(index="date", columns=["arm", "seed"], values="net").sort_index()
        assert len(table) == 295 and table.notna().all().all()
        for scope, keep in (("full", table.index.year <= 2026), ("through_2025", table.index.year < 2026)):
            for arm in (*MIXES[1:], "interaction"):
                if arm == "interaction":
                    raw = table["RANK"] - table["RANK_SHORT"] - table["RANK_LONG"] + table["B0"]
                    log = np.log1p(table["RANK"]) - np.log1p(table["RANK_SHORT"]) - np.log1p(table["RANK_LONG"]) + np.log1p(table["B0"])
                else:
                    raw = table[arm] - table["B0"]
                    log = np.log1p(table[arm]) - np.log1p(table["B0"])
                summed = log[keep].sum(axis=0)
                result.append(dict(scope=scope, signal=signal, fee=int(fee), arm=arm, weeks=int(keep.sum()),
                                   seeds_positive=int((summed > 0).sum()), log_gap_pct=100 * summed.mean(),
                                   **paired(raw.mean(axis=1).to_numpy(), keep)))
    return pd.DataFrame(result)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = load_scores()
    _, frame, schedule = evaluation_frame("test")
    signal = pd.read_csv(OLD, parse_dates=["date"]).set_index("date").reindex(schedule.date)
    assert signal.fixed_5.notna().all()
    shares = {"fixed50": dict.fromkeys(schedule.date, .5),
              "frozen_bce": dict(zip(schedule.date, signal.fixed_5.gt(0).astype(float)))}
    thresholds = read(TRAINING)["thresholds"]
    keep = schedule.date.dt.year.to_numpy() < 2026
    assert keep.sum() == 255 and len(keep) == 295
    for leg in scores.values():
        for side in leg:
            assert set(schedule.date) <= set(side.date)
    metrics, annual, conditionals, changes, directions, books = [], [], [], [], [], []
    for seed in SEEDS:
        print(f"Replaying seed {seed}", flush=True)
        allowed = schedule.date
        arms = portfolios(frame, schedule, tuple(s[s.date.isin(allowed)] for s in scores[seed, "B0"]),
                          tuple(s[s.date.isin(allowed)] for s in scores[seed, "RANK"]))
        reference = nominal(frame, arms["B0"])
        weak = [(reference[:, i] < cutoff) & (reference[:, i] < 0) for i, cutoff in enumerate(thresholds)]
        for arm, selected in arms.items():
            for i, side in enumerate(("long", "short")):
                diff = [set(positions[i]) != set(arms["B0"][d][i]) for d, positions in selected.items()]
                rank_diff = [set(positions[i]) != set(arms["RANK"][d][i]) for d, positions in selected.items()]
                changes.append(dict(seed=seed, arm=arm, side=side,
                                    changes_vs_b0=sum(diff), changes_vs_rank=sum(rank_diff)))
            for execution, share in shares.items():
                for fee, borrow in FEES:
                    info = dict(seed=seed, arm=arm, signal=execution, fee=fee, borrow=borrow)
                    w = ledger(frame, schedule, selected, share, fee, borrow)
                    np.testing.assert_array_equal(w.date, schedule.date)
                    books.append(w.assign(**info))
                    annual.extend(dict(**info, year=int(y), **summary(g)) for y, g in w.groupby(w.date.dt.year))
                    for scope, mask in (("full", np.ones(len(w), dtype=bool)), ("through_2025", keep)):
                        g = w.loc[mask]
                        metrics.append(dict(**info, scope=scope, **summary(g)))
                        if execution == "fixed50":
                            conditionals.append(dict(**info, scope=scope,
                                                     **condition(2*g.long_net.to_numpy(), 2*g.short_net.to_numpy(),
                                                                 weak[0][mask], weak[1][mask])))
                            directions.append(dict(**info, scope=scope, **forecast(
                                2*(g.long_net-g.short_net).to_numpy(), signal.fixed_5.to_numpy()[mask])))
    week = pd.concat(books, ignore_index=True)
    index = ["date", "seed", "arm", "signal", "fee"]
    assert len(week) == 4*4*2*2*295 and not week.duplicated(index).any()
    old = pd.read_parquet(PARENT / "weekly.parquet").query("phase == 'test'").drop(columns="phase")
    current = week.query("arm in ['B0', 'RANK']")
    pd.testing.assert_frame_equal(old.set_index(index).sort_index().sort_index(axis=1),
                                  current.set_index(index).sort_index().sort_index(axis=1), check_exact=True)
    parquet(OUT / "weekly.parquet", week)
    frames = dict(performance=metrics, yearly=annual, complementarity=conditionals, membership=changes,
                  bce_direction=directions, paired=comparisons(week))
    for name, data in frames.items():
        pd.DataFrame(data).to_csv(OUT / f"{name}.csv", index=False)
    files = [OUT / "input_manifest.json", OUT / "weekly.parquet", *[OUT / f"{n}.csv" for n in frames]]
    write(OUT / "complete.json", dict(weeks=len(week), exact_parent_weekly_rows=len(old),
                                     files={p.name: sha256(p) for p in files}))
    print(f"Complete: {len(week)} rows; {len(old)} parent rows matched exactly", flush=True)


if __name__ == "__main__":
    main()
