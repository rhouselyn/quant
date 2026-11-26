"""Replay the frozen BCE with new short rankings only on the long-to-short transition."""
from pathlib import Path

import numpy as np
import pandas as pd

from complementary_books_data import parquet, read, sha256, write
from complementary_books_report import ledger, paired, summary
from r1111_common import perf_summary
from run_backbone_complementarity import FEES, HIST, OLD, ROOT, TAPE, evaluation_frame, fuse_epochs, score_pair, targets


BASE = ROOT / "outputs/backbone_short_ranknet_v1"
PAIRS = ROOT / "outputs/backbone_ranknet_seeds_v1"
PRIOR = ROOT / "outputs/backbone_short_ranknet_attribution_v1"
OUT = ROOT / "outputs/backbone_short_ranknet_transition_v1"
PROTOCOL = ROOT / "docs/research_20261120_short_ranknet_transition_protocol.md"
INDEX = ["date", "seed", "arm", "signal", "fee"]
CONTROLS = {"B0": "B0", "RANK_SHORT": "RANK", "SHORT_ONLY": "SHORT_ONLY"}
NEW = "FIRST_SHORT"


def inputs():
    manifests = [base / "complete.json" for base in (BASE, PAIRS, PRIOR)]
    parent, pairs, prior = map(read, manifests)
    used = [PROTOCOL, Path(__file__), *manifests]
    for batch, hashes, names in ((BASE, parent["files"], ("weekly.parquet", "input_manifest.json", "specs.json", "validation_locks.json")),
                                  (PAIRS, pairs["input_hashes"], ("specs.json", "validation_locks.json")),
                                  (PRIOR, {"largest_weeks.csv": prior["files"]["largest_weeks"]}, ("largest_weeks.csv",))):
        for name in names:
            path = batch / name
            assert sha256(path) == hashes[name], path
            used.append(path)
    frozen = read(BASE / "input_manifest.json")["inputs"]
    for path in [OLD, TAPE, TAPE.with_name("eligibility.parquet"), HIST / "manifest.json"]:
        assert sha256(path) == frozen[str(path)], path
        used.append(path)
    return used


def scores(schedule, used):
    fit = {}
    for batch in (PAIRS, BASE):
        locks = read(batch / "validation_locks.json")
        for s in read(batch / "specs.json"):
            arm, seed = s["arm"], s["seed"]
            path, lock = Path(s["history"]), Path(s["lock"])
            meta_path = path.with_suffix(".json")
            history_lock = Path(s.get("history_lock", s["lock"]))
            identity = read(lock)
            key = str(seed) if batch == BASE else f"{seed}/{arm}"
            assert locks[key] == sha256(lock) and read(history_lock) == identity
            meta = read(meta_path)
            assert meta["lock_sha256"] == sha256(history_lock) and meta["scores_sha256"] == sha256(path)
            assert meta["epochs"] == identity["epochs"] and meta["checkpoint_sha256"] == identity["checkpoint_sha256"]
            raw = pd.read_parquet(path)
            raw.date = pd.to_datetime(raw.date)
            raw = raw.loc[raw.date.isin(schedule.date)]
            sides = ("long", "short") if arm == "B0" else ("short",)
            fit[seed, arm] = {side: fuse_epochs(raw, identity[f"{side}_epochs"]) for side in sides}
            used.extend([path, meta_path, lock, history_lock])
    assert set(fit) == {(s, a) for s in range(43, 47) for a in CONTROLS.values()}
    return fit


def replay(frame, schedule, fit, long):
    first_short = ~long & long.shift(fill_value=False)
    assert not first_short.iloc[0]
    assert first_short[long.index.year < 2026].sum() == 25
    share = long.astype(float).to_dict()
    weeks = []
    for seed in range(43, 47):
        print(f"Replaying seed {seed}", flush=True)
        b0 = fit[seed, "B0"]
        books = {arm: targets(score_pair(frame, b0["long"], fit[seed, model]["short"], schedule))
                 for arm, model in CONTROLS.items()}
        for basket in books.values():
            assert all(basket[d][0] == books["B0"][d][0] for d in schedule.date)
        books[NEW] = {d: books["SHORT_ONLY" if first_short.at[d] else "B0"][d] for d in schedule.date}
        for arm, book in books.items():
            for fee, borrow in FEES:
                w = ledger(frame, schedule, book, share, fee, borrow)
                weeks.append(w.assign(seed=seed, arm=arm, signal="frozen_bce", fee=fee, borrow=borrow))
    w = pd.concat(weeks, ignore_index=True)
    assert len(w) == 9440 and not w.duplicated(INDEX).any()
    old = pd.read_parquet(BASE / "weekly.parquet").query("signal == 'frozen_bce'")
    control = w[w.arm.isin(CONTROLS)]
    pd.testing.assert_frame_equal(control.set_index(INDEX).sort_index().sort_index(axis=1),
                                  old.set_index(INDEX).sort_index().sort_index(axis=1), check_exact=True)
    gross = w.pivot(index=["date", "seed", "fee"], columns="arm", values="gross_ret")
    on = gross.index.get_level_values("date").map(first_short).to_numpy()
    np.testing.assert_array_equal(gross[NEW], np.where(on, gross.SHORT_ONLY, gross.B0))
    w["first_short"] = w.date.map(first_short)
    return w


def metrics(w):
    target = pd.read_csv(PRIOR / "largest_weeks.csv", parse_dates=["date"]).query("reference=='B0' and scope=='all_years'")
    fixed = pd.DatetimeIndex(target.sort_values("rank").date)
    t = w[w.fee.eq(10)].pivot(index="date", columns=["arm", "seed"], values="net").sort_index()
    diff = (t[NEW]-t.B0).mean(axis=1)
    chosen = diff[diff.index.year < 2026].nlargest(5)
    assert len(fixed) == len(chosen) == 5 and (chosen > 0).all()
    masks = {"full": np.full(len(t), True), "through_2025": t.index.year < 2026}
    cuts = []
    for policy, dates in (("prior", fixed), ("own", chosen.index)):
        for rank, d in enumerate(dates, 1):
            cuts.append(dict(policy=policy, rank=rank, date=d, first_short=bool(w.loc[w.date.eq(d), "first_short"].iloc[0]),
                             transition_net_delta_bp=diff.at[d]*1e4))
        for n in (1, 3, 5):
            masks[f"{policy}_top{n}"] = masks["through_2025"] & ~t.index.isin(dates[:n])
    perf, comparisons = [], []
    for (arm, seed, fee), g in w.groupby(["arm", "seed", "fee"]):
        np.testing.assert_array_equal(g.date, t.index)
        for scope, keep in masks.items():
            retained = g[keep]
            if scope in ("full", "through_2025"):
                stats = summary(retained)
            else:
                path = perf_summary(retained.net)
                stats = dict(weeks=len(retained), net_pct=100*path["total"], max_drawdown=path["max_drawdown"],
                             mean_bp=1e4*retained.net.mean())
            perf.append(dict(arm=arm, seed=seed, fee=fee, scope=scope, **stats))
    p = pd.DataFrame(perf)
    for fee, group in w.groupby("fee"):
        t = group.pivot(index="date", columns=["arm", "seed"], values="net").sort_index()
        for ref in CONTROLS:
            delta = t[NEW]-t[ref]
            for scope, keep in masks.items():
                s = p.query("fee==@fee and scope==@scope").pivot(index="seed", columns="arm", values="max_drawdown")
                comparison = s[NEW] - s[ref]
                comparisons.append(dict(fee=fee, reference=ref, scope=scope, weeks=int(keep.sum()),
                                        seeds_positive=int((delta[keep].mean() > 0).sum()),
                                        mdd_delta_pp=100*comparison.mean(),
                                        **paired(delta.mean(axis=1).to_numpy(), keep)))
    return {"performance": p, "paired": pd.DataFrame(comparisons), "excluded_dates": pd.DataFrame(cuts)}


def main():
    used = inputs()
    _, frame, schedule = evaluation_frame("test")
    logits = pd.read_csv(OLD, parse_dates=["date"]).set_index("date").fixed_5.reindex(schedule.date)
    assert logits.notna().all() and len(logits) == 295
    w = replay(frame, schedule, scores(schedule, used), logits.gt(0))
    OUT.mkdir(parents=True, exist_ok=True)
    parquet(OUT / "weekly.parquet", w)
    outputs = metrics(w)
    for name, data in outputs.items():
        data.to_csv(OUT / f"{name}.csv", index=False)
    paths = [OUT / "weekly.parquet", *[OUT / f"{n}.csv" for n in outputs]]
    write(OUT / "complete.json", dict(weeks=len(w), exact_controls=7080, inputs={str(p): sha256(p) for p in used},
                                      files={p.name: sha256(p) for p in paths}))
    print("9440 weeks replayed; all 7080 historical control rows matched exactly.", flush=True)


if __name__ == "__main__":
    main()
