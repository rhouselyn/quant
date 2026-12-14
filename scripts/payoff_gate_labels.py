"""Causal prefix rosters for the hybrid payoff-state experiment."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

FEATURES = "ret1 ret2 ret5 ret10 ret20 ret60 oc hl close_pos vol5 vol20 vol60 mom5 mom20 mom60 vlog vchg volume_z5 volume_z20 volume_z60 range5 range20 range60 amount_z20 d_on d_in dfront d_onn d_back d_mon".split()
KEY = ["date", "symbol"]
SEEDS = (42, 43, 44, 45, 46)
CUTOFF = pd.Timestamp("2018-01-01", tz="Asia/Shanghai")


def states(long, short):
    long, short = np.broadcast_arrays(long, short)
    assert np.isfinite(long).all() and np.isfinite(short).all()
    return np.where((long <= 0) & (short <= 0), 0,
                    np.where((long > 0) & (short > 0), 1, 2)).astype(np.int64)


def prefix_metadata(root, seed):
    folder = (root / "outputs/rolling_anchor_rerank_v1" if seed == 42 else
              root / f"outputs/rolling_anchor_seeds_v1/seed{seed}")
    return folder / "B0/vectors/train.json"


def b0_runs(root, seed):
    return [Path(item["run"]) for item in json.loads(prefix_metadata(root, seed).read_text(encoding="utf8"))["models"]]


def check_chunk(frame, days):
    actual = pd.DatetimeIndex(frame.date.unique()).sort_values()
    pd.testing.assert_index_equal(actual, pd.DatetimeIndex(days), check_names=False)
    assert not frame.duplicated(KEY).any() and np.isfinite(frame.encoder_score).all()


def inference(run, root):
    import yaml
    from quant_mvp.financial_return import build_model
    from quant_mvp.hierarchy_data import arrays
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf8"))
    pre = json.loads((run / "preprocessing.json").read_text(encoding="utf8"))
    snap = root / "outputs/dataset_v2/snapshots/BQ_F0_r2"
    cfg.update(cache_path=str(snap / "weekly.parquet"), market_path=str(snap / "market_features.csv"),
               universe_path=str(snap / "universe.csv"), scores_only=True, frozen_preprocessing=pre)
    data = arrays(cfg)
    model = build_model(cfg, data[8], data[9]).eval()
    model.load_state_dict(torch.load(run / "epoch_8.pt", weights_only=True, map_location="cpu"))
    model.requires_grad_(False)
    return cfg, data, model


@torch.inference_mode()
def score_rows(cfg, data, model, days):
    from quant_mvp.hierarchy_engine import make_batch
    dates, symbols = pd.DatetimeIndex(data[6]), pd.Index(data[7])
    ts = dates.get_indexer(days)
    assert (ts >= 0).all()
    score = model(*make_batch(data, ts, cfg, torch.device("cpu")))[2].numpy()
    result = []
    for j, t in enumerate(ts):
        mask = data[4][t]
        result.append(pd.DataFrame(dict(date=dates[t], symbol=symbols[mask], encoder_score=score[j, mask],
                                        fold_cutoff=pd.Timestamp(cfg["fit_cutoff"]))))
    return pd.concat(result, ignore_index=True)


def export_b0(root, out, seed, save, sha):
    original = pd.read_parquet(root / "outputs/tail_rerank_v1/oof_source.parquet")
    days = pd.DatetimeIndex(sorted(original.date.unique()))
    if seed == 42:
        frame = original.loc[np.isfinite(original.score_long), KEY + ["score_long", "fold_cutoff"]].rename(columns={"score_long": "encoder_score"})
    else:
        chunks = out / f"b0_chunks_{seed}"
        chunks.mkdir(exist_ok=True)
        pieces = []
        for run in b0_runs(root, seed):
            import yaml
            cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf8"))
            year = pd.Timestamp(cfg["fit_cutoff"]).year
            selected = days[(days.year < 2014) if year == 2010 else (days.year >= 2014)]
            tasks = [(start, selected[start:start + 4]) for start in range(0, len(selected), 4)]
            todo = [(start, ds) for start, ds in tasks if not (chunks / f"{year}_{start:03d}.parquet").exists()]
            loaded = inference(run, root) if todo else None
            for start, ds in tasks:
                path = chunks / f"{year}_{start:03d}.parquet"
                if not path.exists():
                    f = score_rows(*loaded, ds)
                    save(path, lambda p: f.to_parquet(p, index=False))
                f = pd.read_parquet(path)
                check_chunk(f, ds)
                pieces.append(f)
                print("B0 scalar prefix", seed, year, start + len(ds), len(selected), flush=True)
            del loaded
        frame = pd.concat(pieces, ignore_index=True)
    assert not frame.duplicated(KEY).any() and len(frame) == 147358
    known = original.loc[np.isfinite(original.score_long), KEY]
    pd.testing.assert_frame_equal(frame[KEY].sort_values(KEY).reset_index(drop=True),
                                  known.sort_values(KEY).reset_index(drop=True), check_dtype=False)
    path = out / f"b0_{seed}.parquet"
    save(path, lambda p: frame.to_parquet(p, index=False))
    return dict(seed=seed, rows=len(frame), weeks=frame.date.nunique(), sha256=sha(path))


def short_pool(frame, exclude=()):
    known = frame.loc[np.isfinite(frame.score_long) & np.isfinite(frame.score_short)]
    liquid = known.loc[np.isfinite(known.amount) & known.amount.gt(0)]
    return liquid.loc[liquid.amount.rank(pct=True).gt(.6) & liquid.short_ok & ~liquid.symbol.isin(exclude)].sort_values(["score_short", "symbol"])


def inputs(pool):
    pool = pool.head(50)
    b = -pool.score_short.to_numpy(float)
    rank = np.arange(1, len(pool) + 1)
    x = np.column_stack([pool[FEATURES], b, rank / len(pool), b - b[min(10, len(b)) - 1]])
    assert np.isfinite(x).all()
    return x, b, rank


def pair_rows(source, cutoff):
    rows = []
    for day, frame in source.groupby("date", sort=True):
        if day >= cutoff.tz_localize(None):
            continue
        # Preserve the original short-head fitting algorithm's per-member L20 exclusion.
        known = frame[np.isfinite(frame.score_long) & np.isfinite(frame.score_short)]
        excluded = known.sort_values(["score_long", "symbol"], ascending=[False, True]).symbol.head(20)
        pool = short_pool(frame, excluded).head(50)
        if len(pool) < 2:
            continue
        x, b, rank = inputs(pool)
        valid = pool.short_r.notna() & pool.label_available_at.lt(cutoff)
        assert pool.loc[valid, "label_available_at"].gt(pool.loc[valid, "decision_at"]).all()
        ix = np.flatnonzero(valid)
        i, j = np.triu_indices(len(ix), 1)
        i, j = ix[i], ix[j]
        delta = -pool.short_r.to_numpy(float)[i] + pool.short_r.to_numpy(float)[j]
        keep = np.isfinite(delta) & (delta != 0)
        i, j, delta = i[keep], j[keep], delta[keep]
        if not len(i):
            continue
        weight = (.1 + np.exp(-abs(rank[i] - 10) / 10) + np.exp(-abs(rank[j] - 10) / 10)) * np.minimum(abs(delta) / .03, 3)
        rows.append(dict(date=day, x=x, b=b, i=i, j=j, y=np.sign(delta), weight=weight,
                         last_known=pool.loc[valid, "label_available_at"].max()))
    assert len(rows) >= 40
    return rows


def pair_loss(model, row):
    delta = .25 * torch.tanh(model(row["x"]).flatten())
    q = row["b"] + delta
    return (row["weight"] * F.softplus(-row["y"] * (q[row["i"]] - q[row["j"]]))).mean() + .01 * delta.square().mean()


def fit_prefix(source, cutoff, seed, path, save, epochs=12):
    raw = pair_rows(source, cutoff)
    center = np.mean([r["x"].mean(0) for r in raw], axis=0)
    scale = np.maximum(np.sqrt(np.mean([((r["x"] - center) ** 2).mean(0) for r in raw], axis=0)), 1e-6)
    rows = [{k: torch.as_tensor((v - center) / scale if k == "x" else v,
                               dtype=torch.long if k in ("i", "j") else torch.float32)
             for k, v in row.items() if k not in ("date", "last_known")} for row in raw]
    torch.manual_seed(seed)
    model = nn.Linear(33, 1)
    nn.init.zeros_(model.weight); nn.init.zeros_(model.bias)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    cp = None
    if path.exists():
        cp = torch.load(path, weights_only=True, map_location="cpu")
        assert cp["cutoff"] == cutoff.isoformat() and cp["seed"] == seed
        np.testing.assert_array_equal(cp["center"], center)
        np.testing.assert_array_equal(cp["scale"], scale)
        model.load_state_dict(cp["model"]); opt.load_state_dict(cp["optimizer"]); torch.set_rng_state(cp["rng"])
    for epoch in range(1 if cp is None else cp["epoch"] + 1, epochs + 1):
        losses = []
        for ix in torch.randperm(len(rows)).tolist():
            loss = pair_loss(model, rows[ix]); assert torch.isfinite(loss)
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        cp = dict(model=copy.deepcopy(model.state_dict()), optimizer=opt.state_dict(), rng=torch.get_rng_state(),
                  epoch=epoch, cutoff=cutoff.isoformat(), seed=seed, center=torch.tensor(center), scale=torch.tensor(scale),
                  weeks=len(rows), last_label=max(r["last_known"] for r in raw).isoformat())
        save(path, lambda p: torch.save(cp, p))
        print("short prefix", cutoff.year, seed, epoch, float(np.mean(losses)), flush=True)
    return model.eval(), center, scale, cp


@torch.inference_mode()
def short_order(frame, fitted):
    pool = short_pool(frame)
    if pool.empty:
        return pool.symbol.tolist()
    top = pool.head(50)
    x, b, _ = inputs(top)
    model, center, scale = fitted[:3]
    priority = b + .25 * torch.tanh(model(torch.tensor((x - center) / scale, dtype=torch.float32)).flatten()).numpy()
    chosen = top.assign(priority=priority).sort_values(["priority", "symbol"], ascending=[False, True]).symbol.tolist()
    return chosen + pool.iloc[len(top):].symbol.tolist()


def rank_mean(orders):
    assert len(orders) == 5 and all(set(v) == set(orders[0]) for v in orders)
    total = sum((pd.Series(np.arange(len(v)), index=v) for v in orders))
    return total.rename("rank_sum").rename_axis("symbol").reset_index().sort_values(["rank_sum", "symbol"]).symbol.tolist()


def training_labels(root, out, save, dump):
    sessions = pd.read_parquet(root / "outputs/dataset_v2/snapshots/BQ_F0_r2/sessions.parquet").set_index("date")
    p6 = [pd.read_parquet(root / f"outputs/p6_muon_linear_seeds_v1/P6_MUON_SQRELU/seed{s}/oof_source.parquet") for s in SEEDS]
    base = pd.read_parquet(root / "outputs/tail_rerank_v1/oof_source.parquet")
    b0 = [pd.read_parquet(out / f"b0_{s}.parquet").set_index(KEY).encoder_score for s in SEEDS]
    groups = [{d: g for d, g in f.groupby("date", sort=True)} for f in p6]
    basegroups = dict(tuple(base.groupby("date", sort=True)))
    bgroups = [{d: v.droplevel("date") for d, v in z.groupby(level="date")} for z in b0]
    target_dates = pd.DatetimeIndex(json.loads((root / "outputs/bce_old_roster_vectors_v1/dates.json").read_text(encoding="utf8"))["train"])
    records, rosters, fits = [], [], []
    for year in range(2012, 2018):
        cutoff = pd.Timestamp(str(year), tz="Asia/Shanghai")
        fitted = [fit_prefix(f, cutoff, s, out / f"short_{year}_{s}.pt", save) for s, f in zip(SEEDS, p6)]
        fits.extend(dict(year=year, seed=s, train_weeks=cp["weeks"], last_label=cp["last_label"]) for s, (*_, cp) in zip(SEEDS, fitted))
        for day in target_dates[target_dates.year == year]:
            if day not in groups[0] or day not in basegroups:
                continue
            cal = sessions.loc[day]
            if not (cal.decision_at < cal.entry_at < cal.exit_at < CUTOFF):
                continue
            frames = [g[day] for g in groups]
            assert all(f.fold_cutoff.le(f.decision_at).all() for f in frames)
            orders = [v[day].sort_values(ascending=False, kind="stable").index.tolist() for v in bgroups]
            longs = rank_mean(orders)[:20]
            shorts = rank_mean([short_order(f, h) for f, h in zip(frames, fitted)])[:10]
            if len(longs) != 20 or len(shorts) != 10:
                continue
            g = basegroups[day].set_index("symbol")
            values, known, cover = [], [], []
            for side, names, cap, sign in (("long", longs, 20, 1), ("short", shorts, 10, -1)):
                rows = g.reindex(names)
                ok = rows[side + "_r"].notna() & rows.label_available_at.ge(cal.exit_at) & rows.label_available_at.lt(CUTOFF)
                cover.append(int(ok.sum()))
                values.append(float(sign * rows[side + "_r"].where(ok, 0.).sum() / cap))
                if ok.any(): known.append(rows.loc[ok, "label_available_at"].max())
                rosters.extend(dict(date=day, side=side, rank=i, symbol=n, payoff_known=bool(v)) for i, (n, v) in enumerate(zip(names, ok), 1))
            if cover[0] < 16 or cover[1] < 8:
                continue
            days = (cal.exit_at - cal.entry_at).total_seconds() / 86400
            long, short = values[0] - .002, values[1] - .002 - .0835 * days / 365
            records.append(dict(date=day, long=long, short=short, state=int(states(long, short)),
                                known=max(known), long_valid=cover[0], short_valid=cover[1], prefix_cutoff=cutoff))
        print("training label year", year, "total", len(records), flush=True)
    frame = pd.DataFrame(records).sort_values("date")
    assert len(frame) >= 100 and frame.date.is_unique and frame.known.lt(CUTOFF).all()
    assert set(frame.state) == {0, 1, 2}
    for name, f in (("training_labels.parquet", frame), ("training_rosters.parquet", pd.DataFrame(rosters))):
        save(out / name, lambda p: f.to_parquet(p, index=False))
    dump("labels_ready.json", dict(weeks=len(frame), first=str(frame.date.min().date()), last=str(frame.date.max().date()),
         counts=frame.state.value_counts().sort_index().to_dict(), fits=fits,
         limits="Prefix heads use fixed 12 epochs, training short eligibility is the frozen liquidity proxy; representations are the frozen incumbent's in-sample training features."))
