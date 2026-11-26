"""Frozen B0 candidate reranking; train only on separately supplied causal OOF rows."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from threadpoolctl import threadpool_limits
import yaml

from evaluate_dataset_three_year import run_book
from replay_longshort_prediction import CATALOG, ROOT, STANDARD, TAPE, metrics, paired, phase_proxy, score_members, score_pair, snapshot
from eval_weekly_architecture import pick_targets, zscore
from r1111_common import sha256

BOOKS = {"L20": (20, 0, 1., 0.), "S10": (0, 10, 0., 1.), "LS50": (20, 10, .5, .5)}
SIDES = {"long": (1, 20, 100), "short": (-1, 10, 50)}


def candidates(frame, side, exclude=()):
    known = frame.loc[np.isfinite(frame.score_long) & np.isfinite(frame.score_short)]
    if side == "short":
        liquid = known.loc[np.isfinite(known.amount) & known.amount.gt(0)]
        known = liquid.loc[liquid.amount.rank(pct=True).gt(.6) & liquid.short_ok & ~liquid.symbol.isin(exclude)]
    return known.sort_values(["score_"+side, "symbol"], ascending=[side == "short", True]).head(SIDES[side][2])


def attach_features(source, weekly, features):
    raw = pd.read_parquet(weekly, columns=["date", "symbol", *features])
    raw["date"] = pd.to_datetime(raw.date)
    raw["symbol"] = raw.symbol.astype(str)
    source = source.drop(columns=[c for c in features if c in source]).copy()
    source["date"] = pd.to_datetime(source.date)
    source["symbol"] = source.symbol.astype(str)
    return source.merge(raw, on=["date", "symbol"], how="left", validate="one_to_one")


def inputs(pool, side, features):
    sign, k, _ = SIDES[side]
    b = sign*pool["score_"+side].to_numpy(float)
    rank = np.arange(1, len(pool)+1)
    boundary = b[min(k, len(b))-1]
    x = np.column_stack([pool[features].to_numpy(float), b, rank/max(len(b), 1), b-boundary])
    assert np.isfinite(x).all(), "Missing contemporaneous features in scored candidate"
    return x, b, rank


def model_for(kind, dim):
    model = nn.Sequential(nn.Linear(dim, 1)) if kind == "linear" else nn.Sequential(
        nn.Linear(dim, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def training_rows(source, features, side):
    cutoff = pd.Timestamp("2018-01-01", tz="Asia/Shanghai")
    rows = []
    for day, frame in source.groupby("date", sort=True):
        assert day < pd.Timestamp("2018-01-01")
        excluded = candidates(frame, "long").symbol.head(20) if side == "short" else ()
        pool = candidates(frame, side, excluded)
        if len(pool) < 2:
            continue
        x, b, rank = inputs(pool, side, features)
        maturity = pd.to_datetime(pool.label_available_at, utc=True)
        valid = pool[side+"_r"].notna().to_numpy() & maturity.lt(cutoff).to_numpy()
        assert not (pool[side+"_r"].notna() & maturity.isna()).any()
        decision = pd.to_datetime(pool.decision_at, utc=True)
        assert (maturity.loc[valid] > decision.loc[valid]).all()
        sign = SIDES[side][0]
        r = sign*pool[side+"_r"].to_numpy(float)
        ix = np.flatnonzero(valid)
        i, j = np.triu_indices(len(ix), 1)
        i, j = ix[i], ix[j]
        delta = r[i]-r[j]
        keep = delta != 0
        i, j, delta = i[keep], j[keep], delta[keep]
        if not len(i):
            continue
        weight = (.1 + np.exp(-abs(rank[i]-SIDES[side][1])/10)
                  + np.exp(-abs(rank[j]-SIDES[side][1])/10))*np.minimum(abs(delta)/.03, 3)
        rows.append(dict(date=day, x=x, b=b, i=i, j=j, y=np.sign(delta), weight=weight))
    assert len(rows) >= 40, f"Only {len(rows)} mature training weeks for {side}"
    return rows


def scale_rows(rows):
    # Each decision week has equal mass in the feature fit as in the loss.
    center = np.mean([r["x"].mean(0) for r in rows], axis=0)
    variance = np.mean([((r["x"]-center)**2).mean(0) for r in rows], axis=0)
    scale = np.maximum(np.sqrt(variance), 1e-6)
    tensor_rows = []
    for r in rows:
        t = {k: torch.as_tensor(v, dtype=torch.long if k in ("i", "j") else torch.float32)
             for k, v in r.items() if k != "date"}
        t["x"] = torch.tensor((r["x"]-center)/scale, dtype=torch.float32)
        tensor_rows.append(t)
    return center, scale, tensor_rows


def loss_for(model, row):
    delta = .25*torch.tanh(model(row["x"]).squeeze(-1))
    q = row["b"]+delta
    loss = (row["weight"]*F.softplus(-row["y"]*(q[row["i"]]-q[row["j"]]))).mean()
    return loss + .01*delta.square().mean()


@torch.no_grad()
def order(pool, side, features, fitted):
    if pool.empty:
        return pool
    x, b, _ = inputs(pool, side, features)
    if fitted is None:
        delta = np.zeros(len(pool))
    else:
        model, center, scale = fitted
        delta = .25*torch.tanh(model(torch.tensor((x-center)/scale, dtype=torch.float32)).squeeze(-1)).numpy()
    assert np.isfinite(delta).all() and np.max(abs(delta)) <= .250001
    return pool.assign(priority=b+delta).sort_values(["priority", "symbol"], ascending=[False, True])


def reranked(source, features, fitted, book):
    frames = []
    for day, frame in source.groupby("date", sort=True):
        frame = frame.copy()
        long = order(candidates(frame, "long"), "long", features, fitted.get("long"))
        excluded = long.symbol.head(BOOKS[book][0])
        short = order(candidates(frame, "short", excluded), "short", features, fitted.get("short"))
        # Finite rank encodings preserve the original information/eligibility mask.
        # All outsiders remain below the candidate pool; their mutual order is retained.
        for side, pool in (("long", long), ("short", short)):
            col = "score_"+side
            valid = np.isfinite(frame.score_long) & np.isfinite(frame.score_short)
            outsiders = frame.loc[valid & ~frame.symbol.isin(pool.symbol)].sort_values(
                [col, "symbol"], ascending=[side == "short", True])
            names = list(pool.symbol)+list(outsiders.symbol)
            ranks = pd.Series(np.arange(len(names), dtype=float), index=names)
            frame.loc[valid, col] = frame.loc[valid, "symbol"].map(ranks)*(1 if side == "short" else -1)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def yearly_stats(book):
    result = metrics(book)
    levels = np.r_[1., np.cumprod(1+book.net.to_numpy())]
    result.update(cumulative=float(levels[-1]-1), max_drawdown=float(np.max(1-levels/np.maximum.accumulate(levels))),
                  weeks=len(book), first_date=str(book.date.min().date()), last_date=str(book.date.max().date()))
    return result


def self_check():
    torch.manual_seed(42)
    row = dict(x=torch.randn(8, 6), b=torch.arange(8, dtype=torch.float32)/8,
               i=torch.tensor([0, 1, 2]), j=torch.tensor([4, 5, 6]),
               y=torch.ones(3), weight=torch.ones(3))
    for kind in ("linear", "mlp"):
        model = model_for(kind, 6)
        assert torch.equal(model(row["x"]), torch.zeros(8, 1))
        loss = loss_for(model, row)
        loss.backward()
        assert torch.isfinite(loss) and model[-1].weight.grad.abs().sum() > 0
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(dict(date=pd.Timestamp("2017-01-06"), symbol=[f"s{i:03}" for i in range(200)],
        score_long=rng.normal(size=200), score_short=rng.normal(size=200), amount=np.arange(1, 201),
        short_ok=True, feature=rng.normal(size=200)))
    for book, spec in BOOKS.items():
        altered = reranked(frame, ["feature"], {}, book)
        assert pick_targets(frame, *spec) == pick_targets(altered, *spec)
        shuffled = reranked(frame.sample(frac=1, random_state=7), ["feature"], {}, book)
        assert pick_targets(altered, *spec) == pick_targets(shuffled, *spec)
    frame["short_ok"] = False
    assert candidates(frame, "short").empty
    assert not any(k[0] == -1 for k in pick_targets(reranked(frame, ["feature"], {}, "LS50"), *BOOKS["LS50"]))
    print("self-check: zero residual/selection, pair gradient, permutation and empty short pool passed", flush=True)


def main(args):
    self_check()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inputs_hash = {str(p): sha256(p) for p in (args.train_source, args.train_weekly, Path(__file__))}
    (out/"input_manifest.json").write_text(json.dumps(inputs_hash, indent=2), encoding="utf-8")
    record = next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"] == "B0")
    paths = [Path(record[k]) for k in ("run", "validation_scores", "lock", "test_scores")]
    cfg = yaml.safe_load((paths[0]/"config.yaml").read_text(encoding="utf-8"))
    features = cfg["feature_names"]
    train = attach_features(pd.read_parquet(args.train_source), args.train_weekly, features)
    for column in ("score_long", "score_short"):
        train[column] = train.groupby("date")[column].transform(zscore)
    dirs = [STANDARD/"snapshots"/p for p in ("validation", "history")]
    manifests = [snapshot(d) for d in dirs]
    proxies = [phase_proxy(d, m, TAPE, TAPE.with_name("eligibility.parquet"), phase=p)
               for d, m, p in zip(dirs, manifests, ("validation", "test"))]
    members, hashes = score_members([(*paths, record)], *manifests, TAPE, proxies[0][2])
    _, scores = next(iter(members.values()))
    sources = {}
    frame, schedule, _ = proxies[0]
    sources["validation"] = attach_features(score_pair(frame, scores["validation"]["long"], scores["validation"]["short"], schedule),
                                             dirs[0]/"weekly.parquet", features)
    vschedule = proxies[0][1]
    for book, spec in BOOKS.items():
        base, _ = run_book(sources["validation"], vschedule, spec, 10, .0835)
        zero, _ = run_book(reranked(sources["validation"], features, {}, book), vschedule, spec, 10, .0835)
        np.testing.assert_allclose(base.net, zero.net, rtol=0, atol=1e-12)
    selected, selections, traces = {}, [], []
    for kind in ("linear", "mlp"):
        selected[kind] = {}
        for side in SIDES:
            raw_rows = training_rows(train, features, side)
            center, scale, rows = scale_rows(raw_rows)
            torch.manual_seed(42)
            model = model_for(kind, len(center))
            opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
            best, state = -np.inf, None
            book = "L20" if side == "long" else "S10"
            for epoch in range(1, 13):
                model.train()
                losses = []
                for ix in torch.randperm(len(rows)).tolist():
                    loss = loss_for(model, rows[ix])
                    assert torch.isfinite(loss)
                    opt.zero_grad(); loss.backward(); opt.step()
                    losses.append(float(loss.detach()))
                model.eval()
                frame = reranked(sources["validation"], features, {side: (model, center, scale)}, book)
                ledger, _ = run_book(frame, vschedule, BOOKS[book], 10, .0835)
                stat = yearly_stats(ledger)
                traces.append(dict(kind=kind, side=side, epoch=epoch, train_loss=np.mean(losses),
                                   train_weeks=len(rows), validation_sharpe=stat["sharpe"]))
                if stat["sharpe"] > best:
                    best, state, best_epoch = stat["sharpe"], copy.deepcopy(model.state_dict()), epoch
                print(f"{kind}/{side} epoch={epoch} loss={np.mean(losses):.6g} val_sharpe={stat['sharpe']:.4f}", flush=True)
            model.load_state_dict(state)
            selected[kind][side] = (model, center, scale)
            selections.append(dict(kind=kind, side=side, epoch=best_epoch, validation_sharpe=best,
                                   train_weeks=len(rows), first_train=str(raw_rows[0]["date"]), last_train=str(raw_rows[-1]["date"])))
    checkpoint = {kind: {side: dict(state=model.state_dict(), center=torch.tensor(center), scale=torch.tensor(scale))
                        for side, (model, center, scale) in heads.items()} for kind, heads in selected.items()}
    torch.save(checkpoint, out/"heads.pt")
    inputs_hash[str(paths[2])] = sha256(paths[2])
    (out/"validation_lock.json").write_text(json.dumps(dict(selections=selections, input_hashes=inputs_hash,
        baseline_hashes=hashes, heads_sha256=sha256(out/"heads.pt"), rho=.25, epochs=12, seed=42), indent=2), encoding="utf-8")
    pd.DataFrame(traces).to_csv(out/"training.csv", index=False)
    frame, schedule, _ = proxies[1]
    sources["test"] = attach_features(score_pair(frame, scores["test"]["long"], scores["test"]["short"], schedule),
                                       dirs[1]/"weekly.parquet", features)
    stats, years, weeks, pairs = [], [], [], []
    archive = pd.read_parquet(ROOT/"outputs/group_fox_v1/report/weekly.parquet")
    for phase, (_, schedule, _) in zip(("validation", "test"), proxies):
        source = sources[phase]
        for book, spec in BOOKS.items():
            frames = {"b0": source} | {kind: reranked(source, features, heads, book) for kind, heads in selected.items()}
            for fee, borrow in ((10, .0835), (30, .12)):
                ledgers = {}
                for arm, frame in frames.items():
                    ledger, _ = run_book(frame, schedule, spec, fee, borrow)
                    if arm == "b0" and fee == 10:
                        portfolio = record["id"]
                        ref = archive.query("phase==@phase and portfolio==@portfolio and book==@book and trade_bps==@fee "
                                            "and borrow_annual==@borrow and missing_penalty==0 and coverage_scope=='full_calendar'")
                        np.testing.assert_array_equal(ledger.date, ref.date)
                        np.testing.assert_allclose(ledger.net, ref.net, rtol=0, atol=1e-12)
                    case = dict(phase=phase, book=book, arm=arm, trade_bps=fee, borrow_annual=borrow)
                    ledgers[arm] = ledger
                    stats.append(dict(**case, **yearly_stats(ledger)))
                    weeks.append(ledger.assign(**case))
                    for year, group in ledger.groupby(ledger.date.dt.year):
                        years.append(dict(**case, year=int(year), partial_year=int(year)==2026, **yearly_stats(group)))
                for arm in ("linear", "mlp"):
                    pairs.append(dict(phase=phase, book=book, arm=arm, trade_bps=fee,
                                      **paired(ledgers[arm].net.to_numpy(), ledgers["b0"].net.to_numpy())))
        print(f"{phase}: replay complete", flush=True)
    for name, rows in (("metrics", stats), ("yearly", years), ("paired", pairs)):
        pd.DataFrame(rows).to_csv(out/f"{name}.csv", index=False)
    pd.concat(weeks, ignore_index=True).to_parquet(out/"weekly.parquet", index=False)
    (out/"complete.json").write_text(json.dumps(dict(status="complete", rows=len(pd.concat(weeks)),
        lock_sha256=sha256(out/"validation_lock.json")), indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train-source", type=Path)
    p.add_argument("--train-weekly", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--self-check", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if args.self_check:
            self_check()
        else:
            if any(v is None for v in (args.train_source, args.train_weekly, args.out)):
                p.error("--train-source, --train-weekly and --out are required")
            main(args)
