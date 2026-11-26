"""Full-history stock-input refits followed by stock-long / bought-put execution."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import torch
import yaml

import run_stock_option_joint as joint
import run_io_ho_mo_hedge as option
from io_weekly_data import curve, daily_features, expiry_dates, RELEASE
from quant_mvp.dataset_store import load_dataset
from quant_mvp.long_only import performance
from r1111_common import sha256, write_json
from run_io_weekly import calendar, MULTIPLIER, COSTS, TICK

BATCH = "stock_option_short_v2"
FIT_END = pd.Timestamp("2023-01-01")
VALID_END = pd.Timestamp("2024-07-01")
TEST_END = pd.Timestamp("2026-01-01")
DEPENDENCIES = ("p4_p6_short_ranknet_v1", "anchor_judge_seeds_v1", "bce_week_components_v1")


def configure(root):
    joint.BATCH = BATCH
    joint.FIRST_TRAIN = pd.Timestamp("2000-01-01")
    joint.FIRST_VALIDATION = FIT_END
    joint.FIRST_HISTORICAL = VALID_END
    option.ROOT = root
    option.OUT = root / "outputs/io_ho_mo_hedge_v1"
    option.PARENT = root / "outputs/io_weekly_v1"


def prepare(root, out):
    if (out / "manifest.json").exists():
        joint.verify(out)
        return
    snapshot = joint.snapshot_path(root)
    manifest = joint.read(snapshot / "manifest.json")
    for name, digest in manifest["files"].items():
        assert sha256(snapshot / name) == digest
    original = root / "outputs/dataset_v2/exploratory_F0/runs/research_B0_F0_s42_a1/config.yaml"
    cfg = yaml.safe_load(original.read_text(encoding="utf-8"))
    schedule = joint.stock_schedule(root)
    dates = schedule.index
    train_end = int(dates.searchsorted(FIT_END))
    validation = joint.phase_schedule(schedule.loc[dates < VALID_END], FIT_END, joint.local_cut(VALID_END))
    historical = joint.phase_schedule(schedule.loc[dates < TEST_END], VALID_END, joint.local_cut(TEST_END))
    valid_end = dates.get_loc(validation.index[-1]) + 1
    total_end = dates.get_loc(historical.index[-1]) + 1
    cfg.update(cache_path=str(snapshot / "weekly.parquet"), labels_path=str(snapshot / "labels.parquet"),
               market_path=str(snapshot / "market_features.csv"), universe_path=str(snapshot / "universe.csv"),
               snapshot_manifest=str(snapshot / "manifest.json"), train_end=train_end, valid_end=valid_end,
               n_days=valid_end, fit_cutoff=joint.local_cut(FIT_END).isoformat(),
               selection_at=joint.local_cut(VALID_END).isoformat(), outer_start=joint.local_cut(VALID_END).isoformat(),
               outer_end=joint.local_cut(TEST_END).isoformat(), evidence_scope=BATCH,
               epochs=8, save_epoch_scores=False, save_epoch_checkpoints=True)
    data = joint.hierarchy_data.arrays(cfg)
    archive, _ = load_dataset(root / "data/ashare_v2", "option_daily", release=RELEASE, venues=["CFFEX"])
    archive["trade_date"] = pd.to_datetime(archive.trade_date)
    index_parts, option_parts, panels, tapes = [], [], [], []
    last = schedule.last_session.iloc[:total_end]
    for product, code in joint.PRODUCTS.items():
        index = option.index_data(product)
        close = np.log(index.close.where(index.close.gt(0)))
        ret = close.diff()
        volume = index.volume.where(index.volume.gt(0))
        extra = pd.DataFrame({"ret5": close.diff(5), "ret22": close.diff(22),
                              "rv5": 252 * ret.pow(2).rolling(5).mean(),
                              "rv22": 252 * ret.pow(2).rolling(22).mean(),
                              "volume_rel22": np.log(volume / volume.rolling(22).mean())})
        index_parts.append(extra.reindex(last).set_axis(last.index).add_prefix(product + "_"))
        chain = archive.loc[archive.underlying.eq(code)].copy()
        sessions = pd.DatetimeIndex(chain.trade_date.unique()).sort_values()
        months = chain.symbol.str.extract(rf"^{product}(\d{{4}})-")[0]
        assert months.notna().all()
        chain["expiry"] = months.map(expiry_dates(months.unique(), sessions))
        cached = out / f"surface_{product}.parquet"
        if cached.exists():
            surface = pd.read_parquet(cached)
        elif product == "IO":
            surface = pd.read_parquet(root / "outputs/io_weekly_v1/iv_surface.parquet")
            surface.to_parquet(cached, index=False)
        else:
            _, _, surface = curve(chain.loc[chain.trade_date.isin(last)], index.close)
            surface.to_parquet(cached, index=False)
        features = daily_features(chain, surface, index)[["iv30", "skew30", "term"]]
        weekly = features.reindex(last).set_axis(last.index)
        weekly["option_complete"] = weekly.notna().all(axis=1).astype(float)
        option_parts.append(weekly.add_prefix(product + "_"))
        weeks = calendar(sessions)
        weeks = weeks.loc[weeks.date.lt(TEST_END)].reset_index(drop=True)
        weeks["phase"] = np.where(weeks.date.lt(FIT_END), "train",
                                  np.where(weeks.date.lt(VALID_END), "validation", "historical"))
        cutoff = pd.to_datetime(weeks.phase.map(dict(train=FIT_END, validation=VALID_END, historical=TEST_END)))
        weeks["mature"] = (weeks.exit + pd.Timedelta(hours=18)).lt(cutoff)
        if (out / "option_panel.parquet").exists() and (out / "option_trades.parquet").exists():
            panels.append(pd.read_parquet(out / "option_panel.parquet").query("product == @product"))
            tapes.append(pd.read_parquet(out / "option_trades.parquet").query("product == @product"))
        else:
            panel, trades, _ = option.product_panel(archive, weeks, product)
            panels.append(panel.assign(product=product))
            tapes.append(trades.assign(product=product))
    panel = pd.concat(panels, ignore_index=True)
    trades = pd.concat(tapes, ignore_index=True)
    panel.to_parquet(out / "option_panel.parquet", index=False)
    trades.to_parquet(out / "option_trades.parquet", index=False)
    raw = pd.concat(index_parts + option_parts, axis=1)
    names = raw.columns[~raw.columns.str.endswith("option_complete")]
    fit = raw.loc[raw.index < FIT_END, names]
    learned = fit.count().ge(2) & fit.std(ddof=0).gt(0)
    mean, std = fit.mean().fillna(0), fit.std(ddof=0).where(learned, 1.)
    extra = raw.copy()
    extra[names] = ((raw[names] - mean) / std).clip(-6, 6).fillna(0.)
    extra.loc[:, names[~learned]] = 0.
    write_json(out / "market_feature_support.json", dict(training_counts=fit.count().to_dict(),
                                                        inactive_columns=names[~learned].tolist()))
    raw.reset_index().to_parquet(out / "weekly_market_raw.parquet", index=False)
    np.savez(out / "inputs.npz", X=data[0][:total_end], y=data[1][:total_end],
             label_valid=data[2][:total_end], market=data[3][:total_end], available=data[4][:total_end],
             observed=data[5][:total_end], dates=dates[:total_end].to_numpy(),
             symbols=np.asarray(data[7]), ids=data[8], extra=extra.to_numpy(dtype=np.float32))
    train_dates = joint.engine.training_anchors(cfg, data[2], data[4])
    cfg.update(n_features=57, feature_names=cfg["feature_names"] + extra.columns.tolist())
    write_json(out / "base_config.json", cfg)
    prep = dict(data[9], calendar=[str(d.date()) for d in dates[:valid_end]], train_end=train_end,
                feature_names=cfg["feature_names"], feature_mean=data[9]["feature_mean"] + [mean.get(k, 0.) for k in extra],
                feature_std=data[9]["feature_std"] + [std.get(k, 1.) for k in extra])
    write_json(out / "preprocessing.json", prep)
    write_json(out / "dates.json", {key: list(values.strftime("%Y-%m-%d")) for key, values in
                                    (("train", dates[train_dates]), ("validation", validation.index),
                                     ("historical", historical.index))})
    support = panel.loc[panel.phase.eq("train") & panel.mature].groupby("product").agg(
        weeks=("date", "size"), put_labels=("protect", "count"), first=("date", "min"), last=("date", "max"))
    support.to_csv(out / "option_training_support.csv")
    source = out / "source"
    for path in [*(root / "src/quant_mvp").glob("*.py"), *(root / "scripts" / name for name in
                (Path(__file__).name, "run_stock_option_joint.py", "run_io_ho_mo_hedge.py", "io_weekly_data.py",
                 "io_weekly_fit.py", "eval_weekly_architecture.py", "run_io_weekly.py", "r1111_common.py"))]:
        dest = source / path.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    external = [original, root / "docs/research_20261120_stock_option_short_v2_protocol.md",
                snapshot / "manifest.json", *(snapshot / name for name in manifest["files"]), joint.tape_path(root),
                root / "data/ashare_v2/manifests" / (RELEASE + ".json"),
                root / "outputs/io_weekly_v1/index_sina.parquet",
                *(root / f"outputs/io_ho_mo_hedge_v1/{p}_index.parquet" for p in ("HO", "MO"))]
    local = [p for p in out.iterdir() if p.is_file() and p.name != "scope_audit.json"]
    write_json(out / "manifest.json", dict(files={str(p): sha256(p) for p in external + local + list(source.rglob("*.py"))}))
    joint.state(out, "prepared", stock_training_weeks=len(train_dates), validation=len(validation), test=len(historical))


def replay_input(root, phase, days):
    original_snapshot = joint.read(joint.snapshot_path(root) / "manifest.json")
    # The shared reader's historical cutoff is supplied by the frozen test boundary.
    old_reader = joint.read
    def read(path):
        if path == joint.snapshot_path(root) / "manifest.json":
            return dict(original_snapshot, end_exclusive=joint.local_cut(TEST_END).isoformat())
        return old_reader(path)
    joint.read = read
    try:
        return ORIGINAL_REPLAY(root, phase, days)
    finally:
        joint.read = old_reader


ORIGINAL_REPLAY = joint.replay_input


def forecasts(out):
    panel = pd.read_parquet(out / "option_panel.parquet")
    train = panel.loc[panel.phase.eq("train") & panel.mature].copy()
    columns = option.FEATURES + list(joint.PRODUCTS)
    def matrix(frame):
        return frame.assign(**{p: frame["product"].eq(p).astype(float) for p in joint.PRODUCTS})[columns].to_numpy()
    mean, std = option.scale(matrix(train))
    def scaled(frame):
        x = matrix(frame)
        return np.c_[np.nan_to_num(np.clip((x - mean) / std, -8, 8)), ~np.isfinite(x)]
    x = scaled(train)
    for target in ("index_r", "protect"):
        mask = np.isfinite(train[target])
        assert mask.sum() >= 20 and train.loc[mask, "exit"].lt(FIT_END).all()
        model = Ridge(alpha=20).fit(x[mask], train.loc[mask, target])
        panel["pred_" + target] = model.predict(scaled(panel))
    panel.to_parquet(out / "option_predictions.parquet", index=False)
    return panel


def lots_for(nav, quote, spot):
    delta = abs(quote.delta) * spot * MULTIPLIER
    if not (quote.delta < 0 and 0 < quote.signal_debit <= .05 * nav and delta > 0):
        return 0
    return int(min(.5 * nav // delta, .05 * nav // quote.signal_debit))


def option_report(root, out):
    scores = pd.read_parquet(out / "report/scores.parquet")
    predictions = forecasts(out)
    trades = pd.read_parquet(out / "option_trades.parquet")
    schedule = joint.stock_schedule(root)
    books, choices = [], []
    for (arm, seed, phase), scored in scores.groupby(["arm", "seed", "phase"]):
        days = pd.DatetimeIndex(sorted(scored.date.unique()))
        stocks = replay_input(root, phase, days)
        frame = stocks.merge(scored[["date", "symbol", "score"]], on=["date", "symbol"], validate="one_to_one")
        dated = schedule.loc[days, ["entry_date", "exit_date"]].reset_index(drop=True).assign(date=days)
        contracts = predictions.rename(columns={"date": "date_signal"}).merge(dated,
                                      left_on=["entry", "exit"], right_on=["entry_date", "exit_date"],
                                      validate="many_to_one")
        for cost, scenario in ((10, "base"), (30, "stress")):
            quotes = trades.loc[trades.scenario.eq(scenario)].rename(columns={"date": "date_signal"}).merge(
                contracts[["date_signal", "date", "product", "last_index", "pred_index_r", "pred_protect"]],
                on=["date_signal", "product"], validate="one_to_one")
            for rule in ("net_positive", "bottom1"):
                nav, previous = 1_000_000., {}
                for day in days:
                    selection = quotes.loc[quotes.date.eq(day)].copy()
                    roundtrip = 2 * (COSTS[scenario][0] + COSTS[scenario][1] * TICK * MULTIPLIER)
                    selection["expected_net"] = selection.pred_protect * selection.last_index * MULTIPLIER - roundtrip
                    selection = selection.loc[selection.pred_index_r.lt(0) & selection.expected_net.gt(0)]
                    if rule == "bottom1" and len(selection):
                        selection = selection.sort_values(["pred_index_r", "product"]).head(1)
                    else:
                        selection = selection.sort_values(["expected_net", "product"], ascending=[False, True])
                    chosen, lots = None, 0
                    for quote in selection.itertuples(index=False):
                        count = lots_for(nav, quote, quote.last_index)
                        if count:
                            chosen, lots = quote, count
                            break
                    filled = chosen is not None and chosen.lots == 1 and chosen.entry_debit * lots <= .05 * nav
                    if filled and chosen.status != "filled":
                        raise ValueError("A carry ledger is required for the selected delayed option exit")
                    share = .5 if filled else 1.
                    group = frame.loc[frame.date.eq(day)].sort_values(["score", "symbol"], ascending=[False, True])
                    target = group.loc[np.isfinite(group.score)].head(20).set_index("symbol")
                    held = {symbol: share / 20 for symbol in target.index if target.at[symbol, "long_entry"]}
                    returns = {symbol: float(target.at[symbol, "long_r"]) if np.isfinite(target.at[symbol, "long_r"]) else 0.
                               for symbol in held}
                    turnover = sum(abs(held.get(s, 0.) - previous.get(s, 0.)) for s in held.keys() | previous.keys())
                    stock_gross = sum(held[s] * returns[s] for s in held)
                    stock_fee = turnover * cost / 10000
                    option_pnl = chosen.pnl * lots if filled else 0.
                    net = stock_gross - stock_fee + option_pnl / nav
                    assert np.isfinite(net) and net > -1
                    previous = {s: held[s] * (1 + returns[s]) / (1 + net) for s in held}
                    tag = dict(arm=arm, seed=seed, phase=phase, cost_bps=cost, rule=rule, date=day)
                    books.append(dict(tag, net=net, nav_before=nav, stock_share=share, option_lots=lots if filled else 0,
                                      product=chosen.product if filled else "", option_pnl=option_pnl, turnover=turnover,
                                      stock_fee=stock_fee, option_cost=chosen.cost * lots if filled else 0.))
                    choices.append(dict(tag, proposed=chosen.product if chosen else "", filled=filled,
                                        fallback_all_long=not filled, expected_net=chosen.expected_net if chosen else 0.))
                    nav *= 1 + net
    book = pd.DataFrame(books)
    metrics = [dict(zip(["arm", "seed", "phase", "cost_bps", "rule"], keys), **performance(g.net),
                    trades=int(g.option_lots.gt(0).sum()), fallback_weeks=int(g.stock_share.eq(1).sum()))
               for keys, g in book.groupby(["arm", "seed", "phase", "cost_bps", "rule"])]
    book.to_parquet(out / "report/option_weekly.parquet", index=False)
    pd.DataFrame(choices).to_parquet(out / "report/option_choices.parquet", index=False)
    pd.DataFrame(metrics).to_csv(out / "report/option_metrics.csv", index=False)
    assert book.loc[book.option_lots.eq(0), "stock_share"].eq(1).all()
    write_json(out / "complete.json", dict(status="complete", option_rows=len(book),
                                          files={p.name: sha256(p) for p in (out / "report").iterdir()}))


def check(root, out):
    for arm in joint.ARMS:
        joint.train(out, arm, 42, smoke=True)
    assert len({joint.read(out / "cpu_initial" / f"{arm}_s42.json")["sha256"] for arm in joint.ARMS}) == 1
    data = joint.data_for(out, "SIO")
    assert np.isfinite(data[0]).all() and data[0].shape[-1] == 57
    panel = forecasts(out)
    assert panel.loc[panel.phase.eq("train") & panel.mature, "exit"].lt(FIT_END).all()
    from types import SimpleNamespace
    assert lots_for(1_000_000., SimpleNamespace(delta=-.5, signal_debit=5000), 4000) == 2
    assert lots_for(1000., SimpleNamespace(delta=-.5, signal_debit=5000), 4000) == 0
    assert lots_for(1_000_000., SimpleNamespace(delta=.5, signal_debit=5000), 4000) == 0
    small = replay_input(root, "validation", joint.read(out / "dates.json")["validation"][:2])
    assert small.date.nunique() == 2
    # Exercise real contracts and stock fills with forced gates in an isolated report.
    with tempfile.TemporaryDirectory(prefix="replay_check_", dir=out) as directory:
        temporary = Path(directory)
        for name in ("option_panel.parquet", "option_trades.parquet"):
            os.link(out / name, temporary / name)
        (temporary / "report").mkdir()
        scored = small[["date", "symbol"]].assign(score=np.arange(len(small), dtype=float),
                                                  arm="S", seed=42, phase="validation")
        scored.to_parquet(temporary / "report/scores.parquet", index=False)
        predictor = globals()["forecasts"]
        for enter in (False, True):
            forced = panel.assign(pred_index_r=-.05, pred_protect=.05 if enter else -.05)
            globals()["forecasts"] = lambda directory, forced=forced: forced
            try:
                option_report(root, temporary)
            finally:
                globals()["forecasts"] = predictor
            result = pd.read_parquet(temporary / "report/option_weekly.parquet")
            assert len(result) == 8 and set(result.stock_share) <= {1., .5}
            if not enter:
                assert result.stock_share.eq(1).all() and result.option_lots.eq(0).all()
                for cost in (10, 30):
                    frame = small.merge(scored[["date", "symbol", "score"]], on=["date", "symbol"])
                    base, _ = joint.replay(frame.assign(score_long=frame.score, score_short=frame.score),
                                           pd.DatetimeIndex(sorted(small.date.unique())), joint.BOOKS["L20"],
                                           cost_bps=cost)
                    for rule in ("net_positive", "bottom1"):
                        np.testing.assert_allclose(result.loc[result.cost_bps.eq(cost) & result.rule.eq(rule), "net"],
                                                   base.net, rtol=0, atol=1e-12)
            else:
                assert result.option_lots.gt(0).any()
    write_json(out / "cpu_selfcheck.json", dict(status="passed", stock_arms=3, option_sizing_checks=3,
                                               real_replay_rows=16, no_option_exact_full_long=True))


def run(root, out):
    with joint.lock(out / "supervisor.lock"):
        try:
            assert joint.read(out / "cpu_selfcheck.json")["status"] == "passed"
            while True:
                pending = [name for name in DEPENDENCIES if joint.read(root / "outputs" / name / "state.json")["status"] not in joint.TERMINAL]
                if not pending:
                    break
                joint.state(out, "waiting_dependencies", pending=pending)
                time.sleep(30)
            with joint.lock(root / "outputs/dataset_v2/gpu.lock", wait_out=out):
                joint.verify(out)
                for seed in joint.SEEDS:
                    for arm in joint.ARMS:
                        joint.state(out, "training", arm=arm, seed=seed)
                        with (out / f"{arm}_s{seed}.log").open("a", encoding="utf-8") as log:
                            subprocess.run([sys.executable, "-u", __file__, "train", "--root", str(root),
                                            "--arm", arm, "--seed", str(seed)], cwd=root, stdout=log,
                                           stderr=subprocess.STDOUT, check=True)
                joint.state(out, "scoring_stocks")
                joint.report(root, out)
            joint.state(out, "replaying_option_short")
            option_report(root, out)
            joint.state(out, "complete")
        except BaseException as error:
            joint.state(out, "failed", error=repr(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "run", "train"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--arm", choices=joint.ARMS)
    parser.add_argument("--seed", type=int, choices=joint.SEEDS)
    args = parser.parse_args()
    root = args.root.resolve()
    configure(root)
    joint.replay_input = replay_input
    out = root / "outputs" / BATCH
    out.mkdir(exist_ok=True)
    if args.action == "prepare":
        prepare(root, out)
        return
    joint.verify(out)
    frozen = out / "source/scripts" / Path(__file__).name
    if Path(__file__).resolve() != frozen:
        env = dict(os.environ, PYTHONPATH=str(out / "source/src"))
        subprocess.run([sys.executable, "-u", str(frozen), *sys.argv[1:], "--root", str(root)], cwd=root, env=env, check=True)
    elif args.action == "train":
        joint.train(out, args.arm, args.seed)
    elif args.action == "check":
        check(root, out)
    else:
        run(root, out)


if __name__ == "__main__":
    main()
