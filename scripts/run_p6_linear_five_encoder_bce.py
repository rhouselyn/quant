"""Expand the matched P6-linear BCE ensemble from three real encoders to five."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import run_p6_linear_native_bce443 as three
from report_p6_linear_native_bce import diagnostic
import replay_p6_linear_frozen_bce as frozen
from eval_weekly_architecture import replay
from report_rolling_anchor_seeds import checked_stats, paired
from run_backbone_complementarity import markdown


n, q, ROOT = three.n, three.q, three.ROOT
PARENT = three.OUT
OUT = ROOT / "outputs/p6_linear_five_encoder_bce_v1"
PROTOCOL = ROOT / "docs/research_20261123_p6_linear_five_encoder_bce_protocol.md"
DOC = ROOT / "docs/research_20261123_p6_linear_five_encoder_bce_results.md"


def bind():
    three.bind()
    n.OUT = q.OUT = OUT
    n.ENCODERS = (42, 43, 44, 45, 46)


def verify():
    q.verify(q.read(OUT / "input_manifest.json"))
    if (OUT / "parent_lock.json").exists():
        q.verify(q.read(OUT / "parent_lock.json"))


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__).resolve(), PROTOCOL, three.COVERAGE, n.DATES,
             ROOT / "docs/evidence/20261123_combination_baseline/manifest.json",
             ROOT / "outputs/p6_linear_frozen_bce_v1/weekly.parquet"]
    for s in n.specs().values():
        run = Path(s["run"])
        files.extend([run / "epoch_8.pt", run / "config.yaml", run / "preprocessing.json", Path(s["lock"])])
    for d in (q.TRAIN, q.STANDARD / "validation", q.STANDARD / "history"):
        files.extend([d / "manifest.json", *[d / name for name in q.read(d / "manifest.json")["files"]]])
    files += [frozen.SIGNAL, q.TAPE, q.TAPE.with_name("eligibility.parquet")]
    for module in list(sys.modules.values()):
        f = getattr(module, "__file__", None)
        if f and Path(f).is_file() and Path(f).suffix == ".py" and Path(f).resolve().is_relative_to(ROOT):
            files.append(Path(f).resolve())
    q.immutable(OUT / "input_manifest.json", dict(files={str(p): q.sha(p) for p in sorted(set(files))},
                  seeds=[42, 43, 44, 45, 46], train=443, validation=123, test=295, new_heads=4, steps=100))


def wait_parent():
    while True:
        status = q.read(PARENT / "state.json")
        if status["status"] == "complete":
            marker = q.read(PARENT / "complete.json")
            assert marker["status"] == "complete"
            q.verify(marker)
            paths = [PARENT / "complete.json", PARENT / "signals.csv", PARENT / "signal_baskets.csv",
                     PARENT / "validation_lock.json", PARENT / "prepared_inputs.json", PARENT / "member_logits.csv"]
            for seed in (42, 43, 44):
                paths.append(PARENT / f"native_s{seed}_data.npz")
                for suffix in ("plain", "fixed5"):
                    paths.extend([PARENT / f"native_{suffix}_s{seed}.pt", PARENT / f"native_{suffix}_s{seed}.json"])
            q.immutable(OUT / "parent_lock.json", dict(files={str(p): q.sha(p) for p in paths}))
            return
        if status["status"] == "failed":
            raise RuntimeError(f"Three encoder recovery failed: {status}")
        q.state("waiting_parent", predecessor=status)
        time.sleep(30)


def dataset(seed):
    path = OUT / f"native_s{seed}_data.npz"
    if path.exists():
        identity = q.read(path.with_suffix(".json"))
        assert q.sha(path) == identity["sha256"] and identity["parent_lock"] == q.sha(OUT / "parent_lock.json")
        return
    rosters = pd.read_csv(PARENT / "signal_baskets.csv", parse_dates=["date"]).query("family=='native'")
    dates = three.phases()
    features = {}
    for phase, key in (("train", "base"), ("validation", "vx"), ("test", "hx")):
        export = OUT / "exports" / f"s{seed}_{phase}.npz"
        meta = q.read(export.with_suffix(".json"))
        assert meta["identity"] == n.cache_identity(seed, phase) and meta["sha256"] == q.sha(export)
        with np.load(export) as a:
            z, symbols = a["z"], pd.Index(a["symbols"])
        assert z.shape == (len(dates[phase]), 580, 128)
        rows = rosters[rosters.phase.eq(phase)].set_index("date").reindex(dates[phase])
        assert rows.longs.notna().all() and rows.shorts.notna().all()

        def xrow(day, row):
            ids = symbols.get_indexer([*row.longs.split("|"), *row.shorts.split("|")])
            assert len(ids) == 50 and (ids >= 0).all()
            x = np.column_stack((z[dates[phase].get_loc(day), ids], np.repeat([1., -1.], [40, 10]))).astype(np.float32)
            assert np.isfinite(x).all() and (np.linalg.norm(x[:, :128], axis=1) > .9).all()
            return x

        features[key] = np.stack([xrow(day, row) for day, row in rows.iterrows()])
        if phase == "train":
            extra = rosters[rosters.phase.eq("augmentation")]
            features["aug_x"] = np.concatenate([features["base"], np.stack([xrow(row.date, row) for row in extra.itertuples()])])
    with np.load(PARENT / "native_s42_data.npz") as a:
        for name in ("y", "vy", "hy", "aug_y", "aug_w"):
            features[name] = a[name].copy()
    assert len(features["aug_x"]) == len(features["aug_y"]) == len(features["aug_w"])
    assert np.isclose(features["aug_w"].sum(), 443)
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, **features)
    tmp.replace(path)
    q.write(path.with_suffix(".json"), dict(sha256=q.sha(path), parent_lock=q.sha(OUT / "parent_lock.json")))


def train():
    selections, traces = [], []
    saved_out = three.OUT
    three.OUT = OUT
    try:
        for seed in (45, 46):
            path = OUT / f"native_s{seed}_data.npz"
            with np.load(path) as a:
                flat = a["base"].reshape(-1, 129)
                mu, sd = flat.mean(0), flat.std(0) + 1e-6
                encoder = q.sha(Path(n.specs()[seed]["run"]) / "epoch_8.pt")
                for suffix in ("plain", "fixed5"):
                    arm = f"five_{suffix}"
                    stamp = OUT / f"{arm}_s{seed}.json"
                    if stamp.exists():
                        committed = q.read(stamp)
                        assert committed["data_sha"] == q.sha(path)
                        row, trace = committed["selection"], committed["trace"]
                        assert q.sha(row["path"]) == committed["checkpoint_sha"]
                    else:
                        x, y, w = (a["base"], a["y"], np.ones(443)) if suffix == "plain" else (a["aug_x"], a["aug_y"], a["aug_w"])
                        trace = []
                        row = three.fit(x, y, w, a["vx"], a["vy"], mu, sd, seed, arm, encoder, trace)
                        q.write(stamp, dict(data_sha=q.sha(path), selection=row, trace=trace, checkpoint_sha=q.sha(row["path"])))
                    assert len(trace) == 100
                    selections.append(row)
                    traces.extend(trace)
    finally:
        three.OUT = saved_out
    parent = q.read(PARENT / "validation_lock.json")
    inherited = [s for s in parent["selections"] if s["arm"].startswith("native_")]
    assert len(inherited) == 6 and len(selections) == 4
    pd.DataFrame(traces).to_csv(OUT / "training_loss.csv", index=False)
    q.immutable(OUT / "validation_lock.json", dict(selections=selections, inherited=inherited,
                  heads={r["path"]: q.sha(r["path"]) for r in inherited + selections}))


def predict():
    lock = q.read(OUT / "validation_lock.json")
    parts, members, quality = {}, [], []
    for row in lock["inherited"] + lock["selections"]:
        assert q.sha(row["path"]) == lock["heads"][row["path"]]
        seed = row["encoder_seed"]
        suffix = row["arm"].split("_")[-1]
        cp = torch.load(row["path"], map_location="cpu", weights_only=True)
        head = n.LegPool(False).eval()
        head.load_state_dict(cp["state"])
        path = (PARENT if seed < 45 else OUT) / f"native_s{seed}_data.npz"
        with np.load(path) as a:
            for phase, key, label in (("validation", "vx", "vy"), ("test", "hx", "hy")):
                with torch.inference_mode():
                    values = head((torch.from_numpy(a[key])-cp["mu"])/cp["sd"]).flatten().numpy()
                parts.setdefault((phase, suffix), []).append(values)
                members.extend(dict(date=day, phase=phase, arm=f"five_{suffix}", seed=seed, logit=float(v))
                               for day, v in zip(three.phases()[phase], values))
                quality.append(dict(phase=phase, arm=f"five_{suffix}", seed=seed, **diagnostic(values, a[label])))
    frames = []
    for phase in ("validation", "test"):
        frames.append(pd.DataFrame({f"five_{suffix}": np.mean(parts[phase, suffix], axis=0) for suffix in ("plain", "fixed5")},
                                    index=three.phases()[phase]).rename_axis("date").reset_index().assign(phase=phase))
        with np.load(PARENT / "native_s42_data.npz") as a:
            labels = a["vy" if phase == "validation" else "hy"]
        for suffix in ("plain", "fixed5"):
            quality.append(dict(phase=phase, arm=f"five_{suffix}", seed=-1, **diagnostic(frames[-1][f"five_{suffix}"], labels)))
    signals = pd.concat(frames, ignore_index=True)
    signals.to_csv(OUT / "signals.csv", index=False)
    pd.DataFrame(members).to_csv(OUT / "member_logits.csv", index=False)
    pd.DataFrame(quality).to_csv(OUT / "quality.csv", index=False)
    return signals


def report(signals):
    _, frame, schedule = frozen.evaluation_frame("test")
    books = frozen.baskets(frozen.cases()[n.FAMILY + "_linear"], schedule)
    test = signals[signals.phase.eq("test")].set_index("date").reindex(schedule.date)
    assert test[["five_plain", "five_fixed5"]].notna().all().all()
    pieces = []
    for arm in ("five_plain", "five_fixed5"):
        chosen = {d: (books["L20"][d][0], books["S10"][d][1]) for d in schedule.date}

        def picker(rows, ln, sn, lw, sw):
            lo, sh = chosen[rows.date.iloc[0]]
            return {(side, s): weight/count for side, count, names, weight in ((1, 20, lo, lw), (-1, 10, sh, sw))
                    if weight > 0 for s in names}

        for fee, borrow in ((10, .0835), (30, .12)):
            w, _ = replay(frame, schedule.date, (20, 10, .5, .5), fee, borrow,
                          long_share_by_date=test[arm].gt(0).astype(float).to_dict(), target_picker=picker)
            w = w.rename(columns={"close_fallback": "exit_blocked_or_absent"}).merge(schedule, on="date", validate="one_to_one")
            pieces.append(w.assign(arm=arm, rule="full", trade_bps=fee))
    parent = pd.read_parquet(PARENT / "weekly.parquet")
    parent = parent[parent.rule.isin(["full", "fixed50"])]
    weekly = pd.concat([*pieces, parent], ignore_index=True)
    assert len(weekly) == 4720 and not weekly.duplicated(["arm", "rule", "trade_bps", "date"]).any()
    np.testing.assert_allclose(weekly.net, weekly.gross_ret-weekly.trading_cost-weekly.borrow_cost, atol=1e-12, rtol=0)
    metrics, annual, pairs = [], [], []
    for (arm, fee), data in weekly.groupby(["arm", "trade_bps"]):
        for scope, keep in (("full", data.date.notna()), ("through_2025", data.date.dt.year.lt(2026))):
            metrics.append(dict(arm=arm, trade_bps=fee, scope=scope, **checked_stats(data[keep])))
        for year, g in data.groupby(data.date.dt.year):
            annual.append(dict(arm=arm, trade_bps=fee, year=int(year), **checked_stats(g)))
    for fee, g in weekly.groupby("trade_bps"):
        panel = g.pivot(index="date", columns="arm", values="net").sort_index()
        for suffix in ("plain", "fixed5"):
            for ref in (f"native_{suffix}", f"old443_{suffix}", "old473_frozen"):
                for scope, mask in (("full", np.ones(len(panel), dtype=bool)), ("through_2025", panel.index.year < 2026)):
                    pairs.append(dict(trade_bps=fee, arm=f"five_{suffix}", reference=ref, scope=scope,
                                      **paired(panel.loc[mask, f"five_{suffix}"].to_numpy(), panel.loc[mask, ref].to_numpy())))
    metrics, annual, pairs = map(pd.DataFrame, (metrics, annual, pairs))
    weekly.to_parquet(OUT / "weekly.parquet", index=False)
    for name, table in (("metrics", metrics), ("yearly", annual), ("paired", pairs)):
        table.to_csv(OUT / f"{name}.csv", index=False)
    DOC.write_text("\n".join(["# 新P6线性五编码器BCE结果", "", "完成。[协议](research_20261123_p6_linear_five_encoder_bce_protocol.md)。"
       "同443训练/123验证/295历史，原五seed选股及线性头固定，三编码器头复用，新增45/46真实编码器各0/5%两头。",
       "", "## 全期与去2026", "", markdown(metrics.round(4)), "", "## 逐年", "", markdown(annual.round(4)),
       "", "## 同日配对", "", markdown(pairs.round(4)), "",
       "原始产物仅本机。历史已读且训练表示/名单为样本内，原资格与成交代理限制继承。"]), encoding="utf8")
    verify()
    files = [OUT / name for name in ("weekly.parquet", "metrics.csv", "yearly.csv", "paired.csv", "signals.csv",
             "quality.csv", "member_logits.csv", "validation_lock.json", "input_manifest.json", "parent_lock.json")]
    q.write(OUT / "complete.json", dict(status="complete", new_heads=4, encoders=5, weekly_rows=len(weekly),
                                       files={str(p): q.sha(p) for p in files}, result_sha=q.sha(DOC)))


def run():
    bind()
    prepare()
    with q.exclusive(OUT / "supervisor.lock"):
        wait_parent()
        verify()
        with q.exclusive(q.DATA / "gpu.lock", wait=True):
            for seed in (45, 46):
                for phase in three.phases():
                    verify()
                    q.state("exporting", seed=seed, phase=phase)
                    n.export_cache(seed, phase)
        for seed in (45, 46):
            q.state("building_data", seed=seed)
            dataset(seed)
        q.state("training_heads")
        train()
        q.state("predicting")
        signals = predict()
        q.state("reporting")
        report(signals)
        q.state("complete")


if __name__ == "__main__":
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        try:
            run()
        except Exception as exc:
            q.state("failed", error=repr(exc))
            raise
