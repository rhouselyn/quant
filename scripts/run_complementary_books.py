"""Queue the two-parent complementary-basket research and save Friday shadow books."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from complementary_books_data import (B0_EARLY, DATASET, FINAL, OUT, ROOT, STANDARD, TAPE, TRAIN, TZ,
                                      cached_infer, cfg_for, evaluation_frame, identity, infer, parquet,
                                      prepare_prefix, read, sha256, source_for, training_frame, write)
from complementary_books_models import (ARMS, SLOTS, bce_inputs, fit_bce, fit_selectors, logits, make_pools,
                                        nominal, packed, perturbations, rank, sample, self_check, soft_topk,
                                        Reranker)
old_visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
from complementary_books_report import build_report, targets_for
if old_visibility is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = old_visibility

PROTOCOL = ROOT / "docs/research_20261118_complementary_books_protocol.md"
RESULT = ROOT / "docs/research_20261118_complementary_books_results.md"
PREDECESSOR = ROOT / "outputs/rolling_anchor_seeds_v1/state.json"
GPU_LOCK = DATASET / "gpu.lock"
OLD = ROOT / "outputs/bce_final_audit_v1/complete_calendar_signals.csv"


def now():
    return pd.Timestamp.now(tz=TZ)


def status(stage, **detail):
    write(OUT / "state.json", dict(status=stage, pid=os.getpid(), updated_at=now().isoformat(), **detail))
    print(now().isoformat(), stage, detail, flush=True)


@contextmanager
def gpu():
    token = dict(pid=os.getpid(), task=OUT.name)
    while True:
        try:
            with GPU_LOCK.open("x", encoding="utf-8") as file:
                json.dump(token, file)
            break
        except FileExistsError:
            time.sleep(15)
    try:
        yield
    finally:
        if read(GPU_LOCK) == token:
            GPU_LOCK.unlink()


def freeze():
    source = [Path(__file__), *sorted((ROOT / "scripts").glob("complementary_books_*.py")),
              *[ROOT / "scripts" / p for p in ("run_weekly_architecture.py", "attention_followup.py",
                                               "eval_weekly_architecture.py", "evaluate_dataset_three_year.py",
                                               "eval_dataset_experiments.py", "build_dataset_snapshot.py")],
              *sorted((ROOT / "src/quant_mvp").glob("*.py"))]
    paths = [*source, PROTOCOL, TAPE, TAPE.with_name("eligibility.parquet"), OLD]
    for directory in (TRAIN, STANDARD / "validation", STANDARD / "history"):
        manifest = directory / "manifest.json"
        paths.append(manifest)
        for name, checksum in read(manifest)["files"].items():
            assert sha256(directory / name) == checksum, directory / name
    spec = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                python=sys.executable, torch=torch.__version__,
                files={str(x): sha256(x) for x in paths}, encoders={p: identity(r) for p, r in FINAL.items()})
    path = OUT / "input_manifest.json"
    if path.exists():
        assert spec == read(path), "frozen inputs changed"
    else:
        write(path, spec)
        for x in source:
            target = OUT / "source" / x.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(x.read_bytes())


def tensor_save(path, value):
    temp = path.with_suffix(".pt.partial")
    torch.save(value, temp)
    temp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def pools_for(phase, device, runs):
    directory, frame, schedule = training_frame(phase) if phase in ("selector", "bce") else evaluation_frame(phase)
    days = pd.DatetimeIndex(schedule.date)
    groups = {}
    for parent, run in runs.items():
        symbols, scores, _ = cached_infer(f"{phase}_{parent}_scores", run, directory, days, device)
        source = source_for(directory, frame, days, symbols, scores, cfg_for(run)["feature_names"])
        groups[parent] = make_pools(source, cfg_for(run)["feature_names"])
    z = None
    symbols = None
    if phase != "selector":
        symbols, _, z = cached_infer(f"{phase}_common_embeddings", B0_EARLY, directory, days, device, vectors=True)
    return frame, schedule, groups, pd.Index(symbols) if symbols is not None else None, z


def mark_selectors(stage):
    _, schedule, groups, _, _ = stage
    d = rank(groups["B0"])["D"]
    outcome = np.stack([nominal(pair, proxy=True) for pair in d])
    thresholds = np.quantile(outcome, .2, axis=0)
    weak = [(outcome[:, j] < 0) & (outcome[:, j] <= thresholds[j]) for j in (0, 1)]
    assert all(x.any() for x in weak)
    fits, diagnostics = {}, []
    for parent in FINAL:
        path = OUT / f"{parent}_selectors.pt"
        if path.exists():
            fits[parent] = load(path)
        else:
            fits[parent] = fit_selectors(groups[parent], weak)
            tensor_save(path, fits[parent])
        models, scales = fits[parent]
        legs, _ = packed(groups[parent], scales)
        instance = Reranker()
        for arm, (state, loss) in models.items():
            instance.load_state_dict(state)
            with torch.inference_mode():
                scores = instance(legs, cross=arm == "C")
                soft = torch.stack([(soft_topk(s, leg[3], k)*leg[2]).sum(-1)
                                    for s, leg, k in zip(scores, legs, SLOTS)], -1).numpy()
            hard = np.stack([nominal(p, proxy=True) for p in rank(groups[parent], fits[parent])[arm]])
            diagnostics.append(dict(parent=parent, arm=arm, first_loss=loss[0], final_loss=loss[-1],
                                    long_soft_hard_bp=np.mean(np.abs(soft[:, 0]-hard[:, 0]))*1e4,
                                    short_soft_hard_bp=np.mean(np.abs(soft[:, 1]-hard[:, 1]))*1e4))
    pd.DataFrame(diagnostics).to_csv(OUT / "selector_diagnostics.csv", index=False)
    pd.DataFrame(dict(date=schedule.date, baseline_long=outcome[:, 0], baseline_short=outcome[:, 1],
                      weak_long=weak[0], weak_short=weak[1])).to_csv(OUT / "selector_weeks.csv", index=False)
    return fits, thresholds


def ranked(stage, fits):
    _, _, groups, symbols, z = stage
    books = {(parent, arm): rows for parent in FINAL for arm, rows in rank(groups[parent], fits[parent]).items()}
    labels = {key: np.stack([nominal(pair) for pair in rows]) for key, rows in books.items()}
    common = np.flatnonzero(np.logical_and.reduce([np.isfinite(y).all(1) for y in labels.values()]))
    inputs = {key: np.stack([bce_inputs(pair, symbols, vectors) for pair, vectors in zip(rows, z)])
              for key, rows in books.items()}
    return books, labels, inputs, common


def fit_all(bce, val, train_stage, val_stage):
    books, labels, inputs, train = bce
    _, vy, vx, valid = val
    assert len(train) and len(valid)
    draws = perturbations(books, train)
    train_days, val_days = train_stage[1].date, val_stage[1].date
    coverage = dict(train_days=[str(train_days.iloc[i].date()) for i in train],
                    validation_days=[str(val_days.iloc[i].date()) for i in valid],
                    enabled_weeks=int(len(train) // 2), effective_weeks=len(draws),
                    variant_count=sum(map(len, draws.values())),
                    average_augmented_weight=.05 * len(draws) / len(train))
    write(OUT / "sampling_manifest.json", dict(**coverage, ranks={
        str(train_days.iloc[i].date()): [[a.tolist() for a in pair] for pair in items]
        for i, items in draws.items()}))
    assert coverage["variant_count"], "no valid fixed perturbation on common weeks"
    bunch = {}
    traces = []
    for key, rows in books.items():
        parent, arm = key
        path = OUT / f"{parent}_{arm}_bce.pt"
        trace = path.with_suffix(".csv")
        if path.exists() and trace.exists():
            bunch[key] = load(path)
            traces.append(pd.read_csv(trace))
            continue
        print("Training BCE", parent, arm, coverage["variant_count"], flush=True)
        augmentations, aug_labels = [], []
        for i in train:
            for ranks in draws.get(i, []):
                pair = sample(rows[i], ranks)
                augmentations.append(bce_inputs(pair, train_stage[3], train_stage[4][i]))
                a, b = nominal(pair)
                aug_labels.append(a > b)
        y = labels[key][train]
        v = vy[key][valid]
        bundle, logs = fit_bce(inputs[key][train], y[:, 0] > y[:, 1], vx[key][valid], v[:, 0] > v[:, 1],
                               np.stack(augmentations), aug_labels,
                               np.asarray([len(draws.get(i, [])) for i in train]))
        bundle["always_long"] = bool(np.sum(y[:, 0] - y[:, 1]) > 0)
        bundle["train_positive"] = int((y[:, 0] > y[:, 1]).sum())
        frame = pd.DataFrame(logs).assign(parent=parent, arm=arm)
        frame.to_csv(trace, index=False)
        tensor_save(path, bundle)
        traces.append(frame)
        bunch[key] = bundle
    pd.concat(traces, ignore_index=True).to_csv(OUT / "bce_training.csv", index=False)
    selections = {"/".join(key): {f"{seed}/{alpha}": dict(step=v["step"], bce=v["val"])
                   for (seed, alpha), v in bundle["heads"].items()} for key, bundle in bunch.items()}
    return bunch, dict(coverage=coverage, selections=selections)


def market_signal(directory, days):
    prices = pd.read_parquet(directory / "weekly.parquet", columns=["date", "symbol", "ret1"])
    wide = prices.pivot(index="date", columns="symbol", values="ret1")
    move = np.expm1(wide.rolling(4, min_periods=4).sum()).mean(axis=1).reindex(days)
    return np.where(move.to_numpy() > 0, 30., -30.)


def evaluate(phase, stage, ranks, bundles):
    frame, schedule, _, _, _ = stage
    books, returns, inputs, _ = ranks
    days = pd.DatetimeIndex(schedule.date)
    directory = STANDARD / ("validation" if phase == "validation" else "history")
    prior = {}
    if phase == "test":
        old = pd.read_csv(OLD, parse_dates=["date"]).set_index("date").reindex(days)
        assert old[["unaugmented", "fixed_5"]].notna().all().all()
        prior = dict(old_plain=old.unaugmented.to_numpy(), old_fixed5=old.fixed_5.to_numpy())
    market = market_signal(directory, days)
    predictions = {}
    ranking = []
    for key, pairs in books.items():
        p = np.clip(bundles[key]["prevalence"], 1e-6, 1-1e-6)
        estimates = dict(**logits(bundles[key], inputs[key]), **prior, market_trend=market,
                         constant_prob=np.full(len(days), np.log(p/(1-p))),
                         always_side=np.full(len(days), 30. if bundles[key]["always_long"] else -30.))
        predictions[key] = dict(books=pairs, returns=returns[key], logits=estimates,
                                proxy=np.stack([nominal(pair, proxy=True) for pair in pairs]))
        for d, pair in zip(days, pairs):
            for side, names in zip(("long", "short"), targets_for(pair)):
                ranking.extend(dict(date=d, parent=key[0], arm=key[1], side=side, symbol=s, rank=i)
                               for i, s in enumerate(names, 1))
    parquet(OUT / f"{phase}_positions.parquet", pd.DataFrame(ranking))
    return phase, frame, schedule, predictions


def markdown(frame):
    text = frame.fillna("—").astype(str)
    return "\n".join(["| " + " | ".join(map(str, text.columns)) + " |",
                      "| " + " | ".join(["---"]*len(text.columns)) + " |",
                      *["| " + " | ".join(row) + " |" for row in text.to_numpy()]])


def publish_report(outputs, lock):
    econ, acc, perf, annual, paired = outputs
    main = econ.query("phase=='test' and basis=='net' and fee==10")
    a = acc.query("phase=='test' and basis=='nominal' and signal in ['plain','fixed5']")
    net_acc = acc.query("phase=='test' and basis=='half_book_net10' and signal in ['plain','fixed5']")
    p = perf.query("phase=='test' and fee==10 and missing_penalty==0 and rule=='full' and signal in ['plain','fixed5']")
    annual = annual.query("phase=='test' and parent in ['B0','P6'] and arm!='published' and fee==10 and missing_penalty==0 and rule=='full' and signal in ['plain','fixed5']")
    t = main[["parent", "arm", "short_own_loss_bp", "long_own_loss_bp", "double_loss"]].set_index(["parent", "arm"])
    for signal in ("plain", "fixed5"):
        q = a.loc[a.signal.eq(signal)].set_index(["parent", "arm"])
        filled = net_acc.loc[net_acc.signal.eq(signal)].set_index(["parent", "arm"])
        v = p.loc[p.signal.eq(signal)].set_index(["parent", "arm"])
        t[f"{signal}准确率%"] = q.accuracy*100
        t[f"{signal}净账本方向一致率%"] = filled.accuracy*100
        t[f"{signal}错选bp"] = q.regret_bp
        t[f"{signal}净CAGR%"] = v.cagr_pct
    t = t.reset_index().rename(columns=dict(parent="父模型", arm="方法", short_own_loss_bp="多亏时空收益 bp",
                                           long_own_loss_bp="空亏时多收益 bp", double_loss="双亏周数"))
    annual = annual.pivot(index=["parent", "arm", "signal"], columns="year", values="net_pct").reset_index()
    proof = paired.query("phase=='validation' and contrast=='A-M'")[["parent", "measure", "delta_bp", "low_bp", "high_bp"]]
    judgments = []
    for parent in FINAL:
        v = econ.query("phase=='validation' and basis=='nominal_proxy' and parent==@parent").set_index("arm")
        conditioned = v.loc[["A", "M"], ["long_common_tail_bp", "short_common_tail_bp"]]
        gains = conditioned.loc["A"] - conditioned.loc["M"]
        intervals = proof.query("parent==@parent and measure in ['long','short']")
        costs = proof.query("parent==@parent and measure in ['net10','net30']").set_index("measure")
        px = outputs[2].query("phase=='validation' and parent==@parent and arm=='A' and fee==10 and missing_penalty==0")
        uplift = px.loc[px.signal.eq("fixed5") & px.rule.eq("full"), "mean_bp"].iloc[0] - px.loc[px.rule.eq("fixed50"), "mean_bp"].iloc[0]
        vx = acc.query("phase=='validation' and parent==@parent and arm=='A' and basis=='nominal'").set_index("signal")
        judgments.append(dict(父模型=parent, 两面正增量=bool((gains > 0).all() and (conditioned.loc["A"] > 0).all()),
                              双方向同时下界为正=bool((intervals.low_bp > 0).all()),
                              双亏周不增加=bool(v.loc["A", "double_loss"] <= v.loc["M", "double_loss"]),
                              固定5优于自身半仓_bp=round(float(uplift), 2),
                              对平均收益对照的10bp费用增量=round(float(costs.loc["net10", "delta_bp"]), 2),
                              对平均收益对照的30bp费用增量=round(float(costs.loc["net30", "delta_bp"]), 2),
                              固定5错选代价优于常选=bool(vx.loc["fixed5", "regret_bp"] < vx.loc["always_side", "regret_bp"]),
                              固定5_BCE优于常数=bool(vx.loc["fixed5", "bce"] < vx.loc["constant_prob", "bce"])))
    coverage = lock["coverage"]
    text = f"""# 双向尾部互补和下一周择时结果

2026-11-18 批次，Asia/Shanghai。历史与验证已验收。[协议](research_20261118_complementary_books_protocol.md)

共同 BCE 训练 {len(coverage['train_days'])} 周，验证选步共有 {len(coverage['validation_days'])} 个完整标签周。固定扰动在 {coverage['effective_weeks']} 周有 {coverage['variant_count']} 份共同有效名单。每个 B0/P6 方法都完成 0% 和 5% 各三种子。

## 历史 295 周

分腿收益从 50/50 账本归一到各腿预算，十组名单共用真实交易日历。准确率和错选代价使用有完整名义标签的周数。净账本方向一致率以全周归一后的 50/50 分腿净贡献定胜负。全切换净值含单边 10 bp 与年券费 8.35%。

{markdown(t.round(2))}

## 全切换逐年净累计收益百分比

2026 年截至登记的历史末周，年度分组沿跨年连续仓位扣费。

{markdown(annual.round(2))}

## 验证主比较 A−M

单位为 bp。双向区间下界对应各自单侧 97.5% 下界。历史为已读复检，融券和成交采用代理。锁定后的周五预测单独留档。

{markdown(proof.round(2))}

{markdown(pd.DataFrame(judgments))}

[完整逐年](../outputs/complementary_books_v1/yearly.csv) · [两档费用和压力回放](../outputs/complementary_books_v1/performance.csv) · [互补性](../outputs/complementary_books_v1/complementarity.csv) · [BCE 指标](../outputs/complementary_books_v1/forecast_metrics.csv) · [配对](../outputs/complementary_books_v1/paired.csv) · [验证锁](../outputs/complementary_books_v1/validation_lock.json)
"""
    temp = RESULT.with_suffix(".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(RESULT)


def research(device):
    freeze()
    done = OUT / "complete.json"
    if done.exists():
        assert all(sha256(Path(file)) == checksum for file, checksum in read(done)["files"].items())
        return
    with gpu():
        status("preparing_prefixes")
        prefix = {phase: {parent: prepare_prefix(parent, phase, device) for parent in FINAL}
                  for phase in ("selector", "bce")}
        status("selector_fit")
        fit, thresholds = mark_selectors(pools_for("selector", device, prefix["selector"]))
        status("bce_inputs")
        train = pools_for("bce", device, prefix["bce"])
        validation = pools_for("validation", device, FINAL)
        bce, val = ranked(train, fit), ranked(validation, fit)
        status("fitting_bce")
        bundles, lock = fit_all(bce, val, train, validation)
        assert len(bundles) == 10 and all(len(x["heads"]) == 9 for x in bundles.values())
        lock["weak_threshold"] = thresholds.tolist()
        lock["files"] = {str(p): sha256(p) for p in [*OUT.glob("*_selectors.pt"), *OUT.glob("*_bce.pt"),
                                                    OUT / "sampling_manifest.json", OUT / "input_manifest.json"]}
        for run in (*FINAL.values(), B0_EARLY):
            lock["files"].update(identity(run))
        lock_path = OUT / "validation_lock.json"
        if lock_path.exists():
            assert read(lock_path) == lock
        else:
            write(lock_path, lock)
        status("test_inference")
        test = pools_for("test", device, FINAL)
    status("replaying")
    phases = [evaluate("validation", validation, val, bundles), evaluate("test", test, ranked(test, fit), bundles)]
    outputs = build_report(phases, thresholds)
    required = outputs[2].query("arm!='published' and signal in ['plain','fixed5'] and missing_penalty==0")
    assert len(required) == 160
    assert required.groupby(["phase", "parent", "arm"]).size().eq(8).all()
    assert required.weeks.eq(required.phase.map({"validation": 153, "test": 295})).all()
    publish_report(outputs, lock)
    files = [*(OUT / f"{n}.csv" for n in ("yearly", "performance", "complementarity", "paired",
                                          "forecast_metrics", "calibration", "market_states", "exposures")),
             OUT / "weekly.parquet", OUT / "predictions.parquet", OUT / "validation_positions.parquet",
             OUT / "test_positions.parquet", OUT / "bce_training.csv", RESULT, lock_path]
    write(done, dict(status="complete", files={str(p): sha256(p) for p in files}))
    status("complete", result=str(RESULT))


def await_predecessor():
    previous = read(PREDECESSOR)
    status("waiting_predecessor", predecessor=previous)
    while previous["status"] not in ("complete", "failed"):
        time.sleep(30)
        previous = read(PREDECESSOR)
    status("predecessor_finished", predecessor=previous)


def shadow(day, device):
    from complementary_books_live import shadow_book
    assert (OUT / "complete.json").is_file()
    if device == "cpu":
        shadow_book(day, device)
    else:
        with gpu():
            shadow_book(day, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--queued", action="store_true")
    parser.add_argument("--shadow", help="Friday decision date, YYYY-MM-DD")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        if args.self_check:
            self_check()
        elif args.shadow:
            shadow(args.shadow, args.device)
        elif args.queued:
            await_predecessor()
            subprocess.run([sys.executable, "-u", __file__, "--device", args.device], cwd=ROOT, check=True)
        else:
            research(args.device)


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        if "--shadow" not in sys.argv and "--self-check" not in sys.argv:
            status("failed", error=repr(error))
        raise
