"""Frozen three-state head: cash on joint losses, optionally split joint gains."""
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import weekly_policy_study as study
from run_cross_rank_expert import save, sha
import payoff_gate_labels as labels

ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
OUT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "outputs/hybrid_benchmark_v1/a001"
ROSTER = ROOT / "outputs/bce_old_roster_vectors_v1"
LEGACY = ROOT / "outputs/direction_head_v1/a001"
ENCODERS = (42, 43, 44)
ARMS = ("CASH", "CASH_HALF")
THRESHOLD = .60
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def dump(name, value):
    save(OUT / name, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8"))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def action(prob, original, split=False):
    if not np.isfinite(original):
        return 0., 0.
    assert np.isfinite(prob).all() and abs(sum(prob) - 1.) < 1e-6
    if prob[0] >= THRESHOLD:
        return 0., 0.
    if split and prob[1] >= THRESHOLD:
        return .5, .5
    return (1., 0.) if original > 0 else (0., 1.)


def targets(longs, shorts, weights):
    # A security held by both sleeves is one net position, with one cost/borrow path.
    net = {}
    for sign, names, share, cap in ((1, longs, weights[0], 20), (-1, shorts, weights[1], 10)):
        for name in names[:cap]:
            net[name] = net.get(name, 0.) + sign * share / cap
    return {(1 if v > 0 else -1, k): abs(v) for k, v in net.items() if abs(v) > 1e-15}


def baskets(phase):
    import hybrid_book_benchmark as hybrid
    signal = study.calendar(phase)
    frame, schedule, _ = study.phase_inputs(phase, signal)
    receipt = read(BENCH / (phase + ".json"))
    path = BENCH / f"{phase}_orders.parquet"
    assert sha(path) == receipt["files"][path.name]
    book = pd.read_parquet(path)
    names = {(d, s): g.sort_values("rank").symbol.tolist() for (d, s), g in book.groupby(["date", "side"])}
    return signal, frame, schedule, names, hybrid.control(phase)


def phase_payoffs(frame, schedule, names):
    rows = []
    calendars = schedule.set_index("date")
    for day, group in frame.groupby("date", sort=True):
        g = group.set_index("symbol")
        values, coverage, fills, missing = [], [], [], []
        for side, sign, cap in (("long", 1, 20), ("short", -1, 10)):
            assets = names.get((day, sign), [])[:cap]
            f = g.reindex(assets)
            entered = f[side + "_entry"].fillna(False).to_numpy(bool)
            ret = f[side + "_r"].to_numpy(float)
            valid = (~entered) | np.isfinite(ret)
            values.append(float(sign * np.where(entered & np.isfinite(ret), ret, 0.).sum() / cap))
            fills.append(float(entered.sum() / cap))
            coverage.append(int(valid.sum()))
            missing.append(int((entered & ~np.isfinite(ret)).sum()))
        days = (calendars.loc[day, "exit_at"] - calendars.loc[day, "entry_at"]).total_seconds() / 86400
        l = values[0] - .002 * fills[0]
        s = values[1] - .002 * fills[1] - .0835 * days / 365 * fills[1]
        valid = len(names.get((day, 1), [])) >= 20 and len(names.get((day, -1), [])) >= 10 and coverage[0] >= 16 and coverage[1] >= 8
        rows.append(dict(date=day, long=l, short=s, state=int(labels.states(l, s)), valid=valid,
                         missing_long=missing[0], missing_short=missing[1]))
    return pd.DataFrame(rows).set_index("date")


@torch.inference_mode()
def frozen_features(phase):
    import rank_risk_parent as parent
    dates = read(ROSTER / "dates.json")
    days = pd.DatetimeIndex(dates["train"]) if phase == "train" else study.calendar(phase).dropna().index
    vectors, logits = [], []
    for seed in ENCODERS:
        with np.load(ROSTER / f"old_s{seed}_data.npz") as cache:
            if phase == "train":
                raw = torch.from_numpy(cache["base"])
            elif phase == "test":
                raw = torch.from_numpy(cache["hx"])
            else:
                raw = torch.load(LEGACY / f"val_{seed}.pt", weights_only=True, map_location="cpu")
        assert raw.shape == (len(days), 50, 129)
        cp = torch.load(ROOT / f"outputs/bce_resample_low_grid_v1/fixed_5_{seed}.pt", weights_only=True, map_location="cpu")
        model = parent.LegPool(False).eval(); model.load_state_dict(cp["state"]); model.requires_grad_(False)
        x = (raw - cp["mu"]) / cp["sd"]
        h = model.norm(model.pool(model.proj(x)))
        h = model.final_norm(h + model.ffn(h)).flatten(1)
        z = model.output(h).flatten()
        torch.testing.assert_close(z, model(x).flatten(), rtol=0, atol=2e-6)
        vectors.append(h.numpy()); logits.append(z.numpy())
    if phase != "train":
        expected = study.calendar(phase).dropna().to_numpy()
        np.testing.assert_allclose(np.mean(logits, axis=0), expected, rtol=0, atol=2e-6)
        np.testing.assert_array_equal(np.mean(logits, axis=0) > 0, expected > 0)
    x = np.concatenate(vectors, axis=1).astype(np.float32)
    assert x.shape == (len(days), 192) and np.isfinite(x).all()
    return days, x


def fit_head(x, y, vx, vy, path, seed, stop=100):
    torch.manual_seed(seed)
    model = nn.Linear(x.shape[1], 3)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    cp = None
    if path.exists():
        cp = torch.load(path, weights_only=True, map_location="cpu")
        assert cp["seed"] == seed
        model.load_state_dict(cp["model"]); opt.load_state_dict(cp["optimizer"]); torch.set_rng_state(cp["rng"])
    best = float("inf") if cp is None else cp["best_loss"]
    best_state = None if cp is None else cp["best_state"]
    best_step = 0 if cp is None else cp["best_step"]
    history = [] if cp is None else cp["history"]
    for step in range(len(history) + 1, stop + 1):
        loss = F.cross_entropy(model(x), y); assert torch.isfinite(loss)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            val = float(F.cross_entropy(model(vx), vy))
        assert np.isfinite(val)
        if val < best:
            best, best_step, best_state = val, step, copy.deepcopy(model.state_dict())
        history.append(dict(step=step, train_ce=float(loss.detach()), val_ce=val))
        cp = dict(seed=seed, model=copy.deepcopy(model.state_dict()), optimizer=opt.state_dict(), rng=torch.get_rng_state(),
                  best_state=best_state, best_step=best_step, best_loss=best, history=history, step=step)
        save(path, lambda p: torch.save(cp, p))
        if step % 10 == 0:
            print("state head", seed, step, "validation CE", val, flush=True)
    model.load_state_dict(best_state)
    return model.eval(), cp


def selfcheck():
    np.testing.assert_array_equal(labels.states([-1, 1, 1, -1, 0], [-1, 1, -1, 1, 0]), [0, 1, 2, 2, 0])
    assert action([.60, .1, .3], 1) == (0., 0.)
    assert action([.1, .60, .3], -1, True) == (.5, .5)
    assert action([.1, .60, .3], -1, False) == (0., 1.)
    assert action([.2, .2, .6], 1) == (1., 0.)
    assert action([.8, .1, .1], np.nan) == (0., 0.)
    assert targets(["a"] * 0, [], (0, 0)) == {}
    t = targets(["a"] + [f"l{i}" for i in range(19)], ["a"] + [f"s{i}" for i in range(9)], (.5, .5))
    assert (1, "a") not in t and t[-1, "a"] == .025 and abs(sum(t.values()) - .95) < 1e-12
    rng = np.random.default_rng(4)
    x = torch.tensor(rng.normal(size=(33, 7)), dtype=torch.float32)
    y = torch.arange(33) % 3
    with tempfile.TemporaryDirectory() as tmp:
        a, ca = fit_head(x, y, x, y, Path(tmp) / "a.pt", 42, 11)
        fit_head(x, y, x, y, Path(tmp) / "b.pt", 42, 5)
        b, cb = fit_head(x, y, x, y, Path(tmp) / "b.pt", 42, 11)
        assert ca["history"] == cb["history"] and ca["best_step"] == cb["best_step"]
        for k, v in a.state_dict().items(): torch.testing.assert_close(v, b.state_dict()[k], rtol=0, atol=0)
        for k in ca["optimizer"]["state"]:
            for key, value in ca["optimizer"]["state"][k].items():
                torch.testing.assert_close(value, cb["optimizer"]["state"][k][key], rtol=0, atol=0)
    import rank_risk_parent as parent
    days = pd.date_range("2020-01-03", periods=2, freq="7D")
    toy = pd.DataFrame(dict(date=days, symbol="a", score_long=1., score_short=1., long_entry=True,
                            short_entry=True, long_r=0., short_r=0., long_close=False, short_close=False,
                            borrow_days=7., exit_week=days + pd.Timedelta(days=10)))
    w, _ = parent.replay(toy, days, (1, 0, 1., 0.), 10, .0835,
                         target_picker=lambda g, *_: {(1, "a"): 1.} if g.date.iloc[0] == days[0] else {})
    assert w.iloc[1].gross_ret == 0 and w.iloc[1].trading_cost > 0 and w.iloc[1].net < 0
    return dict(state_and_thresholds=True, netting=True, cash_exit_cost=True, head_resume_exact=True)


def preflight():
    checks = selfcheck()
    original = pd.read_parquet(ROOT / "outputs/tail_rerank_v1/oof_source.parquet")
    errors = []
    for run in labels.b0_runs(ROOT, 42):
        cfg, data, model = labels.inference(run, ROOT)
        fold = original[original.fold_cutoff.eq(pd.Timestamp(cfg["fit_cutoff"]))]
        ds = pd.DatetimeIndex(sorted(fold.date.unique()))[[5, -5]]
        actual = labels.score_rows(cfg, data, model, ds).set_index(labels.KEY).encoder_score
        expected = fold.set_index(labels.KEY).score_long.reindex(actual.index)
        error = float(abs(actual - expected).max())
        assert expected.notna().all() and error <= 3e-6, error
        errors.append(error)
        del data, model
    days, x = frozen_features("validation")
    assert len(days) == 140
    signal, frame, schedule, names, (control, _) = baskets("validation")
    plans = {d: targets(names.get((d, 1), []), names.get((d, -1), []), action([0., 0., 1.], z)) for d, z in signal.items()}
    replay, _ = study.ledger(OUT, "validation", "HYBRID_REBUILD", frame, schedule, plans)
    fields = ["net", "gross_ret", "turnover", "trading_cost", "borrow_cost", "long_w", "short_w"]
    left, right = [v.set_index(["fee", "date"])[fields].sort_index() for v in (replay, control)]
    np.testing.assert_allclose(left, right, rtol=0, atol=1e-12)
    dump("ready.json", dict(**checks, cpu_prefix_bridge_max_errors=errors, validation_features=list(x.shape),
                             hybrid_bridge_max_error=float(abs(left - right).to_numpy().max())))


def prepare():
    train = pd.read_parquet(OUT / "training_labels.parquet").set_index("date")
    days, features = frozen_features("train")
    ix = days.get_indexer(train.index); assert (ix >= 0).all()
    x = features[ix]
    center, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
    x = (x - center) / scale
    signal, frame, schedule, names, _ = baskets("validation")
    payoff = phase_payoffs(frame, schedule, names)
    vd, vx = frozen_features("validation")
    target = payoff.reindex(vd)
    mask = target.valid.to_numpy(bool)
    assert mask.sum() >= 100 and train.state.value_counts().min() >= 5
    path = OUT / "prepared.npz"
    def write_npz(p):
        with p.open("wb") as stream:
            np.savez_compressed(stream, x=x.astype("float32"), y=train.state.to_numpy("int64"),
                                vx=((vx - center) / scale).astype("float32"), vy=target.state.to_numpy("int64"),
                                valid=mask, center=center, scale=scale, train_dates=train.index.values, val_dates=vd.values)
    save(path, write_npz)
    save(OUT / "validation_payoffs.parquet", lambda p: payoff.reset_index().to_parquet(p, index=False))
    dump("prepared.json", dict(sha256=sha(path), training_weeks=len(train), validation_labeled=int(mask.sum()),
                               validation_inference=len(vd), counts=train.state.value_counts().sort_index().to_dict()))
    # Oracle actions are mechanism diagnostics, never candidates for selection.
    plans = {a: {} for a in ("ORACLE_CASH", "ORACLE_CASH_HALF")}
    for d, z in signal.items():
        prob = np.eye(3)[int(payoff.loc[d, "state"])] if payoff.loc[d, "valid"] else np.array([0., 0., 1.])
        for a in plans:
            plans[a][d] = targets(names.get((d, 1), []), names.get((d, -1), []), action(prob, z, a.endswith("HALF")))
    pairs = [study.ledger(OUT, "validation", a, frame, schedule, p) for a, p in plans.items()]
    save(OUT / "oracle_weeks.parquet", lambda p: pd.concat([w for w, _ in pairs]).to_parquet(p, index=False))
    dump("oracle.json", dict(kind="hindsight mechanism diagnostic, not a global optimum or deployable result",
         files={"oracle_weeks.parquet": sha(OUT / "oracle_weeks.parquet")}))


def train(seed):
    assert sha(OUT / "prepared.npz") == read(OUT / "prepared.json")["sha256"]
    with np.load(OUT / "prepared.npz") as cache:
        x, y = torch.from_numpy(cache["x"]), torch.from_numpy(cache["y"])
        mask = cache["valid"]
        vx, vy = torch.from_numpy(cache["vx"][mask]), torch.from_numpy(cache["vy"][mask])
    _, cp = fit_head(x, y, vx, vy, OUT / f"head_{seed}.pt", seed)
    dump(f"trained_{seed}.json", dict(seed=seed, steps=cp["step"], selected_step=cp["best_step"],
                                     val_ce=cp["best_loss"], sha256=sha(OUT / f"head_{seed}.pt")))


@torch.inference_mode()
def probabilities(phase):
    if phase == "validation":
        with np.load(OUT / "prepared.npz") as a: days, x = pd.DatetimeIndex(a["val_dates"]), a["vx"]
    else:
        days, x = frozen_features(phase)
        with np.load(OUT / "prepared.npz") as a: x = (x - a["center"]) / a["scale"]
    probs = []
    for seed in ENCODERS:
        receipt = read(OUT / f"trained_{seed}.json")
        assert sha(OUT / f"head_{seed}.pt") == receipt["sha256"]
        cp = torch.load(OUT / f"head_{seed}.pt", weights_only=True, map_location="cpu")
        model = nn.Linear(192, 3); model.load_state_dict(cp["best_state"])
        probs.append(model(torch.tensor(x, dtype=torch.float32)).softmax(-1).numpy())
    p = np.mean(probs, axis=0)
    np.testing.assert_allclose(p.sum(1), 1., rtol=0, atol=2e-7)
    return pd.DataFrame(p, index=days, columns=["p_loss", "p_gain", "p_mixed"])


def probability_metrics(prob, payoff):
    chosen = payoff.reindex(prob.index)
    valid = chosen.valid.to_numpy(bool)
    p, y = prob.to_numpy()[valid], chosen.state.to_numpy()[valid]
    train = pd.read_parquet(OUT / "training_labels.parquet")
    prior = np.bincount(train.state, minlength=3) / len(train)
    def scores(p):
        return dict(log_loss=float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-15)).mean()),
                    brier=float(np.square(p - np.eye(3)[y]).sum(1).mean()), accuracy=float((p.argmax(1) == y).mean()))
    result = dict(weeks=int(valid.sum()), model=scores(p), constant=scores(np.tile(prior, (len(y), 1))))
    for k, name in ((0, "loss"), (1, "gain")):
        hit = p[:, k] >= THRESHOLD
        result[name] = dict(triggered=int(hit.sum()), true_count=int((y == k).sum()), true_positive=int(((y == k) & hit).sum()),
                            precision=float((y[hit] == k).mean()) if hit.any() else None,
                            recall=float(hit[y == k].mean()) if (y == k).any() else None)
    calibration = []
    for k, name in enumerate(("loss", "gain", "mixed")):
        for lo in np.arange(0., 1., .2):
            take = (p[:, k] >= lo) & (p[:, k] < lo + .2 + (1e-8 if lo > .79 else 0))
            if take.any(): calibration.append(dict(state=name, lower=float(lo), n=int(take.sum()),
                                                   predicted=float(p[take, k].mean()), actual=float((y[take] == k).mean())))
    return result, calibration


def gate(table, arm):
    all_rows = table.loc[table.period.eq("all")].set_index(["arm", "fee"])
    a, b = all_rows.loc[arm], all_rows.loc["BASE"]
    return bool((a.sharpe > b.sharpe).all() and (a.mean_delta_bps > 0).all())


def evaluate(phase):
    signal, frame, schedule, names, control = baskets(phase)
    arms = ["BASE", *ARMS] if phase == "validation" else study.phase_arms(OUT, phase, ARMS)
    pairs = [control]
    if len(arms) > 1:
        prob = probabilities(phase)
        payoff = phase_payoffs(frame, schedule, names)
        diagnostics, calibration = probability_metrics(prob, payoff)
        dump(f"{phase}_probability_metrics.json", diagnostics)
        save(OUT / f"{phase}_calibration.csv", lambda p: pd.DataFrame(calibration).to_csv(p, index=False))
        save(OUT / f"{phase}_signals.csv", lambda p: prob.rename_axis("date").reset_index().to_csv(p, index=False))
        plans, weights = {}, {}
        for arm in arms[1:]:
            weights[arm] = {d: action(prob.loc[d].to_numpy(), z, arm == "CASH_HALF") if d in prob.index else
                            action([0., 0., 1.], z, arm == "CASH_HALF") for d, z in signal.items()}
            plans[arm] = {d: targets(names.get((d, 1), []), names.get((d, -1), []), w) for d, w in weights[arm].items()}
            pairs.append(study.ledger(OUT, phase, arm, frame, schedule, plans[arm]))
        control_weeks, attribution, trace = [], [], []
        baseline = control[0]
        for arm in arms[1:]:
            # Ex-post average intended sleeve budgets: a diagnostic, not a deployable rule.
            active = signal.notna()
            mean = np.mean([weights[arm][d] for d in signal.index[active]], axis=0)
            fixed = {d: targets(names.get((d, 1), []), names.get((d, -1), []), mean if pd.notna(z) else (0., 0.)) for d, z in signal.items()}
            w, _ = study.ledger(OUT, phase, arm + "_EXPOSURE_CONTROL", frame, schedule, fixed)
            control_weeks.append(w)
            w = next(w for w, _ in pairs if w.arm.iloc[0] == arm)
            for fee in (10, 30):
                a, b = [f.loc[f.fee.eq(fee)].set_index("date") for f in (w, baseline)]
                delta = a.net - b.net
                cash = pd.Series({d: weights[arm][d] == (0., 0.) and pd.notna(signal.loc[d]) for d in signal.index})
                attribution.append(dict(arm=arm, fee=fee, cash_weeks=int(cash.sum()),
                    split_weeks=sum(v == (.5, .5) for v in weights[arm].values()),
                    avoided_base_losses=float(-b.loc[cash & b.net.lt(0), "net"].sum()),
                    missed_base_gains=float(b.loc[cash & b.net.gt(0), "net"].sum()),
                    cash_net_delta=float(delta.loc[cash].sum()), total_net_delta=float(delta.sum()),
                    trading_cost_delta=float((a.trading_cost - b.trading_cost).sum()),
                    gross_delta=float((a.gross_ret - b.gross_ret).sum()), borrow_delta=float((a.borrow_cost - b.borrow_cost).sum())))
            trace.extend(dict(date=d, arm=arm, long_share=v[0], short_share=v[1]) for d, v in weights[arm].items())
        for name, f in ((f"{phase}_exposure_controls.parquet", pd.concat(control_weeks)),
                        (f"{phase}_attribution.csv", pd.DataFrame(attribution)), (f"{phase}_actions.csv", pd.DataFrame(trace))):
            save(OUT / name, lambda p: f.to_parquet(p, index=False) if p.suffix.startswith(".parquet") or name.endswith(".parquet") else f.to_csv(p, index=False))
        if phase == "validation":
            dump("fit.json", dict(heads={str(s): read(OUT / f"trained_{s}.json") for s in ENCODERS},
                                   prepared=sha(OUT / "prepared.npz"), classes=["joint_loss", "joint_gain", "mixed"], threshold=THRESHOLD))
    study.finish(OUT, phase, arms, pairs, gate, gate)


def report():
    complete = read(OUT / "complete.json")
    lines = ["# 混合 baseline 的双亏空仓与双赚等权", "", "2026-12-04 Asia/Shanghai。执行结果；历史已读。", "",
             f"验证选择：{complete['selected']}；历史门：{complete['historical_gate']}。", "",
             "|阶段|策略|费用bp|净年化%|周均bp|回撤%|Sharpe|", "|---|---|---:|---:|---:|---:|---:|"]
    for phase in ("validation", "test"):
        table = pd.read_csv(OUT / f"{phase}_metrics.csv")
        for row in table[table.period.eq("all")].itertuples():
            weeks = pd.read_parquet(OUT / f"{phase}_weeks.parquet")
            mean = weeks.loc[weeks.arm.eq(row.arm) & weeks.fee.eq(row.fee), "net"].mean() * 1e4
            lines.append(f"|{phase}|{row.arm}|{row.fee}|{row.cagr*100:.2f}|{mean:.2f}|{row.max_drawdown*100:.2f}|{row.sharpe:.3f}|")
    lines += ["", "验证未过门时历史只复核 BASE，不为候选产生历史预测。训练短侧使用事前流动性代理；旧头表示继承其训练期样本内编码。",
              "原始产物仅本机，未核验异地备份。新前向签档尚未验证。"]
    save(OUT / "results.md", lambda p: p.write_text("\n".join(lines) + "\n", encoding="utf8"))
    dump("report.json", dict(complete_sha=sha(OUT / "complete.json"), results_sha=sha(OUT / "results.md")))


def publish(attempt):
    import durable_research_worker as worker
    assert attempt in ("a001", "a002")
    out = ROOT / "outputs/payoff_gate_v1" / attempt
    source = out / "source"
    assert not out.exists(), "Publish a new attempt instead of overwriting an existing one"
    source.mkdir(parents=True)
    frozen_files = [Path(__file__), ROOT / "scripts/payoff_gate_labels.py", ROOT / "scripts/weekly_policy_study.py",
                 ROOT / "scripts/run_cross_rank_expert.py", ROOT / "scripts/hybrid_book_benchmark.py",
                 ROOT / "outputs/rank_risk_v1/a005/source/rank_risk_parent.py",
                 ROOT / "docs/research_20261204_payoff_gate_protocol.md", ROOT / "tests/test_payoff_gate.py"]
    if attempt == "a002":
        frozen_files.append(ROOT / "docs/research_20261204_payoff_gate_recovery_a002.md")
    for path in frozen_files:
        shutil.copy2(path, source)
    frozen = ROOT / "outputs/optimizer_activation_v1/frozen_source/src/quant_mvp"
    shutil.copytree(frozen, source / "src/quant_mvp", ignore=shutil.ignore_patterns("__pycache__"))
    paths = list(p for p in source.rglob("*") if p.is_file())
    paths += [ROSTER / "dates.json", ROOT / "outputs/tail_rerank_v1/oof_source.parquet", ROOT / "outputs/tail_rerank_v1/oof_manifest.json",
              ROOT / "outputs/rank_risk_v1/a005/complete.json", ROOT / "outputs/rank_risk_v1/a005/validation_calendar.csv",
              ROOT / "outputs/bce_final_audit_v1/complete_calendar_signals.csv"]
    for phase in ("validation", "test"):
        paths += [BENCH / (phase + ".json"), *(BENCH / f"{phase}_{n}.parquet" for n in ("orders", "weeks", "events"))]
        folder = ROOT / f"outputs/p6_muon_linear_seeds_v1/orders/{phase}/P6_MUON_SQRELU_linear"
        paths += [folder / n for n in ("L20.parquet", "S10.parquet", "ranks.parquet")]
    for s in labels.SEEDS:
        folder = ROOT / f"outputs/p6_muon_linear_seeds_v1/P6_MUON_SQRELU/seed{s}"
        assert sha(folder / "oof_source.parquet") == read(folder / "input_manifest.json")["oof"]
        paths += [labels.prefix_metadata(ROOT, s), ROOT / f"outputs/p6_muon_linear_seeds_v1/P6_MUON_SQRELU/seed{s}/oof_source.parquet",
                  ROOT / f"outputs/p6_muon_linear_seeds_v1/P6_MUON_SQRELU/seed{s}/input_manifest.json"]
        meta = read(labels.prefix_metadata(ROOT, s))
        for item, run in zip(meta["models"], labels.b0_runs(ROOT, s)):
            for filename, field in (("config.yaml", "config_sha256"), ("preprocessing.json", "preprocessing_sha256"),
                                    ("epoch_8.pt", "checkpoint_sha256")):
                assert sha(run / filename) == item[field]
            paths += [run / n for n in ("config.yaml", "preprocessing.json", "epoch_8.pt")]
    for s in ENCODERS:
        paths += [ROSTER / f"old_s{s}_data.npz", LEGACY / f"val_{s}.pt", ROOT / f"outputs/bce_resample_low_grid_v1/fixed_5_{s}.pt"]
    snap = ROOT / "outputs/dataset_v2/snapshots/BQ_F0_r2"
    paths += [snap / n for n in ("weekly.parquet", "market_features.csv", "universe.csv", "sessions.parquet", "manifest.json")]
    manifest = out / "manifest.json"
    worker.write(manifest, dict(attempt=attempt, supersedes="a001" if attempt == "a002" else None,
                               files={str(p): sha(p) for p in sorted(set(paths))}, python=sys.version,
                               versions={k: importlib.metadata.version(k) for k in ("numpy", "torch", "pandas", "scikit-learn", "pyarrow", "scipy")}))
    worker.write(out / "rule_lock.json", dict(threshold=THRESHOLD, classes=["loss", "gain", "mixed"],
                prefix_years=list(range(2012, 2018)), prefix_epochs=12, head_steps=100, seeds=list(ENCODERS),
                selection="min validation CE per head, earliest tie; mean probabilities; full hybrid double-fee four metrics and split gates"))
    # The actual executed source includes the same rule lock as the manifest.
    m = worker.read(manifest); m["files"][str(out / "rule_lock.json")] = sha(out / "rule_lock.json"); worker.write(manifest, m)
    central = ROOT / "outputs/research_worker_v1"
    stages = {"preflight": ["ready.json"], **{f"export_{s}": [f"b0_{s}.parquet", f"export_{s}.json"] for s in labels.SEEDS},
              "labels": ["training_labels.parquet", "training_rosters.parquet", "labels_ready.json"],
              "prepare": ["prepared.npz", "prepared.json", "validation_payoffs.parquet", "oracle.json", "oracle_weeks.parquet"],
              **{f"train_{s}": [f"head_{s}.pt", f"trained_{s}.json"] for s in ENCODERS},
              "validation": ["selection.json", "fit.json", "validation_metrics.csv", "validation_weeks.parquet", "validation_signals.csv"],
              "history": ["complete.json", "test_metrics.csv", "test_weeks.parquet"], "report": ["results.md", "report.json"]}
    prefix = f"payoff_gate_{attempt}_"
    jobs = []
    for stage, products in stages.items():
        if stage == "preflight": deps = ["hybrid_benchmark_a001_test", "direction_head_a001_preflight"]
        elif stage.startswith("export_"): deps = [prefix + "preflight"]
        elif stage == "labels": deps = [prefix + f"export_{s}" for s in labels.SEEDS]
        elif stage == "prepare": deps = [prefix + "labels"]
        elif stage.startswith("train_"): deps = [prefix + "prepare"]
        elif stage == "validation": deps = [prefix + f"train_{s}" for s in ENCODERS]
        else: deps = [prefix + ("validation" if stage == "history" else "history")]
        jobs.append(dict(id=prefix + stage, attempt="payoff-gate-" + attempt, priority=66, resource="cpu", resume_safe=True,
                         cwd=str(source), hash_manifest=str(manifest), needs_states=deps,
                         commands=[[sys.executable, "-B", "-u", str(source / Path(__file__).name), stage]],
                         outputs=[str(out / n) for n in products],
                         env=dict(QUANT_PROJECT_ROOT=str(ROOT), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")))
    worker.validate_jobs(worker.original.scan_jobs(central) + jobs)
    worker.write(out / "jobs.json", jobs)
    for job in jobs: worker.publish_job(central, job)
    print(out / "jobs.json", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "publish":
        publish(sys.argv[2])
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
        if stage.startswith("export_"):
            seed = int(stage.split("_")[1])
            dump(stage + ".json", labels.export_b0(ROOT, OUT, seed, save, sha))
        elif stage.startswith("train_"):
            train(int(stage.split("_")[1]))
        else:
            {"preflight": preflight, "labels": lambda: labels.training_labels(ROOT, OUT, save, dump),
             "prepare": prepare, "validation": lambda: evaluate("validation"), "history": lambda: evaluate("test"),
             "report": report, "selfcheck": lambda: print(selfcheck(), flush=True)}[stage]()
