"""Rebuild the chosen frozen portfolios for both registered extra weeks."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import mature_extension as extension
import run_cost_basis as basis
import run_residual_path as residual
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT = study.ROOT
OUT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "outputs/side_reserve_v1/a001"
FOLDER = ROOT / "outputs/dataset_v2/standard_v1/snapshots/history"
ARMS = ("BASE", "CASH_BASE", "FUSION", "RESERVED")


def dump(file, data):
    save(OUT / file, lambda p: p.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8"))


def preflight():
    result = json.loads((ARCHIVE / "complete.json").read_text())
    assert result["historical_gate"] and result["selected"] == "RESERVED"
    for file in ("test_weeks.parquet", "test_events.parquet", "fit.json"):
        assert sha(ARCHIVE / file) == result["files"][file]
    sig, _ = extension.original_signals()
    save(OUT / "signals.csv", lambda p: sig.rename_axis("date").to_csv(p))
    dump("ready.json", {"verified_prior_history": True, "bridge": str(extension.BRIDGE.date()),
                        "original_signals": sig.tolist()})


def pct(series):
    return 2 * series.groupby(level="date").rank(pct=True) - 1


def score():
    sig = pd.read_csv(OUT / "signals.csv", parse_dates=["date"]).set_index("date").fixed_5
    _, _, rosters = study.phase_inputs("test", sig)
    cost = basis.features(sig.index)
    tree_fit = json.loads((residual.COST / "fit.json").read_text())
    tree_path = residual.COST / "tree.pkl"
    assert list(cost) == tree_fit["features"] and sha(tree_path) == tree_fit["tree_sha"]
    tree = pickle.loads(tree_path.read_bytes())
    cost["model"] = pct(pd.Series(tree.predict(cost.to_numpy()), index=cost.index))
    f, _ = residual.panel(FOLDER, sig.index)
    x = torch.from_numpy(f.to_numpy())
    parent = ROOT / "outputs/residual_path_v1/a001"
    members = json.loads((parent / "fit.json").read_text())["members"]
    preds = []
    for seed, member in zip(residual.SEEDS, members):
        path = parent / f"net_{seed}.pt"
        assert list(f) == member["features"] and sha(path) == member["digest"]
        net = residual.model().eval()
        net.load_state_dict(torch.load(path, weights_only=True)["net"])
        with torch.inference_mode():
            preds.append(torch.cat([net(v).flatten() for v in x.split(4096)]).numpy())
    pair = pct(pd.Series(np.mean(preds, axis=0), index=f.index))
    fractions = json.loads((ARCHIVE / "fit.json").read_text())["side_fractions"]
    orders = []
    for day, decision in sig.items():
        side, n, sign = ("long", 20, 1) if decision > 0 else ("short", 10, -1)
        q = fractions[str(sign)]
        names = rosters[day, side][:n]
        c = basis.allocate(names, n, sign, cost.xs(day), "MODEL")
        w = residual.tilted(names, n, sign, pair.xs(day))
        for symbol, weight in zip(names, w):
            fusion = .5 * (weight + c[sign, symbol])
            for arm, target in zip(ARMS, (1/n, q/n, fusion, q*fusion)):
                orders.append((day, arm, sign, symbol, target))
    orders = pd.DataFrame(orders, columns=["date", "arm", "side", "symbol", "desired"])
    actual = pd.read_parquet(ARCHIVE / "test_events.parquet", filters=[("date", "=", extension.BRIDGE)])
    idx = ["arm", "side", "symbol"]
    bridge = orders[orders.date.eq(extension.BRIDGE)].set_index(idx).desired.sort_index()
    check = actual.set_index(idx).desired.sort_index()
    assert bridge.index.equals(check.index)
    np.testing.assert_allclose(bridge, check, atol=2.e-8, rtol=0)
    save(OUT / "orders.parquet", lambda p: orders.to_parquet(p, index=False))
    dump("bridge.json", {"order_count": len(check), "max_abs_weight_error": float((check-bridge).abs().max())})


def verify_extra(frame, schedule, orders, weeks):
    old = pd.read_parquet(ARCHIVE / "test_events.parquet", filters=[("date", "=", extension.BRIDGE)])
    last = pd.read_parquet(ARCHIVE / "test_weeks.parquet", filters=[("date", "=", extension.BRIDGE)])
    schedule = schedule.set_index("date")
    max_error = 0.
    for (arm, fee), rows in weeks.groupby(["arm", "fee"]):
        previous = {}
        net = last[last.arm.eq(arm) & last.fee.eq(fee)].net.item()
        for v in old[old.arm.eq(arm) & old.filled.gt(0)].itertuples():
            r = v.asset_r if np.isfinite(v.asset_r) else 0.
            previous[v.side, v.symbol] = v.filled * (1 + r) / (1 + net)
        for row in rows.sort_values("date").itertuples():
            day = row.date
            quotes = frame[frame.date.eq(day)].set_index("symbol")
            positions, returns = {}, {}
            for k, weight in orders[arm][day].items():
                side, symbol = k
                leg = "long" if side > 0 else "short"
                if quotes.at[symbol, leg + "_entry"]:
                    positions[k] = weight
                    r = quotes.at[symbol, leg + "_r"]
                    returns[k] = r if np.isfinite(r) else 0.
            turnover = sum(abs(positions.get(k, 0.) - previous.get(k, 0.)) for k in positions.keys() | previous.keys())
            gross = sum(k[0] * weight * returns[k] for k, weight in positions.items())
            elapsed = (schedule.at[day, "exit_at"] - schedule.at[day, "entry_at"]).total_seconds() / 86400
            long = sum(w for (s, _), w in positions.items() if s == 1)
            short = sum(w for (s, _), w in positions.items() if s == -1)
            borrow = short * {10: .0835, 30: .12}[fee] * elapsed / 365
            trading = turnover * fee / 10000
            net = gross - borrow - trading
            a = np.array([net, gross, trading, borrow, turnover, long, short])
            b = np.array([row.net, row.gross_ret, row.trading_cost, row.borrow_cost, row.turnover, row.long_w, row.short_w])
            max_error = max(max_error, float(np.abs(a-b).max()))
            previous = {k: weight * (1 + returns[k]) / (1 + net) for k, weight in positions.items()}
    assert max_error < 1.e-12
    return max_error


def settle():
    sig = pd.read_csv(OUT / "signals.csv", parse_dates=["date"]).set_index("date").fixed_5
    whole = pd.concat([study.calendar("test"), sig.loc[extension.EXTRA]])
    frame, schedule, _ = study.phase_inputs("test", whole)
    df = pd.read_parquet(OUT / "orders.parquet", filters=[("date", "in", list(extension.EXTRA))])
    plans = {arm: {d: {(r.side, r.symbol): r.desired for r in g.itertuples()} for d, g in subset.groupby("date")}
             for arm, subset in df.groupby("arm")}
    w = extension.replay_with_carry(frame, whole.index, ARCHIVE, plans)
    error = verify_extra(frame, schedule, plans, w)
    save(OUT / "extension_weeks.csv", lambda p: w.merge(schedule, on="date", validate="many_to_one").to_csv(p, index=False))
    files = ["signals.csv", "ready.json", "bridge.json", "orders.parquet", "extension_weeks.csv"]
    dump("complete.json", {"selected": "RESERVED", "parent_history_sha": sha(ARCHIVE / "complete.json"),
                          "reproduced_weeks_per_arm_and_fee": 295, "additional_weeks": 2, "verified_rows": len(w),
                          "independent_max_abs_error": error, "files": {file: sha(OUT/file) for file in files}})


def publish(attempt):
    parent = ROOT / "outputs/residual_path_v1/a001"
    cost = residual.COST
    prior = parent / "source"
    deps = [prior / f for f in ("rank_risk_parent.py", "run_cross_rank_expert.py", "run_residual_path.py")]
    deps.extend([cost / "source/run_cost_basis.py", Path(__file__).with_name("mature_extension.py")])
    inputs = [ARCHIVE / f for f in ("complete.json", "test_weeks.parquet", "test_events.parquet", "fit.json")]
    inputs.extend([FOLDER/"weekly.parquet", basis.DAILY, parent/"fit.json", cost/"fit.json", cost/"tree.pkl",
                   ROOT/"outputs/short_ranknet_mature_weeks_v1/signals.csv", parent/"net_42.pt", parent/"net_43.pt"])
    inputs.extend(sorted((ROOT/"data/margin_eligibility").glob("*Q*.json")))
    for seed in (42, 43, 44):
        inputs.extend([extension.cache_path(seed), ROOT/f"outputs/bce_resample_low_grid_v1/fixed_5_{seed}.pt"])
    study.publish("reserve_extension", attempt, Path(__file__), ROOT/"docs/research_20261202_mature_extension_protocol.md",
                  deps, inputs, {"preflight": ["signals.csv", "ready.json"],
                                 "score": ["orders.parquet", "bridge.json"], "settle": ["extension_weeks.csv", "complete.json"]},
                  prerequisite="side_reserve_a001_history")


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        if sys.argv[1] == "publish":
            publish(sys.argv[2])
        else:
            {"preflight": preflight, "score": score, "settle": settle}[sys.argv[1]]()
