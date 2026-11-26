"""Reconcile the frozen v4 proxy with the raw-price bridge without filtering bad weeks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def diagnose(root, suffix=""):
    original = pd.read_parquet(Path("outputs/baseline_v4_research_835/weekly.parquet"))
    replicated = pd.read_parquet(root / "legacy_v4/weekly.parquet")
    pd.testing.assert_frame_equal(original, replicated, check_exact=True)
    if (Path("outputs/baseline_v4_research_835/metrics.json").read_bytes() !=
            (root / "legacy_v4/metrics.json").read_bytes()):
        raise ValueError("v4 metrics changed")
    summary, paired = [], []
    for phase in ("validation", "history"):
        bridge = root / f"raw_bridge_{phase}{suffix}"
        weekly = pd.read_parquet(bridge / "weekly.parquet")
        daily = pd.read_parquet(bridge / "daily_nav.parquet")
        orders = pd.read_parquet(bridge / "trade_events.parquet")
        reconstructed = (weekly.long_pnl + weekly.short_pnl + weekly.cash_interest) / weekly.start_nav
        np.testing.assert_allclose(weekly.net, reconstructed, rtol=0, atol=1e-10)
        np.testing.assert_allclose(daily.nav, daily.cash + daily.receivables + daily.long_value - daily.short_liability,
                                   rtol=0, atol=1e-8)
        if orders.loc[orders.scenario.eq("no_locate") & orders.side.eq("short"), "filled"].ne(0).any():
            raise ValueError("an unlocated short filled")
        for (name, scenario, cost), group in weekly.groupby(["book", "scenario", "cost_bps"]):
            fills = orders.loc[orders.book.eq(name) & orders.scenario.eq(scenario) & orders.cost_bps.eq(cost)]
            row = dict(phase=phase, book=name, scenario=scenario, cost_bps=cost, weeks=len(group),
                       marked_weeks=int(group.valuation_ok.sum()), unverified_weeks=int((~group.valuation_ok).sum()),
                       average_raw_proxy_bps=float(group.net.mean() * 1e4),
                       raw_proxy_compound=float((1 + group.net).prod() - 1),
                       executed_orders=int(fills.filled.ne(0).sum()),
                       zero_fill_orders=int(fills.filled.eq(0).sum()),
                       borrow_fee=float(group.borrow_fee.sum()), mean_turnover=float(group.turnover.mean()))
            old = None
            if name == "long":
                old = replicated.loc[replicated.comparison.eq(f"{phase}/W80/L20/{cost:g}"), ["date", "control"]]
            elif name == "joint" and scenario == "eligibility_proxy":
                old = replicated.loc[
                    replicated.comparison.eq(f"{phase}/B0+CS_WIN3/LS50/cash/{cost:g}/0.0835"), ["date", "candidate"]
                ].rename(columns={"candidate": "control"})
            elif name == "long_cash":
                old = replicated.loc[
                    replicated.comparison.eq(f"{phase}/B0+CS_WIN3/LS50/cash/{cost:g}/0.0835"), ["date", "control"]
                ]
            if old is not None:
                if set(old.date) != set(group.date):
                    raise ValueError(f"legacy week keys differ for {phase}/{name}/{cost}")
                delta = group.merge(old, on="date", validate="one_to_one")
                delta["diff"] = delta.net - delta.control
                paired.append(delta.assign(phase=phase))
                row["legacy_average_bps"] = float(delta.control.mean() * 1e4)
                row["difference_bps"] = float(delta["diff"].mean() * 1e4)
            summary.append(row)
    return pd.DataFrame(summary), pd.concat(paired, ignore_index=True), len(replicated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/dataset_v2"))
    parser.add_argument("--cent", action="store_true", help="Report the cent-rounding adjusted diagnostics")
    args = parser.parse_args()
    suffix = "_cent" if args.cent else ""
    summary, paired, v4_rows = diagnose(args.root, suffix)
    out = args.root / f"ledger_diagnostic{suffix}"
    tmp = out.with_name(out.name + ".partial")
    if out.exists():
        raise FileExistsError(out)
    tmp.mkdir(parents=True)
    summary.to_csv(tmp / "summary.csv", index=False)
    paired.to_parquet(tmp / "paired.parquet", index=False)
    (tmp / "limitations.json").write_text(json.dumps(dict(
        evidence_level="execution_proxy",
        legacy_v4_exact_rows=v4_rows,
        net_identity_verified=True,
        unlocated_short_fills=0,
        interpretation=[
            "Raw proxy results preserve all decision dates, including unresolved valuations.",
            "Long-only rows use no locates and are independent of the broker data gap.",
            "Missing corporate actions affect realized wealth even for long-only books.",
            "Differences from v4 include opening-to-opening marking, blocked orders, lot and capital constraints, and raw-price treatment.",
            "Exact historical reference prices, corporate events, and executed stock locates are unavailable.",
        ],
    ), indent=2), encoding="utf-8")
    tmp.rename(out)
    print(summary.loc[summary.book.eq("long")].to_string(index=False))


if __name__ == "__main__":
    main()
