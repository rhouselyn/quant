"""Check every registered reserve predicate independently from weekly net returns."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def statistics(rows):
    capital = pd.Series([1., *(1 + rows.net).cumprod().tolist()])
    years = (rows.exit_at.max() - rows.entry_at.min()).total_seconds() / (365.2425 * 86400)
    return {"cagr": float(capital.iloc[-1] ** (1 / years) - 1),
            "max_drawdown": float((1 - capital / capital.cummax()).max()), "mean_net": float(rows.net.mean())}


def inspect(batch):
    data = {}
    passed = {}
    for phase in ("validation", "test"):
        w = pd.read_parquet(batch / f"{phase}_weeks.parquet")
        tests, cells = {}, {}
        windows = {"all": w}
        if phase == "validation":
            windows.update(through2019=w[w.date.dt.year <= 2019], year2020=w[w.date.dt.year == 2020])
        else:
            windows["through2025"] = w[w.date.dt.year <= 2025]
        for period, frame in windows.items():
            for fee, group in frame.groupby("fee"):
                values = {arm: statistics(g.sort_values("date")) for arm, g in group.groupby("arm")}
                assert set(values) == {"BASE", "CASH_BASE", "FUSION", "RESERVED"}
                assert all(np.isfinite(list(v.values())).all() for v in values.values())
                cells[f"{period}/{fee}"] = values
                base, new = values["BASE"], values["RESERVED"]
                if period == "all":
                    margins = {"cagr_vs_base": new["cagr"] - base["cagr"],
                               "drawdown_vs_base": base["max_drawdown"] - new["max_drawdown"],
                               "cagr_vs_same_cash": new["cagr"] - values["CASH_BASE"]["cagr"],
                               "drawdown_vs_unscaled_model": values["FUSION"]["max_drawdown"] - new["max_drawdown"]}
                elif period == "through2025":
                    margins = {"cagr_vs_base": new["cagr"] - base["cagr"]}
                else:
                    margins = {"mean_net_vs_base": new["mean_net"] - base["mean_net"]}
                tests.update({f"{period}/{fee}/{k}": v for k, v in margins.items()})
        passed[phase] = all(v > 0. for v in tests.values())
        data[phase] = {"strict_positive": passed[phase], "margins": tests, "values": cells}
    assert passed["validation"] == (json.loads((batch / "selection.json").read_text())["selected"] == "RESERVED")
    assert passed["test"] == json.loads((batch / "complete.json").read_text())["historical_gate"]
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("batch", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    result = inspect(args.batch)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print({k: v["strict_positive"] for k, v in result.items()})
