"""Measure the ex-post gross ranking opportunity inside the original P6 short roster."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_b0_long_transfer import FEES, account
from audit_weekly_event_batch import digest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/pure_p6_upside_budget_v1/a001"
OUT = ROOT / "docs/evidence/20261204_pure_p6_rank_capacity/acceptance.json"


def perfect_gross(fills):
    """Keep blocked orders and allocate active capital to best realized short returns first."""
    result = fills.copy()
    for _, group in fills[fills.filled.gt(0)].groupby("date"):
        np.testing.assert_allclose(group.filled, .1, atol=1e-12, rtol=0)
        ranked = group.assign(payoff=-group.asset_r.fillna(0.)).sort_values(
            ["payoff", "symbol"], ascending=[False, True])
        room = .05 * len(ranked) - .10 * np.arange(len(ranked))
        weights = .05 + np.clip(room, 0., .10)
        np.testing.assert_allclose(weights.sum(), group.filled.sum(), atol=1e-12, rtol=0)
        result.loc[ranked.index, ["desired", "filled"]] = np.column_stack([weights, weights])
    return result


def summarize(book):
    net = book.net.to_numpy()
    equity = np.r_[1., np.cumprod(1 + net)]
    return dict(weeks=len(net), net_bps=net.mean() * 1e4, gross_bps=book.gross_ret.mean() * 1e4,
                drawdown=float(np.max(1 - equity / np.maximum.accumulate(equity))))


def main():
    completed = SOURCE / "complete.json"
    hashes = json.loads(completed.read_text(encoding="utf8"))["files"]
    metrics, tails = [], []
    for phase in ("validation", "test"):
        weekly_path, events_path = (SOURCE / f"{phase}_{kind}.parquet" for kind in ("weeks", "events"))
        assert all(digest(p) == hashes[p.name] for p in (weekly_path, events_path))
        weekly = pd.read_parquet(weekly_path).query('arm == "S"')
        fills = pd.read_parquet(events_path).query('arm == "S"')
        assert fills.side.eq(-1).all() and not fills.duplicated(["date", "symbol"]).any()
        best = perfect_gross(fills)
        for fee in FEES:
            w = weekly[weekly.fee.eq(fee)].set_index("date")
            schedule = w[["entry_at", "exit_at"]]
            old, ideal = (account(schedule, tape, fee) for tape in (fills, best))
            np.testing.assert_allclose(old.net, w.net, atol=1e-12, rtol=0)
            assert (ideal.gross_ret >= old.gross_ret - 1e-12).all()
            windows = {"all": old.index}
            if phase == "test":
                windows["2025"] = old.index[old.index.year == 2025]
            for period, ds in windows.items():
                for arm, book in (("P6", old), ("hindsight_gross", ideal)):
                    metrics.append(dict(phase=phase, period=period, fee=fee, arm=arm, **summarize(book.loc[ds])))
                bad = old.loc[ds].query("gross_ret < -.05").index
                tails.append(dict(phase=phase, period=period, fee=fee, weeks=len(bad),
                                  baseline_gross_bps=old.loc[bad].gross_ret.mean() * 1e4,
                                  hindsight_gross_bps=ideal.loc[bad].gross_ret.mean() * 1e4,
                                  hindsight_negative=int(ideal.loc[bad].gross_ret.lt(0).sum())))
    payload = dict(source=digest(completed), code=digest(Path(__file__)), metrics=metrics, severe_baseline_weeks=tails)
    out = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if OUT.exists():
        assert OUT.read_text(encoding="utf8") == out
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        pending = OUT.with_suffix(".tmp")
        pending.write_text(out, encoding="utf8")
        pending.replace(OUT)
    print(pd.DataFrame(metrics).query('fee == 10').round(4).to_string(index=False))
    print(pd.DataFrame(tails).query('fee == 10').round(4).to_string(index=False))


if __name__ == "__main__":
    main()
