"""Decompose the original P6 short losses using a realized liquid-stock proxy."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_weekly_event_batch import digest

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "outputs/pure_p6_upside_budget_v1/a001"
TAPE = ROOT / "outputs/p6_muon_linear_seeds_v1/orders"
OUT = ROOT / "docs/evidence/20261204_pure_p6_market_residual/acceptance.json"


def market_proxy(path):
    fields = ["date", "symbol", "amount", "long_r", "long_close", "long_entry"]
    tape = pd.read_parquet(path, columns=fields).query("amount > 0")
    liquid = tape[tape.groupby("date").amount.rank(pct=True).gt(.6)]
    filled = liquid[liquid.long_entry & ~liquid.long_close & np.isfinite(liquid.long_r)]
    return filled.groupby("date").long_r.agg(["mean", "count"]).query("count >= 30")["mean"].rename("market")


def sections(phase, frame):
    for period, w in [("all", frame), *frame.groupby(frame.index.year)]:
        up = w.market.gt(.025)
        loss = w.gross_ret.lt(-.05)
        for label, mask in (("up", up), ("other", ~up), ("loss", loss), ("loss_up", loss & up), ("loss_other", loss & ~up)):
            rows = w[mask][["market", "gross_ret", "common", "residual"]]
            if len(rows):
                yield dict(phase=phase, period=str(period), group=label, weeks=len(rows),
                           **(rows.mean() * 1e4).to_dict())


def main():
    completed = BATCH / "complete.json"
    manifest = BATCH / "manifest.json"
    receipts = json.loads(completed.read_text(encoding="utf8"))["files"]
    inputs = json.loads(manifest.read_text(encoding="utf8"))["files"]
    result = []
    for phase in ("validation", "test"):
        t = TAPE / phase / "P6_MUON_SQRELU_linear/L20.parquet"
        p = BATCH / f"{phase}_weeks.parquet"
        assert digest(t) == inputs[str(t)] and digest(p) == receipts[p.name]
        w = pd.read_parquet(p, filters=[("arm", "=", "S"), ("fee", "=", 10)]).set_index("date")
        w = w.join(market_proxy(t), validate="one_to_one")
        assert len(w) == (153 if phase == "validation" else 295) and w.market.notna().all()
        w["common"] = -w.short_w * w.market
        w["residual"] = w.gross_ret - w.common
        result.extend(sections(phase, w))
    output = dict(source=digest(completed), manifest=digest(manifest), code=digest(Path(__file__)), measures_bps=result)
    body = json.dumps(output, indent=2, allow_nan=False) + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        assert OUT.read_text(encoding="utf8") == body
    else:
        pending = OUT.with_suffix(".tmp")
        pending.write_text(body, encoding="utf8")
        pending.replace(OUT)
    print(pd.DataFrame(result).query('period in ["all", "2025"]').round(3).to_string(index=False))


if __name__ == "__main__":
    main()
