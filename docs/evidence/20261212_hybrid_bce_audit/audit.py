"""Decompose existing frozen accounts only. Run from the project root."""
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = Path("outputs")
files = {}


def check(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    files[path.as_posix()] = digest
    return digest


def load(folder, book, receipt="complete.json"):
    src = OUT / folder
    check(src / receipt)
    expected = json.loads((src / receipt).read_text(encoding="utf8"))["files"][book]
    if check(src / book) != expected:
        raise ValueError(book)
    return pd.read_parquet(src / book)


def equal(lhs, rhs):
    np.testing.assert_allclose(lhs, rhs, atol=1e-10, rtol=0, equal_nan=False)


def describe(d):
    valid = d.loc[d.active]
    largest = valid.spread.abs().nlargest(int(np.ceil(len(valid) / 10))).index
    avg = lambda x: float(1e4 * x.sum() / len(d))
    within = d.within
    return dict(
        weeks=len(d),
        active=len(valid),
        long=int(valid.long.sum()),
        short=int((~valid.long).sum()),
        correct=int(((2 * valid.long.astype(int) - 1) * valid.spread > 0).sum()),
        equal=avg(d.half),
        tilt=avg(d.tilt),
        between=avg(d.between),
        within=avg(within),
        within_long=avg(within[d.long]),
        within_short=avg(within[d.active & ~d.long]),
        largest_n=len(largest),
        within_largest=avg(within.loc[largest]),
        within_rest=avg(within.drop(largest)),
        trade=avg(d.trade),
        net=avg(d.net),
    )


def decompose(hybrid, legs, score, fee, n):
    def index(frame, arm):
        w = frame[(frame.fee == fee) & (frame.arm == arm)].set_index("date")
        assert w.index.is_unique and w.index.equals(score.index)
        return w

    h = index(hybrid, "HYBRID")
    long = index(legs, "L")
    short = index(legs, "S")
    assert len(h) == n and h.index.is_monotonic_increasing
    for leg in [long, short]:
        assert h.entry_at.equals(leg.entry_at) and h.exit_at.equals(leg.exit_at)
    active = score.notna()
    side = score > 0
    assert active.sum() == (140 if n == 153 else 295)
    assert (h.long_w > 0).equals(side)
    assert (h.short_w > 0).equals(active & ~side)
    for c in ["gross_ret", "borrow_cost"]:
        chosen = long[c].where(side, short[c]).where(active, 0)
        equal(chosen, h[c])
    l = long.gross_ret - long.borrow_cost
    s = short.gross_ret - short.borrow_cost
    p = side[active].mean()
    q = side.astype(float).where(active).groupby(h.index.year).transform("mean")
    d = pd.DataFrame(index=h.index)
    d["long"], d["active"] = side, active
    d["spread"] = (l - s).where(active, 0)
    d["half"] = ((l + s) / 2).where(active, 0)
    d["tilt"] = (p - 0.5) * d.spread
    d["between"] = (q - p) * d.spread
    d["within"] = (side - q) * d.spread
    d["trade"], d["net"] = h.trading_cost, h.net
    assert not d.isna().any().any()
    equal(d.half + d.tilt + d.between + d.within - d.trade, d.net)
    row = describe(d)
    both = active & active.shift(1, fill_value=False)
    gain = side.astype(int).diff() * d.spread
    row.update(
        adjacent=int(both.sum()), current_minus_lag=float(gain[both].mean() * 1e4)
    )
    row["annual"] = {str(y): describe(g) for y, g in d.groupby(d.index.year)}
    return row


def main():
    result = {}
    for phase, signal_phase, n in [
        ("validation", "validation", 153),
        ("test", "history", 295),
    ]:
        h = load("hybrid_benchmark_v1/a001", phase + "_weeks.parquet", phase + ".json")
        legs = load("pure_hybrid_rosters_v1/a001", phase + "_weeks.parquet")
        score = load(
            "p6_transfer_v1/a001/book_inputs", signal_phase + "-signal.parquet"
        ).logit
        for fee in [10, 30]:
            row = decompose(h, legs, score, fee, n)
            result[f"{phase}_{fee}"] = row
            print(phase, fee, {k: round(v, 3) for k, v in row.items() if k != "annual"})
    check(Path(__file__))
    check(Path("docs/research_20261212_hybrid_bce_audit_protocol.md"))
    out = dict(
        inputs=files,
        python=platform.python_version(),
        pandas=pd.__version__,
        numpy=np.__version__,
        results=result,
    )
    data = (
        json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode()
    target = HERE / "audit.json"
    if target.exists():
        if target.read_bytes() != data:
            raise ValueError("Archive differs. Review in a new attempt.")
    else:
        target.write_bytes(data)


if __name__ == "__main__":
    main()
