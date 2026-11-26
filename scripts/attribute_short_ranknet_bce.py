"""Explain the frozen-BCE relative return using the completed weekly ledgers."""
from pathlib import Path

import numpy as np
import pandas as pd

from complementary_books_data import ROOT, read, sha256, write
from complementary_books_report import paired
from run_backbone_complementarity import OLD


PARENT = ROOT / "outputs/backbone_short_ranknet_v1"
OUT = ROOT / "outputs/backbone_short_ranknet_attribution_v1"
PROTOCOL = ROOT / "docs/research_20261120_short_ranknet_bce_attribution_protocol.md"
REFERENCES = ("B0", "RANK_SHORT")
COMPONENTS = ["gross", "trading_saving", "borrow_saving", "net", "turnover"]
INDEX = ["date", "seed", "signal", "fee"]


def inputs():
    files = [PARENT / name for name in ("input_manifest.json", "weekly.parquet", "paired.csv")]
    parent = PARENT / "complete.json"
    manifest = read(parent)["files"]
    for path in files:
        assert sha256(path) == manifest[path.name]
    assert sha256(OLD) == read(files[0])["inputs"][str(OLD)]
    w = pd.read_parquet(files[1]).set_index(INDEX + ["arm"]).sort_index()
    assert len(w) == 14160 and w.index.is_unique
    np.testing.assert_allclose(w.gross_ret - w.trading_cost - w.borrow_cost, w.net, atol=1e-12, rtol=0)
    assert set(w.index.get_level_values("seed")) == {43, 44, 45, 46}
    dates = w.index.get_level_values("date").unique()
    logits = pd.read_csv(OLD, parse_dates=["date"]).set_index("date").fixed_5.reindex(dates)
    assert logits.notna().all() and len(logits) == 295
    choices = pd.DataFrame({"direction": np.where(logits.gt(0), "long", "short")}, index=dates)
    prior = choices.direction.shift().fillna("initial")
    choices["transition"] = prior + "_to_" + choices.direction
    return w, choices, {str(p): sha256(p) for p in [*files, parent, OLD, PROTOCOL, Path(__file__)]}


def deltas(w, choices):
    relevant = ["gross_ret", "trading_cost", "borrow_cost", "net", "turnover", "long_w", "short_w"]
    a = w.xs("SHORT_ONLY", level="arm")[relevant]
    results = []
    for reference in REFERENCES:
        b = w.xs(reference, level="arm")[relevant]
        assert a.index.equals(b.index)
        d = (a-b).rename(columns={"gross_ret": "gross", "trading_cost": "trading_saving", "borrow_cost": "borrow_saving"})
        d[["trading_saving", "borrow_saving"]] *= -1
        d["log_gap"] = np.log1p(a.net)-np.log1p(b.net)
        np.testing.assert_allclose(d["long_w"], 0, atol=1e-12, rtol=0)
        d = d.reset_index().join(choices, on="date")
        ce = d[d.signal.eq("frozen_bce")].set_index(["date", "seed", "fee"])
        fixed = d[d.signal.eq("fixed50")].set_index(ce.index.names)
        active = ce.direction.eq("short").astype(float)
        for column in ("gross", "borrow_saving"):
            np.testing.assert_allclose(ce[column], 2*active*fixed[column], atol=1e-12, rtol=0)
        np.testing.assert_allclose(d.gross + d.trading_saving + d.borrow_saving, d.net, atol=1e-12, rtol=0)
        results.append(d.assign(reference=reference))
    return pd.concat(results, ignore_index=True)


def partition(prefix, field):
    rows = []
    keys = ["reference", "fee", "signal"]
    for seed, g in [*prefix.groupby("seed"), ("mean", prefix)]:
        seeds = g.seed.nunique()
        for key, part in g.groupby(keys+[field]):
            assert len(part) % seeds == 0
            means = part[COMPONENTS].mean()*1e4
            contributions = part[COMPONENTS].sum()*1e4/(255*seeds)
            rows.append(dict(zip(keys+[field], key), seed=seed, weeks=len(part)//seeds,
                             **{f"{k}_bp": v for k,v in means.items()},
                             **{f"{k}_contribution_bp": v for k,v in contributions.items()}))
    return pd.DataFrame(rows)


def sensitivity(weekly):
    rows, top = [], []
    for reference, g in weekly.groupby("reference"):
        ranking = g.query("fee == 10 and signal == 'frozen_bce' and date.dt.year < 2026").groupby("date").net.mean()
        winners = ranking[ranking > 0].sort_values(ascending=False, kind="stable")
        winners24 = winners[winners.index.year == 2024]
        assert min(len(winners), len(winners24)) >= 5
        for scope, selected in (("all_years", winners.head(5)), ("2024", winners24.head(5))):
            for i, (date, value) in enumerate(selected.items(), 1):
                top.append(dict(reference=reference, scope=scope, rank=i, date=date, avg_bce10_net_bp=value*1e4))
        for (signal, fee), part in g.groupby(["signal", "fee"]):
            table = part.pivot(index="date", columns="seed", values=["net", "log_gap"]).sort_index()
            assert len(table) == 295 and not table.isna().any().any()
            prefix = table.index.year < 2026
            masks = {"through_2025": prefix, "exclude_2024": prefix & (table.index.year != 2024),
                     "exclude_2024_top5": prefix & ~table.index.isin(winners24.index[:5])}
            masks.update({f"exclude_top{n}": prefix & ~table.index.isin(winners.index[:n]) for n in (1, 3, 5)})
            for scope, keep in masks.items():
                net, log = table["net"][keep], table["log_gap"][keep].sum()
                info = dict(reference=reference, signal=signal, fee=fee, scope=scope, weeks=int(keep.sum()))
                for seed in net:
                    rows.append(dict(**info, seed=seed, delta_bp=net[seed].mean()*1e4, log_gap_pct=log[seed]*100))
                interval = paired(table["net"].mean(axis=1).to_numpy(), keep)
                rows.append(dict(**info, seed="mean", seeds_positive=int((log > 0).sum()),
                                 log_gap_pct=log.mean()*100, **interval))
    return pd.DataFrame(rows), pd.DataFrame(top)


def main():
    w, choices, source = inputs()
    weekly = deltas(w, choices)
    prefix = weekly.loc[weekly.date.dt.year.lt(2026)]
    assert prefix.date.nunique() == 255 and len(prefix) == 8160
    metrics, top = sensitivity(weekly)
    previous = pd.read_csv(PARENT / "paired.csv").query("scope == 'through_2025'")
    by_direction = partition(prefix, "direction")
    by_transition = partition(prefix, "transition")
    keys = ["reference", "fee", "signal"]
    own = metrics.query("scope == 'through_2025' and seed == 'mean'").set_index(keys).sort_index()
    previous = previous.set_index(keys).sort_index()
    np.testing.assert_allclose(own[["delta_bp", "low_bp", "high_bp"]], previous[["delta_bp", "low_bp", "high_bp"]], atol=1e-10, rtol=0)
    for df in (by_direction, by_transition):
        g = df[df.seed.eq("mean")].groupby(keys)
        assert g.weeks.sum().eq(255).all()
        np.testing.assert_allclose(g.net_contribution_bp.sum(), own.delta_bp, atol=1e-10, rtol=0)
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = dict(by_direction=by_direction, by_transition=by_transition, sensitivity=metrics, largest_weeks=top)
    for name, df in outputs.items():
        df.to_csv(OUT/f"{name}.csv", index=False)
    write(OUT / "complete.json", dict(inputs=source, weeks=255, seeds=[43, 44, 45, 46],
                                      files={name: sha256(OUT/f"{name}.csv") for name in outputs}))
    print("Directions, cost decomposition, tail sensitivity and previous paired estimates verified.")


if __name__ == "__main__":
    main()
