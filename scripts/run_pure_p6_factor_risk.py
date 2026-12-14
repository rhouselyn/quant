"""Train separate broad-market and candidate-stock upside risk for pure P6 shorts."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import pure_sleeve_study as pure
import run_pure_daily_backbone as daily
import run_pure_hybrid_rosters as transfer
import run_pure_p6_regime_experts as regime
import run_pure_short_context_training as context
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parents[1]
CONTROL = ROOT / "outputs/pure_p6_upside_budget_v1/a001"
REGIME_SOURCE = ROOT / "outputs/pure_p6_regime_experts_v1/a001/source"
REPORT = ROOT / "docs/evidence/20261204_pure_p6_market_residual/acceptance.json"
MODES = ("MARKET", "BASKET", "BOTH")
SEEDS = (42, 43)
STEPS = 280


class FactorRisk(nn.Module):
    def __init__(self):
        super().__init__()
        self.market = nn.Sequential(nn.Linear(12, 24), nn.SiLU(), nn.Linear(24, 2))
        self.stock = daily.DailyBackbone("CONV")
        self.basket = nn.Sequential(nn.Linear(24, 24), nn.SiLU(), nn.Linear(24, 2))

    def forward(self, market, stocks):
        n, count = stocks.shape[:2]
        pieces = self.stock(stocks.flatten(0, 1)).reshape(n, count, 6)
        moment = torch.cat([pieces.mean(1), pieces.std(1, unbiased=False), market], dim=1)
        raw = torch.stack([self.market(market), self.basket(moment)], dim=1)
        logit, size = raw.unbind(-1)
        return logit, F.softplus(size)


def labels_and_inputs(panel, market):
    candidates = pd.read_parquet(context.OOF, columns=["date", "symbol", "amount", "fold_cutoff", "decision_at"])
    assert candidates.fold_cutoff.le(candidates.decision_at).all()
    candidates = candidates[candidates.amount.gt(0)]
    candidates = candidates[candidates.groupby("date").amount.rank(pct=True).gt(.6)]
    f = pd.read_parquet(daily.LABELS, columns=["date", "symbol", "valid", "ret", "entry_at", "exit_at", "label_available_at"])
    good = f.valid & f.entry_at.lt(f.exit_at) & f.exit_at.le(f.label_available_at) & f.label_available_at.lt(daily.CUTOFF)
    actual = candidates.merge(f[good], on=["date", "symbol"], validate="one_to_one")
    actual["simple_pct"] = 100 * np.expm1(actual.ret.clip(np.log(.6), np.log(1.4)))
    by_day = actual.groupby("date").simple_pct.agg(["mean", "count"]).query("count >= 30")
    days = pd.DatetimeIndex(panel["dates"])
    by_day.index = days.searchsorted(by_day.index, side="right") - 1
    assert by_day.index.is_unique
    weeks = {w[2]: w for g in context.train_windows(panel) for w in g if w[2] in by_day.index}
    pos = np.array(sorted(weeks))
    ids = np.stack([weeks[t][3][:10] for t in pos])
    stock_x = np.stack([panel["x"][(t + context.OFF)[:, None], i].transpose(1, 0, 2) for t, i in zip(pos, ids)])
    broad = by_day.loc[pos, "mean"].to_numpy()
    basket = 100 * np.array([weeks[t][4][:10].mean() for t in pos]) - broad
    labels = torch.from_numpy(np.stack([broad, basket], axis=1).astype("float32"))
    assert len(pos) > 390 and ((labels > 2.5).sum(0) >= 30).all()
    return torch.from_numpy(market[pos]), torch.from_numpy(stock_x), labels


def risk_values(logit, size):
    market, basket = (logit.sigmoid() * torch.expm1(size)).unbind(-1)
    return torch.stack([market, basket, market + basket], dim=-1)


def allocation(score, low, high):
    return 1 - .35 * np.clip((score - low) / (high - low), 0., 1.)


def objective(logit, size, label):
    event = label.gt(2.5)
    amount = torch.log1p(F.relu(label - 2.5))
    severity = F.huber_loss(size, amount, delta=.8, reduction="none")
    return F.binary_cross_entropy_with_logits(logit, event.float()) + .5 * (
        (severity * event).sum(0) / event.sum(0).clamp(min=1)).mean()


def train(seed):
    panel, market = regime.panel_data()
    x, stock, y = labels_and_inputs(panel, market)
    torch.manual_seed(seed)
    net = FactorRisk()
    source = f"S_CONV_LIST_{seed}"
    original = transfer.PRE / (source + ".pt")
    assert sha(original) == pure.read(transfer.PRE / "fit.json")[source]["weights"]
    net.stock.load_state_dict(torch.load(original, weights_only=True)["net"])
    opt = torch.optim.AdamW(net.parameters(), lr=.00045, weight_decay=.018)
    state = OUT / f"s{seed}.pt"
    begin = 0
    if state.exists():
        version = torch.load(state, weights_only=True)
        net.load_state_dict(version["model"])
        opt.load_state_dict(version["optimizer"])
        begin = version["step"]
    for step in range(begin, STEPS):
        ix = np.random.default_rng(seed * 1000 + step).choice(len(x), size=48, replace=False)
        loss = objective(*net(x[ix], stock[ix]), y[ix])
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.)
        opt.step()
        if (step + 1) % 40 == 0:
            save(state, lambda p: torch.save(dict(model=net.state_dict(), optimizer=opt.state_dict(), step=step+1), p))
            print(seed, step + 1, float(loss.detach()), flush=True)
    with torch.inference_mode():
        v = risk_values(*net(x, stock)).numpy()
    low, high = np.quantile(v, [.60, .90], axis=0)
    high = np.maximum(high, low + .01)
    sizes = allocation(v, low, high).mean(0)
    pure.dump(OUT / f"s{seed}.json", dict(weights=sha(state), weeks=len(x), low=low.tolist(), high=high.tolist(),
                                          static=sizes.tolist(), positive=y.gt(2.5).sum(0).tolist()))


def forecast(days, roster):
    panel, market = regime.panel_data()
    pos = pd.DatetimeIndex(panel["dates"]).searchsorted(days, side="right") - 1
    symbols = pd.Index(panel["names"])
    fit = pure.read(OUT / "fit.json")
    predictions = []
    for seed in SEEDS:
        model = FactorRisk().eval()
        cfg = fit[str(seed)]
        checkpoint = OUT / f"s{seed}.pt"
        assert sha(checkpoint) == cfg["weights"]
        model.load_state_dict(torch.load(checkpoint, weights_only=True)["model"])
        for d, t in zip(days, pos):
            names = symbols.get_indexer(roster.get(d, pd.Series(dtype=float)).index)
            assert min(names, default=0) >= 0
            inputs = torch.from_numpy(panel["x"][(t + context.OFF)[:, None], names].transpose(1, 0, 2).copy())
            valid = (inputs[..., -1].mean(-1) >= .75) & inputs[:, -1, -1].bool()
            if valid.sum() < 7:
                predictions.append((d, seed, False, *([np.nan] * 4), *([1.] * 3)))
                continue
            with torch.inference_mode():
                l, m = model(torch.from_numpy(market[t:t+1]), inputs[valid][None])
                score = risk_values(l, m)[0].numpy()
            values = allocation(score, np.array(cfg["low"]), np.array(cfg["high"]))
            predictions.append((d, seed, True, *l.sigmoid()[0].tolist(), *torch.expm1(m)[0].tolist(), *values))
    labels = ["date", "seed", "covered", "p_market", "p_basket", "size_market", "size_basket", *MODES]
    return pd.DataFrame(predictions, columns=labels)


def risk_gate(rows, arm):
    if arm.startswith("STATIC_"):
        return False
    f = rows[rows.period.eq("all")].set_index(["arm", "fee"])
    a, matched, base = (f.loc[k] for k in (arm, "STATIC_" + arm, "BASE"))
    return bool((a.sharpe > base.sharpe).all() and (a.mean_delta_bps > 0).all()
                and (a.mean_delta_bps > matched.mean_delta_bps).all())


def evaluate(phase):
    arms = ["BASE", *MODES] if phase == "validation" else study.phase_arms(OUT, phase, MODES)
    days = study.calendar(phase).index
    frame, schedule, _ = study.phase_inputs(phase, pd.Series(0., index=days))
    roster = transfer.roster(phase)["S"]
    old, events = study.ledger(OUT, phase, "S", frame, schedule, transfer.as_orders(days, roster, -1))
    prior = CONTROL / f"{phase}_weeks.parquet"
    assert sha(prior) == pure.read(CONTROL / "complete.json")["files"][prior.name]
    net = pd.read_parquet(prior, filters=[("arm", "=", "S")]).set_index(["date", "fee"]).net
    np.testing.assert_allclose(net, old.set_index(["date", "fee"]).net, atol=1e-12, rtol=0)
    books = [(old.assign(arm="BASE"), events.assign(arm="BASE"))]
    trace = pd.DataFrame()
    if len(arms) > 1:
        trace = forecast(days, roster)
        sizes = trace.groupby("date")[list(MODES)].mean()
        fit = pure.read(OUT / "fit.json")
        constants = dict(zip(MODES, np.mean([fit[str(s)]["static"] for s in SEEDS], axis=0)))
        for k in arms[1:]:
            for label, c in ((k, sizes[k]), ("STATIC_"+k, pd.Series(constants[k], index=days))):
                orders = {d: w * c[d] for d, w in roster.items()}
                books.append(study.ledger(OUT, phase, label, frame, schedule, transfer.as_orders(days, orders, -1)))
    save(OUT / f"{phase}_risks.parquet", lambda p: trace.to_parquet(p, index=False))
    study.finish(OUT, phase, arms, books, risk_gate, risk_gate)


def preflight():
    torch.manual_seed(42)
    net = FactorRisk()
    x = torch.randn(6, 12)
    stocks = torch.randn(6, 10, daily.WINDOW, 7)
    a, b = net(x, stocks)
    j, k = net(x, stocks.flip([1]))
    torch.testing.assert_close(a, j)
    torch.testing.assert_close(b, k)
    objective(a, b, torch.tensor([[0., 4.], [5., 1.]] * 3)).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    np.testing.assert_allclose(allocation(np.array([-1., 0., .5, 1., 2.]), 0, 1), [1., 1., .825, .65, .65])
    pure.dump(OUT / "ready.json", dict(order_invariant=True, exact_budget_bounds=True, two_risk_components=True))


def publish():
    deps = [path for path in REGIME_SOURCE.glob("*.py") if path.name != "weekly_policy_study.py"]
    inputs = [REPORT, context.OOF, daily.LABELS, CONTROL / "complete.json"]
    inputs.extend(transfer.PRE / n for n in ("panel.npz", "data.json", "fit.json", "S_CONV_LIST_42.pt", "S_CONV_LIST_43.pt"))
    for phase in ("validation", "test"):
        inputs.extend([CONTROL / f"{phase}_weeks.parquet", transfer.bench.BENCH / f"{phase}.json",
                       transfer.bench.BENCH / f"{phase}_orders.parquet"])
    stages = {"preflight": ["ready.json"], "s42": ["s42.pt", "s42.json"], "s43": ["s43.pt", "s43.json"],
              "lock": ["fit.json"], "validation": ["selection.json", "validation_risks.parquet"],
              "history": ["complete.json", "test_metrics.csv"]}
    study.publish("pure_p6_factor_risk", "a001", Path(__file__), ROOT / "docs/research_20261204_pure_p6_factor_risk_protocol.md",
                  deps, inputs, stages, prerequisite=["pure_p6_upside_budget_a001_history", "pure_hybrid_rosters_a001_history"])


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    stage = sys.argv[1]
    if stage in ("preflight", "publish"):
        {"preflight": preflight, "publish": publish}[stage]()
    elif stage == "lock":
        pure.dump(OUT / "fit.json", {str(s): pure.read(OUT / f"s{s}.json") for s in SEEDS})
    elif stage in ("validation", "history"):
        evaluate("test" if stage == "history" else stage)
    else:
        train(int(stage[1:]))
