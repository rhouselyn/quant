"""Compare pooled and market-conditional stock heads on the original P6 short book."""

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
import run_pure_short_context_training as context
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parents[1]
PARENT = ROOT / "outputs/pure_hybrid_rosters_v1/a001"
MODES = ("POOLED", "REGIMES")
SEEDS = (42, 43)
STEPS = 320


class StockHeads(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.conv = daily.DailyBackbone("CONV")
        self.regime = nn.Sequential(nn.Linear(12, 16), nn.SiLU(), nn.Linear(16, 1))
        self.head = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 4))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.mode = mode

    def forward(self, x, market):
        batch, names = x.shape[:2]
        parts = self.conv(x.flatten(0, 1)).reshape(batch, names, 3, 2)
        mean, tail = parts.sum(2).unbind(-1)
        raw = self.head(parts.flatten(-2)).reshape(batch, names, 2, 2)
        shift, scale = raw.unbind(-1)
        if self.mode == "POOLED":
            shift = shift.mean(-1, keepdim=True).expand_as(shift)
            scale = scale.mean(-1, keepdim=True).expand_as(scale)
        point = mean[..., None] + shift
        loss = tail[..., None] * (1 + 0.8 * torch.tanh(scale))
        prob = self.regime(market).squeeze(-1).sigmoid()
        score = torch.lerp(point[..., 0] - .5 * loss[..., 0],
                           point[..., 1] - .5 * loss[..., 1], prob.detach()[:, None])
        return score, prob, point, loss


def market_state(x):
    good = x[..., -1].astype(bool)
    obs = np.where(good[..., None], x[..., :3], 0.)
    count = np.maximum(good.sum(1, keepdims=True), 1)
    stats = np.concatenate([obs.sum(1) / count, np.abs(obs).sum(1) / count], axis=1)
    calendar = pd.DataFrame(stats)
    return np.concatenate([calendar.rolling(n, min_periods=1).mean().to_numpy() for n in (5, 20)],
                          axis=1).astype("float32")


def train_paths(panel):
    source = pd.read_parquet(context.OOF, columns=["date", "symbol", "amount", "decision_at", "fold_cutoff"])
    assert source.fold_cutoff.le(source.decision_at).all()
    source = source[source.amount.gt(0)]
    liquid = source[source.groupby("date").amount.rank(pct=True).gt(.60)]
    q = pd.read_parquet(daily.LABELS, columns=["date", "symbol", "valid", "ret", "entry_at", "exit_at", "label_available_at"])
    observed = q[q.valid & q.entry_at.lt(q.exit_at) & q.exit_at.le(q.label_available_at)
                 & q.label_available_at.lt(daily.CUTOFF)]
    liquid = liquid.merge(observed, on=["date", "symbol"], validate="one_to_one")
    returns = np.expm1(liquid.ret.clip(np.log(.6), np.log(1.4)))
    by_day = liquid.assign(ret=returns).groupby("date").ret.agg(["mean", "count"])
    clock = pd.DatetimeIndex(panel["dates"])
    event = {}
    for day, mean, count in by_day.itertuples(name=None):
        if count >= 30:
            event[clock.searchsorted(day, side="right") - 1] = float(mean > .025)
    paths = [weeks for weeks in context.train_windows(panel) if all(w[2] in event for w in weeks)]
    assert len(paths) > 300 and .05 < np.mean(list(event.values())) < .45
    return paths, event


def objective(model, x, market, r, event, ids, days):
    score, prob, point, loss = model(x, market)
    i = event.long()[:, None, None].expand(-1, r.shape[1], 1)
    shape = -100 * (r - r.mean(-1, keepdim=True))
    target_tail = F.relu(100 * r - 5.)
    supervision = F.huber_loss(point.gather(-1, i).squeeze(-1), shape, delta=3.)
    supervision += .5 * F.huber_loss(loss.gather(-1, i).squeeze(-1), target_tail, delta=2.5)
    anchor = torch.full_like(score, 1 / score.shape[-1])
    weight = context.allocate(score, anchor)
    net = context.path(weight, r, ids, days)
    base = context.path(anchor, r, ids, days)
    delta = 100 * (torch.log1p(net) - torch.log1p(base))
    # Penalize extra short losses on broad-up weeks and across the weakest active weeks.
    downside = F.relu(-delta)
    return (.28 * supervision + (prob - event).square().mean() - delta.mean()
            + .45 * downside.topk(2).values.mean() + .65 * (downside * event).mean())


def panel_data():
    daily.OUT = transfer.PRE
    panel = daily.get_panel()
    assert len(panel["names"]) == 580
    return panel, market_state(panel["x"])


def train(key):
    mode, seed = key.split("_")
    seed = int(seed)
    panel, market = panel_data()
    paths, event = train_paths(panel)
    torch.manual_seed(seed)
    model = StockHeads(mode)
    label = f"S_CONV_LIST_{seed}"
    initial = transfer.PRE / (label + ".pt")
    assert sha(initial) == pure.read(transfer.PRE / "fit.json")[label]["weights"]
    model.conv.load_state_dict(torch.load(initial, weights_only=True)["net"])
    opt = torch.optim.AdamW(model.parameters(), lr=.00032, weight_decay=.015)
    p = OUT / (key + ".pt")
    begin = 0
    if p.exists():
        state = torch.load(p, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optim"])
        begin = state["step"]
    for step in range(begin, STEPS):
        rng = np.random.default_rng(seed * 1000 + step)
        value = 0.
        for sampled in rng.integers(len(paths), size=2):
            weeks = paths[sampled]
            pos = np.array([w[2] for w in weeks])
            ids = np.stack([w[3][:10] for w in weeks])
            x = np.stack([panel["x"][(t + context.OFF)[:, None], n].transpose(1, 0, 2) for t, n in zip(pos, ids)])
            r = np.stack([w[4][:10] for w in weeks]).astype("float32")
            days = [(w[1] - w[0]).total_seconds() / 86400 for w in weeks]
            flags = torch.tensor([event[t] for t in pos], dtype=torch.float32)
            value += objective(model, torch.from_numpy(x), torch.from_numpy(market[pos]), torch.from_numpy(r),
                               flags, torch.from_numpy(ids), days) / 2
        assert torch.isfinite(value)
        opt.zero_grad()
        value.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
        if (step + 1) % 40 == 0:
            save(p, lambda temp: torch.save(dict(model=model.state_dict(), optim=opt.state_dict(), step=step + 1), temp))
            print(key, step + 1, float(value.detach()), flush=True)
    pure.dump(OUT / (key + ".json"), dict(weights=sha(p), paths=len(paths), steps=STEPS,
                                           regime_rate=float(np.mean(list(event.values())))))


def evaluate(phase):
    rules = pure.requested(OUT, phase, MODES)["S"]
    dates = study.calendar(phase).index
    frame, schedule, _ = study.phase_inputs(phase, pd.Series(0., index=dates))
    roster = transfer.roster(phase)["S"]
    equal = study.ledger(OUT, phase, "S", frame, schedule, transfer.as_orders(dates, roster, -1))
    receipt = pure.read(PARENT / "complete.json")
    ref = PARENT / f"{phase}_weeks.parquet"
    assert sha(ref) == receipt["files"][ref.name]
    expected = pd.read_parquet(ref, filters=[("arm", "=", "S")]).set_index(["date", "fee"])
    np.testing.assert_allclose(equal[0].set_index(["date", "fee"]).net, expected.net, atol=1e-12, rtol=0)
    books, trace = {"S": [equal]}, []
    if rules:
        panel, market = panel_data()
        pos = pd.DatetimeIndex(panel["dates"]).searchsorted(dates, side="right") - 1
        symbols = pd.Index(panel["names"])
        for mode in rules:
            models = []
            for seed in SEEDS:
                key = f"{mode}_{seed}"
                p = OUT / (key + ".pt")
                assert sha(p) == pure.read(OUT / "fit.json")[key]["weights"]
                model = StockHeads(mode).eval()
                model.load_state_dict(torch.load(p, weights_only=True)["model"])
                models.append(model)
            targets = {}
            with torch.inference_mode():
                for date, t in zip(dates, pos):
                    base = roster.get(date, pd.Series(dtype=float))
                    choice = base.copy()
                    names = symbols.get_indexer(base.index)
                    assert min(names, default=0) >= 0
                    x = torch.from_numpy(panel["x"][(t + context.OFF)[:, None], names].transpose(1, 0, 2).copy())
                    valid = (x[..., -1].mean(-1) >= .75) & x[:, -1, -1].bool()
                    if valid.sum() >= 2:
                        estimates = [m(x[valid][None], torch.from_numpy(market[t:t+1])) for m in models]
                        score, prob, point, tail = (torch.stack(values).mean(0)[0] for values in zip(*estimates))
                        active = base.index[valid.numpy()]
                        choice.loc[active] = context.allocate(score, torch.from_numpy(base.loc[active].to_numpy())).numpy()
                        trace.extend((date, mode, s, float(prob), *u, *v, choice[s])
                                     for s, u, v in zip(active, point.tolist(), tail.tolist()))
                    assert np.isclose(base.sum(), choice.sum(), atol=1e-12, rtol=0)
                    targets[date] = choice
            books["S"].append(study.ledger(OUT, phase, "S_" + mode, frame, schedule,
                                           transfer.as_orders(dates, targets, -1)))
    columns = ["date", "mode", "symbol", "up_probability", "other_return", "up_return",
               "other_tail", "up_tail", "target"]
    save(OUT / f"{phase}_heads.parquet", lambda p: pd.DataFrame(trace, columns=columns).to_parquet(p, index=False))
    pure.finish(OUT, phase, books)


def preflight():
    torch.manual_seed(42)
    x = torch.randn(6, 10, daily.WINDOW, 7)
    market = torch.randn(6, 12)
    r = .04 * torch.randn(6, 10)
    event = torch.tensor([0., 1., 0., 0., 1., 0.])
    ids = torch.arange(10).expand(6, -1)
    for mode in MODES:
        model = StockHeads(mode)
        s, p, a, b = model(x, market)
        torch.testing.assert_close(model(x.flip([1]), market)[0], s.flip([1]))
        torch.testing.assert_close(s, a[..., 0] - .5 * b[..., 0])
        objective(model, x, market, r, event, ids, [7.] * 6).backward()
        assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in model.parameters())
        assert model.regime[-1].weight.grad.abs().max() > 0
    synthetic = np.ones((40, 5, 7), dtype=float)
    prefix = market_state(synthetic[:25])
    synthetic[25:] = 5
    np.testing.assert_array_equal(market_state(synthetic)[:25], prefix)
    pure.dump(OUT / "ready.json", dict(causal_market=True, permutes_stocks=True, initialized_to_parent=True))


def publish():
    deps = [p for p in (PARENT / "source").glob("*.py") if p.name != "weekly_policy_study.py"]
    deps.append(ROOT / "outputs/pure_short_context_training_v1/a001/source/run_pure_short_context_training.py")
    inputs = [context.OOF, daily.LABELS, *[transfer.PRE / n for n in
               ("panel.npz", "data.json", "fit.json", "S_CONV_LIST_42.pt", "S_CONV_LIST_43.pt")],
              PARENT / "complete.json"]
    for phase in ("validation", "test"):
        inputs.extend([PARENT / f"{phase}_weeks.parquet", transfer.bench.BENCH / f"{phase}.json",
                       transfer.bench.BENCH / f"{phase}_orders.parquet"])
    jobs = {"preflight": ["ready.json"]}
    for mode in MODES:
        for seed in SEEDS:
            key = f"{mode}_{seed}"
            jobs[key] = [key + ".pt", key + ".json"]
    jobs.update(lock=["fit.json"], validation=["selection.json", "validation_heads.parquet"],
                history=["complete.json", "test_metrics.csv"])
    study.publish("pure_p6_regime_experts", "a001", Path(__file__),
                  ROOT / "docs/research_20261204_pure_p6_regime_experts_protocol.md", deps, inputs, jobs,
                  prerequisite=["pure_hybrid_rosters_a001_history", "pure_p6_upside_budget_a001_history"])


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    stage = sys.argv[1]
    if stage in ("publish", "preflight"):
        {"publish": publish, "preflight": preflight}[stage]()
    elif stage == "lock":
        keys = [f"{m}_{s}" for m in MODES for s in SEEDS]
        pure.dump(OUT / "fit.json", {k: pure.read(OUT / (k + ".json")) for k in keys})
    elif stage in ("validation", "history"):
        evaluate("test" if stage == "history" else stage)
    else:
        train(stage)
