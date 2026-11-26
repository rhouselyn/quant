"""Differentiable basket objectives and paired fixed-list BCE."""
import copy

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from attention_followup import LegPool

ARMS = ("D", "M", "A", "B", "C")
SLOTS = (20, 10)
POOLS = (100, 50)
SEEDS = (42, 43, 44)
FEE = .0835


def make_pools(source, features):
    groups = []
    for date, frame in source.groupby("date", sort=True):
        known = frame.dropna(subset=["score_long", "score_short"])
        long = known.sort_values(["score_long", "symbol"], ascending=[False, True]).head(POOLS[0])
        liquid = known.loc[np.isfinite(known.amount) & known.amount.gt(0)]
        short = liquid.loc[liquid.amount.rank(pct=True).gt(.6) & liquid.short_ok
                           & ~liquid.symbol.isin(long.symbol)]
        short = short.sort_values(["score_short", "symbol"]).head(POOLS[1])
        pools = []
        for pool, side, sign, k, size in zip((long, short), ("long", "short"), (1, -1), SLOTS, POOLS):
            score = sign * pool[f"score_{side}"].to_numpy()
            rank = np.arange(1, len(pool) + 1)
            margin = score - score[min(k, len(pool)) - 1] if len(pool) else score
            x = np.column_stack([pool[features].to_numpy(), score, rank / max(len(pool), 1), margin])
            assert np.isfinite(x).all(), (date, side, "nonfinite rerank inputs")
            r = sign * pool[f"{side}_r"].to_numpy() if f"{side}_r" in pool else np.full(len(pool), np.nan)
            if side == "short" and len(pool) and "borrow_days" in pool:
                r -= FEE * pool.borrow_days.to_numpy() / 365
            # Charge the planned short fee even if the asset valuation is missing.
            proxy = np.nan_to_num(r, nan=-FEE * frame.borrow_days.iloc[0] / 365
                                 if side == "short" and "borrow_days" in frame else 0.)
            pools.append((pool.symbol.to_numpy(), x.astype("float32"), score.astype("float32"), r, proxy))
        groups.append((date, pools))
    return groups


def packed(groups, scales=None):
    legs = []
    for j, size in enumerate(POOLS):
        rows = [p[j] for _, p in groups]
        x = np.concatenate([p[1] for p in rows])
        mu, sd = (x.mean(0), x.std(0).clip(1e-6)) if scales is None else scales[j]
        width = len(mu)
        raw = np.zeros((len(rows), size, width), dtype=np.float32)
        score = np.zeros((len(rows), size), dtype=np.float32)
        realized = np.zeros_like(score)
        mask = np.zeros_like(score, dtype=bool)
        for i, (_, f, s, _, r) in enumerate(rows):
            n = len(s)
            raw[i, :n], score[i, :n], realized[i, :n], mask[i, :n] = (f - mu) / sd, s, r, True
        legs.append((tuple(map(torch.from_numpy, (raw, score, realized, mask))), (mu, sd)))
    return [leg for leg, _ in legs], [scale for _, scale in legs]


class Reranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.code = nn.ModuleList(nn.Sequential(nn.Linear(33, 16), nn.GELU()) for _ in SLOTS)
        self.head = nn.ModuleList(nn.Sequential(nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1)) for _ in SLOTS)
        for head in self.head:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, legs, cross=False):
        encoded = [net(leg[0]) for net, leg in zip(self.code, legs)]
        masks = [leg[3].unsqueeze(-1) for leg in legs]
        context = [(e * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1)
                   for e, m in zip(encoded, masks)]
        if cross:
            context.reverse()
        return [leg[1] + .25 * self.head[j](torch.cat([e, context[j].expand_as(e)], -1)).squeeze(-1).tanh()
                for j, (leg, e) in enumerate(zip(legs, encoded))]


def soft_topk(score, mask, k, temperature=.10):
    active = mask.sum(-1, keepdim=True) > k
    need = mask & active
    with torch.no_grad():
        low = score.masked_fill(~mask, torch.inf).amin(-1, keepdim=True) - 4
        high = score.masked_fill(~mask, -torch.inf).amax(-1, keepdim=True) + 4
        low, high = [torch.where(active, x, 0.) for x in (low, high)]
        for _ in range(32):
            mid = (low + high) / 2
            above = (((score - mid) / temperature).sigmoid() * need).sum(-1, keepdim=True) > k
            low, high = torch.where(above, mid, low), torch.where(above, high, mid)
        center = (low + high) / 2
        prob = ((score - center) / temperature).sigmoid()
        slope = prob * (1 - prob) * need
        slope = slope / slope.sum(-1, keepdim=True).clamp_min(1e-12)
    # The detached root needs the implicit derivative of its quota equation.
    correction = ((score - score.detach()) * slope).sum(-1, keepdim=True)
    soft = ((score - center - correction) / temperature).sigmoid()
    return torch.where(active, soft * mask, mask.to(score.dtype)) / k


def tail_average(losses, fraction):
    sizes = (len(losses) * fraction - torch.arange(len(losses), device=losses.device)).clamp(0, 1)
    return (losses.sort(descending=True).values * sizes).sum() / sizes.sum()


def objective(arm, long, short, weak):
    loss = -(long + short).mean() / 2
    if arm != "M":
        loss -= torch.minimum(short[weak[0]].mean(), long[weak[1]].mean())
    if arm == "B":
        loss += tail_average((.02 - torch.maximum(long, short)).relu(), .10)
    return loss


def fit_selectors(groups, weak):
    legs, scales = packed(groups)
    weak = [torch.as_tensor(x, dtype=torch.bool) for x in weak]
    results = {}
    for arm in ARMS[1:]:
        torch.manual_seed(42)
        model = Reranker()
        optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.01)
        trace = []
        for _ in range(100):
            optimizer.zero_grad()
            scores = model(legs, cross=arm == "C")
            returns = [(soft_topk(s, leg[3], k) * leg[2]).sum(-1)
                       for s, leg, k in zip(scores, legs, SLOTS)]
            loss = objective(arm, *returns, weak)
            loss.backward()
            optimizer.step()
            trace.append(float(loss.detach()))
        assert np.isfinite(trace).all()
        results[arm] = model.state_dict(), trace
    return results, scales


@torch.inference_mode()
def rank(groups, selectors=None):
    if selectors is None:
        return {"D": [p for _, p in groups]}
    models, scales = selectors
    legs, _ = packed(groups, scales)
    model = Reranker().eval()
    result = {}
    for arm in ARMS:
        if arm == "D":
            scores = [leg[1] for leg in legs]
        else:
            model.load_state_dict(models[arm][0])
            scores = model(legs, cross=arm == "C")
        output = []
        for i, (_, pools) in enumerate(groups):
            pair = []
            for pool, priority in zip(pools, scores):
                order = np.lexsort((pool[0], -priority[i, :len(pool[0])].numpy()))
                pair.append(tuple(x[order] for x in pool))
            output.append(pair)
        result[arm] = output
    return result


def nominal(pair, slots=SLOTS, proxy=False):
    return np.array([pool[4 if proxy else 3][:k].sum() / k for pool, k in zip(pair, slots)])


def sample(pair, ranks):
    return [tuple(x[idx] for x in pool) for pool, idx in zip(pair, ranks)]


def bce_inputs(pair, symbols, vectors):
    x = np.zeros((50, 129), dtype=np.float32)
    for pool, start, n, side in zip(pair, (0, 40), (40, 10), (1, -1)):
        ids = symbols.get_indexer(pool[0][:n])
        assert (ids >= 0).all()
        x[start:start + len(ids), :128] = vectors[ids]
        x[start:start + n, 128] = side
    return x


def perturbations(ranked, common):
    enabled = set(np.random.default_rng(61118).choice(common, len(common) // 2, replace=False))
    variants = {}
    for i in sorted(enabled):
        rng = np.random.default_rng(np.random.SeedSequence([61118, int(i), 0]))
        if any(len(rows[i][j][0]) < n for rows in ranked.values()
               for j, n in enumerate((50, 20))):
            continue
        seen = {(tuple(range(40)), tuple(range(10)))}
        for _ in range(3):
            ranks = tuple(np.sort(rng.choice(pool, size=n, replace=False))
                          for pool, n in zip((50, 20), (40, 10)))
            key = tuple(map(tuple, ranks))
            if key not in seen and all(np.isfinite(nominal(sample(rows[i], ranks))).all() for rows in ranked.values()):
                seen.add(key)
                variants.setdefault(i, []).append(ranks)
    return variants


def fit_bce(x, y, vx, vy, aug, ay, counts):
    mu = x.mean((0, 1))
    sd = x.std((0, 1)) + 1e-6
    x, vx, aug = [torch.from_numpy((a - mu) / sd) for a in (x, vx, aug)]
    y, vy, ay = [torch.as_tensor(a, dtype=torch.float32) for a in (y, vy, ay)]
    origins = np.repeat(np.arange(len(x)), counts)
    best, logs = {}, []
    for seed in SEEDS:
        for alpha in (0., .05):
            torch.manual_seed(seed)
            model = LegPool(False)
            opt = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.01)
            weights = torch.from_numpy(np.where(counts > 0, 1 - alpha, 1.).astype("float32"))
            variant_weights = torch.from_numpy((alpha / counts[origins]).astype("float32"))
            assert np.allclose(weights.numpy() + np.bincount(origins, variant_weights.numpy(),
                                                            minlength=len(x)), 1.)
            best_loss = float("inf")
            for step in range(1, 101):
                if step == 11:
                    projection = [p.detach().clone() for p in model.proj.parameters()]
                    model.proj.requires_grad_(False)
                opt.zero_grad()
                loss = (F.binary_cross_entropy_with_logits(model(x)[:, 0], y, reduction="none") * weights).sum()
                if alpha and len(aug):
                    loss += (F.binary_cross_entropy_with_logits(model(aug)[:, 0], ay, reduction="none")
                             * variant_weights).sum()
                loss /= len(x)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    val = F.binary_cross_entropy_with_logits(model(vx)[:, 0], vy).item()
                logs.append(dict(seed=seed, alpha=alpha, step=step, train=float(loss.detach()), val=val))
                state = None
                if val < best_loss:
                    best_loss = val
                    state = copy.deepcopy(model.state_dict())
                    best[seed, alpha] = dict(model=state, step=step, val=val)
                if alpha and step == best[seed, 0.]["step"]:
                    best[seed, "same_step"] = dict(model=state or copy.deepcopy(model.state_dict()), step=step, val=val)
            assert all(torch.equal(a, b) for a, b in zip(projection, model.proj.parameters()))
    return dict(mu=mu, sd=sd, heads=best, prevalence=float(y.mean()),
                always_long=bool(y.mean() > .5)), logs


@torch.inference_mode()
def logits(bundle, x):
    x = torch.from_numpy((x - bundle["mu"]) / bundle["sd"])
    model = LegPool(False).eval()
    values = {}
    for key, name in ((0., "plain"), (.05, "fixed5"), ("same_step", "fixed5_same_step")):
        seed_outputs = []
        for seed in SEEDS:
            model.load_state_dict(bundle["heads"][seed, key]["model"])
            seed_outputs.append(model(x)[:, 0].numpy())
        values[name] = np.mean(seed_outputs, axis=0)
    return values


def self_check():
    s = torch.tensor([[0., .1, -.12, .03], [1., 1., 1., 1.], [0., 0., 0., 0.],
                      [0., 2., 0., 0.]], dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.bool)
    w = soft_topk(s, mask, 2)
    torch.testing.assert_close(w.sum(-1), torch.tensor([1., 1., 0., .5], dtype=s.dtype))
    assert torch.autograd.gradcheck(lambda scores: soft_topk(scores, mask, 2), (s,), eps=1e-4)
    a = torch.tensor([-.02, .01, .007], requires_grad=True)
    b = torch.tensor([.01, -.03, .02], requires_grad=True)
    loss = objective("A", a, b, [[False, True, False], [True, False, False]])
    grad = torch.autograd.grad(loss, (a, b))
    assert grad[1][1] < grad[1][0] < 0
    assert np.isclose(tail_average(torch.arange(11.).float(), .10).item(), 10 - 1/11)
    pair = [(np.array([f"a{i}" for i in range(50)]), np.zeros((50, 33)), np.zeros(50), np.arange(50.), np.arange(50.)),
            (np.array([f"b{i}" for i in range(20)]), np.zeros((20, 33)), np.zeros(20), np.zeros(20), np.zeros(20))]
    assert nominal(pair)[0] == 9.5 and nominal(pair, slots=(40, 10))[0] == 19.5
    variants = perturbations({"D": [pair] * 12, "A": [pair] * 12}, np.arange(12))
    assert len(variants) == 6 and sum(map(len, variants.values())) == 18
    print("soft quota gradient, tails, basket labels and fixed draw checks passed", flush=True)

