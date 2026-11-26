"""Joint directional classifier and discrete token allocator experiment."""
import json
import numpy as np
import pandas as pd
import torch

from score_mlp_experiment import OUT, candidates, load_eligibility
from r1111_common import perf_summary, newey_west_t

DEST = OUT / 'directional_discrete'
BUDGETS = np.array([.6, .5, .4])


def pool(d, dates):
    eligible = load_eligibility()
    result = []
    for t, date in enumerate(dates):
        order = np.argsort(-d['score'][t], kind='stable')
        available = d['available'][t] & np.isfinite(d['score'][t])
        long = [i for i in order if available[i]][:50]
        allowed = eligible.get(str((date - pd.offsets.QuarterEnd(1)).to_period('Q')), set())
        short = [i for i in order[::-1] if available[i] and i not in long
                 and d['symbols'][i].split('.')[0] in allowed][:50]
        result.append((np.array(long, dtype=int), np.array(short, dtype=int)))
    return result


def train_direction(d, groups, train):
    features, labels = [], []
    for t in train:
        for side, sign in ((0, 1), (1, -1)):
            ix = groups[t][side]
            good = d['valid'][t, ix] & np.isfinite(d['y'][t, ix]) & (d['y'][t, ix] != 0)
            ix = ix[good]
            features.append(np.column_stack([d['z'][t, ix], np.full(len(ix), sign)]))
            labels.append((sign * d['y'][t, ix] > 0).astype('float32'))
    x = np.concatenate(features).astype('float32')
    y = torch.tensor(np.concatenate(labels))
    mean, std = x.mean(0), x.std(0) + 1e-6
    xt = torch.tensor((x - mean) / std)
    torch.manual_seed(42)
    model = torch.nn.Sequential(torch.nn.Linear(129, 32), torch.nn.GELU(), torch.nn.Linear(32, 1))
    opt = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.01)
    for _ in range(40):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(xt).squeeze(-1), y)
        loss.backward()
        opt.step()
    return model.eval(), mean, std


class Allocation(torch.nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.proj = torch.nn.Linear(129, 32)
        self.attention = attention
        if attention:
            self.token = torch.nn.Parameter(torch.randn(1, 1, 32) * .02)
            self.cross = torch.nn.MultiheadAttention(32, 4, batch_first=True)
            self.norm1 = torch.nn.LayerNorm(32)
            self.ffn = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.GELU(),
                                           torch.nn.Linear(64, 32))
            self.norm2 = torch.nn.LayerNorm(32)
        self.output = torch.nn.Linear(32, 3)

    def forward(self, x):
        h = self.proj(x)
        if self.attention:
            q = self.token.expand(len(x), -1, -1)
            h = self.norm1(q + self.cross(q, h, h, need_weights=False)[0])
            h = self.norm2(h + self.ffn(h)).squeeze(1)
        else:
            h = h.mean(1)
        return self.output(h)


def train_allocator(x, labels, train, attention):
    mean = x[train].reshape(-1, 129).mean(0)
    std = x[train].reshape(-1, 129).std(0) + 1e-6
    xt = torch.tensor((x[train] - mean) / std)
    yt = torch.tensor(labels[train], dtype=torch.long)
    torch.manual_seed(42)
    net = Allocation(attention)
    opt = torch.optim.Adam(net.parameters(), lr=.001, weight_decay=.01)
    for _ in range(40):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(xt), yt)
        loss.backward()
        opt.step()
    return net.eval(), mean, std


def backtest(d, dates, choices, name, *, cost_bps=10, borrow_ann=.08, attribution=False):
    prev = [{}, {}]
    rows = []
    for t, ids, sides, w in choices:
        gross = 0.
        turnover = 0.
        shorts = 0.
        missing = 0
        current = []
        contributions = []
        for side, sign in ((0, 1), (1, -1)):
            selected = sides == sign
            ix, ww = ids[selected], w[selected]
            target = dict(zip(ix.tolist(), ww.tolist()))
            turn = sum(abs(target.get(k, 0) - prev[side].get(k, 0))
                       for k in set(target) | set(prev[side]))
            turnover += turn
            valid = d['valid'][t, ix] & np.isfinite(d['y'][t, ix])
            raw = np.where(valid, np.expm1(d['y'][t, ix]), 0)
            leg = sign * np.dot(ww, raw)
            gross += leg
            missing += int((~valid).sum())
            if side == 1:
                shorts = ww.sum()
            current.append((ix, ww, raw))
            contributions.append(leg - turn * (cost_bps/1e4))
        loan = shorts * borrow_ann / 52
        net = float(gross - turnover * (cost_bps/1e4) - loan)
        for side, (ix, ww, raw) in enumerate(current):
            prev[side] = dict(zip(ix.tolist(), (ww * (1 + raw) / (1 + net)).tolist()))
        rows.append(dict(date=dates[t], arm=name, net=net, turnover=turnover,
                         long_weight=w[sides == 1].sum(), short_weight=shorts, missing=missing))
        if attribution:
            rows[-1].update(long_net=contributions[0], short_net=contributions[1]-loan)
    return pd.DataFrame(rows)


def leg_weights(sides, probs, budget):
    raw = np.exp(probs - probs.max())
    weights = np.zeros(len(sides))
    for sign, share in ((1, budget), (-1, 1 - budget)):
        mask = sides == sign
        if mask.any():
            weights[mask] = share * raw[mask] / raw[mask].sum()
    return weights


def main():
    torch.set_num_threads(4)
    DEST.mkdir(parents=True, exist_ok=True)
    with np.load(OUT / 'frozen_features.npz') as source:
        d = {k: source[k] for k in source.files}
    dates = pd.to_datetime(d['dates'])
    groups = pool(d, dates)
    old = candidates(d)
    stocks = {}
    xalloc = np.zeros((len(dates), 50, 129), dtype='float32')
    labels = np.full(len(dates), -1)
    for year in (2023, 2024, 2025, 2026):
        current = np.flatnonzero(dates.year == year)
        train = np.arange(2, max(2, current[0] - 2))
        model, mean, std = train_direction(d, groups, train)
        for t in current:
            ix = np.r_[groups[t][0], groups[t][1]]
            side = np.r_[np.ones(len(groups[t][0])), -np.ones(len(groups[t][1]))]
            if len(ix) < 50 or not d['valid'][t].any():
                continue
            x = np.column_stack((d['z'][t, ix], side)).astype('float32')
            with torch.no_grad():
                probability = torch.sigmoid(model(torch.tensor((x - mean) / std))).numpy().ravel()
            chosen = np.argsort(-probability, kind='stable')[:50]
            ids, sides, probs = ix[chosen], side[chosen], probability[chosen]
            xalloc[t] = x[chosen]
            valid = d['valid'][t, ids] & np.isfinite(d['y'][t, ids])
            ret = np.where(valid, np.expm1(d['y'][t, ids]), 0)
            utility = [np.dot(leg_weights(sides, probs, b) * sides, ret)
                       - leg_weights(sides, probs, b)[sides == -1].sum() * .08 / 52 for b in BUDGETS]
            spread = utility[0] - utility[2]
            labels[t] = 0 if spread > .001 else (2 if spread < -.001 else 1)
            stocks[t] = (ids, sides, probs)
        print(f'directional {year}, training {len(train)} weeks', flush=True)
    selected_rows = []
    for t, (ids, sides, probs) in stocks.items():
        raw = np.exp(probs - probs.max())
        for ix, side, probability, weight in zip(ids, sides, probs, raw / raw.sum()):
            selected_rows.append(dict(date=dates[t], symbol=d['symbols'][ix],
                                      side='long' if side == 1 else 'short',
                                      confidence=float(probability), global_weight=float(weight)))
    pd.DataFrame(selected_rows).to_csv(DEST / 'selected_stocks.csv', index=False)
    choices = {k: [] for k in ('global', 'equal', 'fixed60', 'fixed50', 'fixed40', 'attention', 'mean', 'old40_10')}
    predictions = []
    for year in (2024, 2025, 2026):
        current = np.flatnonzero(dates.year == year)
        train = np.arange(0, max(0, current[0] - 2))
        train = train[labels[train] >= 0]
        assert len(train) > 10
        models = {name: train_allocator(xalloc, labels, train, name == 'attention')
                  for name in ('attention', 'mean')}
        for t in current:
            if t not in stocks:
                continue
            ids, sides, probs = stocks[t]
            raw = np.exp(probs - probs.max())
            choices['global'].append((t, ids, sides, raw / raw.sum()))
            choices['equal'].append((t, ids, sides, leg_weights(sides, np.zeros(50), .5)))
            for name, b in zip(('fixed60', 'fixed50', 'fixed40'), BUDGETS):
                choices[name].append((t, ids, sides, leg_weights(sides, probs, b)))
            for name, (net, mean, std) in models.items():
                with torch.no_grad():
                    logits = net(torch.tensor(((xalloc[t:t+1] - mean) / std))).numpy()[0]
                pick = int(logits.argmax())
                choices[name].append((t, ids, sides, leg_weights(sides, probs, BUDGETS[pick])))
                predictions.append(dict(date=dates[t], model=name, pick=pick, truth=int(labels[t]),
                                        s60=logits[0], s50=logits[1], s40=logits[2]))
            ids_old = np.r_[old[t][0], old[t][1]]
            sides_old = np.r_[np.ones(len(old[t][0])), -np.ones(len(old[t][1]))]
            if len(ids_old):
                choices['old40_10'].append((t, ids_old, sides_old, leg_weights(sides_old, np.zeros(len(ids_old)), .5)))
        print(f'allocator {year}, training {len(train)} weeks', flush=True)
    frames = {name: backtest(d, dates, value, name) for name, value in choices.items()}
    pd.concat(frames.values()).to_csv(DEST / 'weekly.csv', index=False)
    pd.DataFrame(predictions).to_csv(DEST / 'allocation_predictions.csv', index=False)
    base = frames['fixed50'].set_index('date').net
    report = {}
    for name, frame in frames.items():
        delta = frame.set_index('date').net - base
        report[name] = dict(**perf_summary(frame.net), delta_bps=float(delta.mean() * 1e4),
                            nw_t=newey_west_t(delta), avg_long=float(frame.long_weight.mean()),
                            turnover=float(frame.turnover.mean()), missing=int(frame.missing.sum()),
                            yearly_bps={str(y): float(v.mean() * 1e4) for y, v in delta.groupby(delta.index.year)})
    (DEST / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    torch.manual_seed(42)
    net = Allocation(True).eval()
    xx = torch.randn(2, 50, 129)
    perm = torch.randperm(50)
    assert torch.allclose(net(xx), net(xx[:, perm]), atol=1e-6)
    assert np.allclose(leg_weights(np.array([1, -1]), np.zeros(2), .6), [.6, .4])
    main()
