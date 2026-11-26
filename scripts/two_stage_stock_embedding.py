"""Short masked-embedding pretraining screen with a frozen ranking probe."""
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F

from directional_2018_experiment import OUT as CACHE, ROOT, arrays
from quant_mvp.hierarchy import TemporalTower, masked_infonce
from quant_mvp.long_only import long_only_backtest
from r1111_common import perf_summary, write_json

OUT = CACHE / 'two_stage_embedding'
STEPS = 512
PENALTIES = (.001, .01, .1, 1.)


def masked_views(windows, generator):
    length = windows.shape[1]
    start = torch.randint(length - 8, (len(windows), 1), generator=generator, device=windows.device)
    position = torch.arange(length, device=windows.device)[None]
    return (position >= start) & (position < start+8)


def pretrain(cfg, data, arm, device):
    torch.manual_seed(42)
    model = TemporalTower(cfg).to(device)
    if arm == 'random':
        return model.encoder.eval().requires_grad_(False), []
    path = OUT / f'{arm}_encoder.pt'
    if path.exists():
        saved = torch.load(path, map_location=device, weights_only=True)
        model.encoder.load_state_dict(saved['encoder'])
        return model.encoder.eval().requires_grad_(False), saved['loss']
    decoder = nn.Linear(cfg['embedding_dim'], cfg['n_features']).to(device)
    parameters = (list(model.encoder.parameters()) + list(decoder.parameters()) if arm == 'masked_reconstruction'
                  else list(model.parameters()))
    optimizer = torch.optim.AdamW(parameters, lr=.0008, weight_decay=1e-5)
    x, _, _, _, available, observed = data[:6]
    dates = np.flatnonzero((available.sum(1) >= 32) & (np.arange(len(x)) >= cfg['lookback']-1)
                           & (np.arange(len(x)) < cfg['train_end']))
    rng = np.random.default_rng(42)
    generator = torch.Generator(device=device).manual_seed(42)
    losses = []
    for step in range(1, STEPS + 1):
        t = rng.choice(dates)
        eligible = np.flatnonzero(available[t])
        ids = rng.choice(eligible, min(96, len(eligible)), replace=False)
        seq = slice(t-cfg['lookback']+1, t+1)
        windows = torch.from_numpy(x[seq, ids].transpose(1, 0, 2)).to(device)
        observed_rows = torch.from_numpy(observed[seq, ids].T.copy()).to(device)
        mask = masked_views(windows, generator)
        optimizer.zero_grad(set_to_none=True)
        if arm == 'masked_reconstruction':
            tokens = model.encoder(windows.masked_fill(mask[..., None], 0), normalize=False, return_sequence=True)
            target = mask & observed_rows
            loss = F.smooth_l1_loss(decoder(tokens[target]), windows[target])
        else:
            mask2 = masked_views(windows, generator)
            mask2[:, -1] = True
            query = model(windows.masked_fill(mask[..., None], 0))
            key = model(windows.masked_fill(mask2[..., None], 0))
            valid = torch.ones((1, len(windows)), dtype=torch.bool, device=device)
            loss = masked_infonce(query[None], key[None], valid, temperature=.1)
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if step % 128 == 0:
            print(arm, step, round(float(np.mean(losses[-128:])), 5), flush=True)
    torch.save(dict(encoder=model.encoder.state_dict(), loss=losses), path)
    return model.encoder.eval().requires_grad_(False), losses


def embed(model, data, indices, lookback, device):
    x, _, _, _, available = data[:5]
    t, s = np.where(available[indices])
    anchor = indices[t]
    z = np.zeros((len(indices), x.shape[1], model.embedding.out_features), dtype=np.float32)
    offsets = np.arange(lookback) - lookback + 1
    with torch.inference_mode():
        for start in range(0, len(t), 768):
            chunk = slice(start, start+768)
            windows = x[anchor[chunk, None] + offsets, s[chunk, None]]
            z[t[chunk], s[chunk]] = model(torch.from_numpy(windows).to(device)).cpu().numpy()
    return z


def eval_score(score, data, indices):
    _, y, valid, _, available, _, dates, symbols = data[:8]
    tradable = data[12]
    scores = np.where(available[indices], score, np.nan)
    mask = valid[indices] & available[indices]
    frame = pd.DataFrame(dict(date=np.repeat(pd.to_datetime(dates[indices]), len(symbols)),
        symbol=np.tile(symbols, len(indices)), score=scores.ravel(),
        realized_return=np.where(mask, y[indices], np.nan).ravel(), tradable=tradable[indices].ravel()))
    curve, _ = long_only_backtest(frame, top_n=40, execution='monday_open')
    ics = [np.corrcoef(rankdata(row[keep]), rankdata(target[keep]))[0,1]
           for row, target, keep in zip(scores, y[indices], mask)]
    assert len(curve) == len(indices)
    return curve, dict(**perf_summary(curve.long_net_return), rank_ic=float(np.nanmean(ics)))


def fit_probe(features, data, train, val, test):
    _, y, valid, _, available = data[:5]
    train_z, rank_y = [], []
    for row, t in enumerate(train):
        use = available[t] & valid[t]
        train_z.append(features[row, use])
        rank_y.append((rankdata(y[t, use]) / (use.sum()+1) - .5).astype(np.float32))
    x = torch.from_numpy(np.concatenate(train_z))
    target = torch.from_numpy(np.concatenate(rank_y))
    mean, std = x.mean(0), x.std(0, correction=0) + 1e-6
    x = (x-mean)/std
    gram, rhs = x.T @ x, x.T @ target
    eye = torch.eye(x.shape[1]) * len(x)
    val_z = (torch.from_numpy(features[len(train):len(train)+len(val)])-mean)/std
    best_sharpe = -np.inf
    for penalty in PENALTIES:
        coef = torch.linalg.solve(gram+penalty*eye, rhs)
        curve, stats = eval_score((val_z @ coef).numpy(), data, val)
        if stats['sharpe'] > best_sharpe:
            best_sharpe, best, val_curve, val_stats, chosen = stats['sharpe'], coef, curve, stats, penalty
    test_z = (torch.from_numpy(features[-len(test):])-mean)/std
    test_curve, test_stats = eval_score((test_z @ best).numpy(), data, test)
    return val_curve, test_curve, dict(ridge=chosen, val=val_stats, test=test_stats), dict(mean=mean, std=std, coef=best)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = yaml.safe_load((ROOT/'outputs/abl2000_base/config.yaml').read_text(encoding='utf8'))
    data = arrays(cfg)
    x, _, valid, _, available = data[:5]
    usable = np.flatnonzero(((valid & available).sum(1) >= 40) & ((data[12] & available).sum(1) >= 40))
    train = usable[(usable >= cfg['lookback']) & (usable < cfg['train_end']-2)]
    val = usable[(usable >= cfg['train_end']) & (usable < cfg['valid_end']-2)]
    test = usable[usable >= cfg['valid_end']]
    indices = np.r_[train, val, test]
    with np.load(CACHE/'features.npz') as saved:
        offset = cfg['lookback']
        assert np.array_equal(saved['dates'], data[6][offset:].astype('datetime64[D]'))
        assert np.array_equal(saved['symbols'], data[7])
        old_score = saved['score']
        old_embedding = saved['z'][indices-offset]
    report = dict(seed=42, device=device, pretraining_steps=STEPS, train_weeks=len(train), val_weeks=len(val),
                  test_weeks=len(test), arms={})
    curves = []
    for split, ix in [('val', val), ('test', test)]:
        curve, stat = eval_score(old_score[ix-offset], data, ix)
        curves.append(curve.assign(split=split, arm='baseline_score'))
        report['arms'].setdefault('baseline_score', {})[split] = stat
    for arm in ('raw_last_row', 'random', 'masked_reconstruction', 'masked_contrast', 'supervised_frozen'):
        if arm == 'raw_last_row':
            features, losses = x[indices], []
        elif arm == 'supervised_frozen':
            features, losses = old_embedding, []
        else:
            encoder, losses = pretrain(cfg, data, arm, device)
            features = embed(encoder, data, indices, cfg['lookback'], device)
            del encoder
        val_curve, test_curve, stat, probe = fit_probe(features, data, train, val, test)
        del features
        if losses:
            stat['ssl_loss_first128'] = float(np.mean(losses[:128]))
            stat['ssl_loss_last128'] = float(np.mean(losses[-128:]))
        report['arms'][arm] = stat
        torch.save(probe, OUT/f'{arm}_probe.pt')
        print(arm, stat['ridge'], 'val Sharpe', round(stat['val']['sharpe'], 3),
              'test Sharpe', round(stat['test']['sharpe'], 3), flush=True)
        curves.extend([val_curve.assign(split='val', arm=arm), test_curve.assign(split='test', arm=arm)])
    pd.concat(curves, ignore_index=True).to_csv(OUT/'weekly.csv', index=False)
    write_json(OUT/'report.json', report)


if __name__ == '__main__':
    main()
