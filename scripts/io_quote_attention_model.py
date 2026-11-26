"""Encode each day's IO contracts and the trailing twenty trading sessions."""

import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from run_io_native import mask_normalize, masked, scaled_target

QUOTE_FIELDS = ("open", "high", "low", "close", "settlement", "prev_settlement")
FEATURE_NAMES = ("days_to_expiry", "log_strike_spot", "call_put", *QUOTE_FIELDS,
                 "log_volume", "log_open_interest", "delta")


def quote_panel(chain, spot, weeks):
    chain = chain.sort_values(["trade_date", "expiry", "strike", "call_put"])
    if chain.duplicated(["trade_date", "symbol"]).any():
        raise ValueError("duplicate contract token")
    dates = pd.DatetimeIndex(chain.trade_date.unique())
    day_ids = dates.get_indexer(chain.trade_date)
    position = chain.groupby("trade_date").cumcount().to_numpy()
    underlying = chain.trade_date.map(spot).to_numpy()
    if not (np.isfinite(underlying) & (underlying > 0)).all():
        raise ValueError("missing or invalid spot for contract day")
    tenor = (chain.expiry - chain.trade_date).dt.days.to_numpy()
    if (tenor < 0).any() or not chain.call_put.isin(["C", "P"]).all():
        raise ValueError("invalid contract identity")
    fields = [(tenor / 90), np.log(chain.strike / underlying), chain.call_put.map({"C": 1., "P": -1.}),
              *(chain[k] / underlying for k in QUOTE_FIELDS), np.log1p(chain.volume_contracts),
              np.log1p(chain.open_interest), chain.delta]
    quotes = np.full((len(dates), int(position.max()) + 1, len(fields)), np.nan, dtype=np.float32)
    available = np.zeros(quotes.shape[:2], dtype=bool)
    quotes[day_ids, position] = np.column_stack(fields)
    available[day_ids, position] = True
    ends = dates.get_indexer(weeks.date)
    if (ends < 0).any() or available.sum() != len(chain):
        raise ValueError("incomplete weekly or daily quote identity")
    return quotes, available, ends[:, None] - np.arange(19, -1, -1)


class QuoteAttention(nn.Module):
    def __init__(self, token_width, context_width, candidate_width):
        super().__init__()
        width = 32
        self.quote = nn.Sequential(nn.Linear(token_width, width), nn.GELU())
        self.query = nn.Parameter(torch.randn(4, width) / width ** .5)
        self.day_attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.day_projection = nn.Sequential(nn.Linear(4 * width, width), nn.LayerNorm(width))
        self.position = nn.Parameter(torch.randn(20, width) * .02)
        self.temporal = nn.TransformerEncoderLayer(width, 4, 64, dropout=0., batch_first=True, norm_first=True)
        self.context = nn.Sequential(nn.Linear(width + context_width, width), nn.Tanh())
        self.iv = nn.Linear(width, 20)
        self.direction = nn.Linear(width, 3)
        self.candidate = nn.Linear(width + candidate_width, width)
        self.candidate_attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.pnl = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, quotes, available, windows, context, candidates):
        tokens = self.quote(quotes)
        queries = self.query.expand(len(tokens), -1, -1)
        pooled = self.day_attention(queries, tokens, tokens, key_padding_mask=~available, need_weights=False)[0]
        days = self.day_projection(pooled.flatten(1))
        day_path = days[windows.clamp(min=0)] + self.position
        market = self.temporal(day_path, src_key_padding_mask=windows.lt(0))[:, -1]
        market = self.context(torch.cat([market, context], dim=-1))
        direction = self.direction(market)
        q = torch.stack([direction[:, 1] - F.softplus(direction[:, 0]), direction[:, 1],
                         direction[:, 1] + F.softplus(direction[:, 2])], dim=-1)
        candidate = self.candidate(torch.cat([market[:, None].expand(-1, candidates.shape[1], -1),
                                              candidates], dim=-1))
        today = windows[:, -1]
        contract = self.candidate_attention(candidate, tokens[today], tokens[today],
                                            key_padding_mask=~available[today], need_weights=False)[0]
        pnl = self.pnl(torch.cat([candidate, contract], dim=-1)).squeeze(-1)
        return q, self.iv(market), pnl


def fit(quotes, available, windows, x, y, train, dest, label, log):
    torch.manual_seed(42)
    device = torch.device("cuda")
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    train_days = np.unique(windows[train])
    train_days = train_days[train_days >= 0]
    quote_train = np.zeros(len(quotes), dtype=bool)
    quote_train[train_days] = True
    normalized = [mask_normalize(v, rows) for v, rows in
                  [(quotes, quote_train), (x[0], train), (x[1], train)]]
    panel = torch.as_tensor(normalized[0][0], dtype=torch.float32, device=device)
    mask = torch.as_tensor(available, device=device)
    context, candidates = [torch.as_tensor(values, dtype=torch.float32, device=device)
                           for values, _ in normalized[1:]]
    ys = [scaled_target(v, train, common=i == 2) for i, v in enumerate(y)]
    targets = [torch.as_tensor(val[train], dtype=torch.float32, device=device) for val, _ in ys]
    known = [target.isfinite() for target in targets]
    targets = [target.nan_to_num() for target in targets]
    model = QuoteAttention(panel.shape[-1], context.shape[-1], candidates.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.02, fused=True)
    levels = torch.tensor([.1, .5, .9], device=device)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32

    def inputs(rows, date_ids):
        indices = windows[rows]
        positions = np.searchsorted(date_ids, indices)
        positions[indices < 0] = -1
        return panel[date_ids], mask[date_ids], torch.as_tensor(positions, device=device), context[rows], candidates[rows]

    train_x = inputs(np.flatnonzero(train), train_days)
    log(dict(event="start", fit=label, device=str(device), gpu=torch.cuda.get_device_name(),
             training_weeks=int(train.sum()), training_sessions=len(train_days),
             training_tokens=int(available[train_days].sum()), dtype=str(dtype),
             parameters=sum(p.numel() for p in model.parameters())))
    for step in range(1, 161):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            prediction = model(*train_x)
        q, iv, pnl = [v.float() for v in prediction]
        e = targets[0] - q
        parts = [torch.maximum(levels * e, (levels - 1) * e).mean(-1, keepdim=True),
                 F.smooth_l1_loss(iv, targets[1], reduction="none"),
                 F.smooth_l1_loss(pnl, targets[2], reduction="none")]
        loss = torch.stack([masked(v, m) for v, m in zip(parts, known)]).mean()
        loss.backward()
        if step in (1, 40, 80, 120, 160):
            grad = model.quote[0].weight.grad.norm().item()
            if not np.isfinite(grad) or not np.isfinite(loss.item()) or grad <= 0:
                raise ValueError(f"invalid CUDA quote gradient: {label} step {step}")
            log(dict(event="step", fit=label, step=step, loss=loss.item(), quote_grad=grad,
                     allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                     seconds=round(time.perf_counter() - started, 2)))
        optimizer.step()
    model.eval()
    pred_days = np.unique(windows[dest])
    pred_days = pred_days[pred_days >= 0]
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        raw = model(*inputs(dest, pred_days))
    predictions = tuple(v.float().cpu().numpy() * unit + loc for v, (_, (loc, unit)) in zip(raw, ys))
    if not all(np.isfinite(v).all() for v in predictions) or (np.diff(predictions[0], axis=1) < 0).any():
        raise ValueError("invalid CUDA predictions")
    log(dict(event="complete", fit=label, seconds=round(time.perf_counter() - started, 2),
             allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1)))
    state = dict(state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                 features=[st for _, st in normalized], targets=[st for _, st in ys], device="cuda")
    return predictions, state
