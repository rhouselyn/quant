"""Two-state, float64 arithmetic for the registered AllocFlow experiment.

Settlement matches rank_risk_parent.replay, including flat missing returns and
its exit-close proxy. This is not a share ledger with pending exit orders.
Decision marks never consume settlement returns or next-entry prices. All stock
inputs share an aligned final symbol dimension; preceding dimensions are batches.
Exposure magnitudes are positive on both sides: short liabilities drift with
the asset price, exactly as in the parent weekly ledger. Fees are in basis points.
"""
import numpy as np
import torch


def _side(side):
    if side not in (-1, 1):
        raise ValueError("side must be +1 or -1")


def _torch_arrays(reference, *values):
    device = reference.device if isinstance(reference, torch.Tensor) else None
    return [torch.as_tensor(v, dtype=torch.float64, device=device) for v in values]


def _numpy_weights(*weights):
    if any(not np.isfinite(w).all() or (w < 0).any() for w in weights):
        raise ValueError("exposure magnitudes must be finite and nonnegative")


def _torch_weights(*weights):
    if any(not torch.isfinite(w).all() or (w < 0).any() for w in weights):
        raise ValueError("exposure magnitudes must be finite and nonnegative")


def settle_numpy(previous, desired, asset_returns, fill, side, fee, borrow_ann, days):
    """Settle one interval; previous is the prior settlement's drifted exposure.

    Removed names must remain in the union dimension with desired=0. Rejected
    entries have held=0, and prior exposure still contributes exit turnover.
    A nonpositive net denominator is returned for the caller's bankruptcy gate.
    """
    _side(side)
    previous, desired, returns, fill = np.broadcast_arrays(
        np.asarray(previous, dtype=np.float64), np.asarray(desired, dtype=np.float64),
        np.asarray(asset_returns, dtype=np.float64), np.asarray(fill, dtype=bool))
    _numpy_weights(previous, desired)
    held = np.where(fill, desired, 0.)
    if (held.sum(-1) > 1 + 1e-12).any():
        raise ValueError("filled gross exceeds capital")
    returns = np.where(np.isfinite(returns), returns, 0.)
    turnover = np.abs(held - previous).sum(-1)
    gross = side * (held * returns).sum(-1)
    trading = turnover * np.asarray(fee) / 10000
    borrow = held.sum(-1) * np.asarray(borrow_ann) * np.asarray(days) / 365 if side < 0 else np.zeros_like(gross)
    net = gross - trading - borrow
    with np.errstate(divide="ignore", invalid="ignore"):
        following = held * (1 + returns) / np.expand_dims(1 + net, -1)
    return dict(net=net, gross_ret=gross, turnover=turnover, trading_cost=trading,
                borrow_cost=borrow, held=held, next_previous=following)


def settle_torch(previous, desired, asset_returns, fill, side, fee, borrow_ann, days):
    """Differentiable counterpart of settle_numpy, with fixed execution masks."""
    _side(side)
    previous, desired, returns = _torch_arrays(desired, previous, desired, asset_returns)
    fill = torch.as_tensor(fill, dtype=torch.bool, device=desired.device)
    previous, desired, returns, fill = torch.broadcast_tensors(previous, desired, returns, fill)
    _torch_weights(previous, desired)
    held = torch.where(fill, desired, 0.)
    if (held.sum(-1) > 1 + 1e-12).any():
        raise ValueError("filled gross exceeds capital")
    returns = torch.where(torch.isfinite(returns), returns, 0.)
    fee, borrow_ann, days = _torch_arrays(desired, fee, borrow_ann, days)
    turnover = (held - previous).abs().sum(-1)
    gross = side * (held * returns).sum(-1)
    trading = turnover * fee / 10000
    borrow = held.sum(-1) * borrow_ann * days / 365 if side < 0 else torch.zeros_like(gross)
    net = gross - trading - borrow
    following = held * (1 + returns) / (1 + net).unsqueeze(-1)
    return dict(net=net, gross_ret=gross, turnover=turnover, trading_cost=trading,
                borrow_cost=borrow, held=held, next_previous=following)


def decision_mark_numpy(entry_weights, mark_returns, trading_cost, side, borrow_ann, elapsed_days):
    """Mark the open interval in entry-NAV units, using only observed returns.

    netnav is current NAV / entry NAV. cash is unused strategy capital; the
    separate cash_balance includes short-sale proceeds and is not buying power.
    Unlike settlement, missing held-position marks fail the data gate.
    """
    _side(side)
    weights, returns = np.broadcast_arrays(np.asarray(entry_weights, dtype=np.float64),
                                           np.asarray(mark_returns, dtype=np.float64))
    _numpy_weights(weights)
    if ((weights > 0) & ~np.isfinite(returns)).any():
        raise ValueError("missing decision-time mark for held position")
    if (np.asarray(elapsed_days) < 0).any():
        raise ValueError("negative elapsed days")
    returns = np.where(np.isfinite(returns), returns, 0.)
    total = weights.sum(-1)
    borrow = total * np.asarray(borrow_ann) * np.asarray(elapsed_days) / 365 if side < 0 else np.zeros_like(total)
    nav = 1 + side * (weights * returns).sum(-1) - trading_cost - borrow
    if not np.isfinite(nav).all() or (nav <= 0).any():
        raise ValueError("nonpositive or nonfinite decision NAV")
    marked = weights * (1 + returns) / np.expand_dims(nav, -1)
    return dict(marked_weights=marked, netnav=nav, borrow_cost=borrow,
                cash=1 - marked.sum(-1),
                cash_balance=(1 - side * total - trading_cost - borrow) / nav)


def decision_mark_torch(entry_weights, mark_returns, trading_cost, side, borrow_ann, elapsed_days):
    """Differentiable decision mark; inputs exclude all full-interval labels."""
    _side(side)
    weights, returns = _torch_arrays(entry_weights, entry_weights, mark_returns)
    weights, returns = torch.broadcast_tensors(weights, returns)
    _torch_weights(weights)
    if ((weights > 0) & ~torch.isfinite(returns)).any():
        raise ValueError("missing decision-time mark for held position")
    trading_cost, borrow_ann, elapsed_days = _torch_arrays(weights, trading_cost, borrow_ann, elapsed_days)
    if (elapsed_days < 0).any():
        raise ValueError("negative elapsed days")
    returns = torch.where(torch.isfinite(returns), returns, 0.)
    total = weights.sum(-1)
    borrow = total * borrow_ann * elapsed_days / 365 if side < 0 else torch.zeros_like(total)
    nav = 1 + side * (weights * returns).sum(-1) - trading_cost - borrow
    if not torch.isfinite(nav).all() or (nav <= 0).any():
        raise ValueError("nonpositive or nonfinite decision NAV")
    marked = weights * (1 + returns) / nav.unsqueeze(-1)
    return dict(marked_weights=marked, netnav=nav, borrow_cost=borrow,
                cash=1 - marked.sum(-1),
                cash_balance=(1 - side * total - trading_cost - borrow) / nav)


def sixweek_reward_numpy(rets, teacher_rets):
    rets, teacher = np.broadcast_arrays(np.asarray(rets, dtype=np.float64),
                                        np.asarray(teacher_rets, dtype=np.float64))
    if rets.shape[-1] != 6:
        raise ValueError("reward requires exactly six weeks")
    if not np.isfinite(teacher).all() or (teacher <= -1).any():
        raise ValueError("invalid teacher path")
    invalid = (~np.isfinite(rets) | (rets <= -1)).any(-1)
    safe = np.where(np.expand_dims(invalid, -1), 0., rets)
    delta = 100 * (np.log1p(safe) - np.log1p(teacher))
    losses = np.maximum(-delta, 0.)
    reward = delta.mean(-1) - .4 * np.sort(losses, axis=-1)[..., -2:].mean(-1)
    return np.where(invalid, -100., reward)


def sixweek_reward_torch(rets, teacher_rets):
    rets, teacher = _torch_arrays(rets, rets, teacher_rets)
    rets, teacher = torch.broadcast_tensors(rets, teacher)
    if rets.shape[-1] != 6:
        raise ValueError("reward requires exactly six weeks")
    if not torch.isfinite(teacher).all() or (teacher <= -1).any():
        raise ValueError("invalid teacher path")
    invalid = (~torch.isfinite(rets) | (rets <= -1)).any(-1)
    safe = torch.where(invalid.unsqueeze(-1), 0., rets)
    delta = 100 * (torch.log1p(safe) - torch.log1p(teacher))
    reward = delta.mean(-1) - .4 * (-delta).clamp_min(0).topk(2, dim=-1).values.mean(-1)
    return torch.where(invalid, -100., reward)
