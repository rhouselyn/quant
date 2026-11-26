"""Raw-unit probability fusion and diagnostics; no cross-sectional z transform."""
import math

import numpy as np
import pandas as pd
import torch

from .financial_return import CONTRIBUTIONS, MIXTURE, NORMAL, VERSION

KEY = ['date', 'symbol']
COMPONENTS = ['component_mu', 'component_std', 'component_weight', 'component_member']


def validate_predictions(frame, cfg=None):
    required = {'mu_log', 'scale_log', 'score', 'available', 'effective_group',
                'distribution_family', 'distribution_version'}
    if not required.issubset(frame):
        raise ValueError('missing financial probability columns')
    if frame.empty or frame.distribution_version.ne(VERSION).any():
        raise ValueError('invalid financial distribution version')
    families = set(frame.distribution_family)
    if len(families) != 1 or not families.issubset({NORMAL, MIXTURE}):
        raise ValueError('inconsistent probability families')
    if cfg is not None and families != {cfg.get('distribution_family', MIXTURE)}:
        raise ValueError('probability family differs from configuration')
    if not pd.api.types.is_bool_dtype(frame.available) or frame.available.isna().any():
        raise ValueError('available must be explicit boolean')
    keep = frame.available.to_numpy()
    numeric = frame[['mu_log', 'scale_log', 'score']].to_numpy(dtype=float)
    semantics = set(frame.score_semantics) if 'score_semantics' in frame else {'conditional_mean_log_return'}
    if semantics not in ({'conditional_mean_log_return'}, {'residual_decision_log_scale'}):
        raise ValueError('invalid financial score semantics')
    if cfg is not None and (('residual_decision_log_scale' in semantics) != bool(cfg.get('decision_residual_head', False))):
        raise ValueError('financial score semantics differs from configuration')
    if (not np.isfinite(numeric[keep]).all() or not np.isnan(numeric[~keep]).all()
            or (frame.loc[keep, 'scale_log'] <= 0).any()
            or (semantics == {'conditional_mean_log_return'} and not np.array_equal(frame.loc[keep, 'mu_log'], frame.loc[keep, 'score']))):
        raise ValueError('invalid financial units, scale or candidate mask')
    present = [k for k in CONTRIBUTIONS if k in frame]
    if cfg is not None and cfg.get('mean_variant', 'decomposed_state') == 'flat_state':
        if present:
            raise ValueError('flat_state has no identifiable contributions')
    elif cfg is not None and len(present) != 3:
        raise ValueError('missing decomposed contributions')
    if present and (len(present) != 3 or not np.isfinite(frame.loc[keep, present]).all().all()
                    or not np.allclose(frame.loc[keep, present].sum(axis=1), frame.loc[keep, 'mu_log'],
                                       rtol=1e-5, atol=1e-8)):
        raise ValueError('financial contributions do not reconstruct mean')


def _aggregate(frames):
    indexed = [f.set_index(KEY).sort_index() for f in frames]
    first = indexed[0]
    if not first.index.is_unique:
        raise ValueError('duplicate probability keys')
    for item in indexed[1:]:
        if (not item.index.is_unique or not item.index.equals(first.index)
                or not item.available.equals(first.available)):
            raise ValueError('probability members have different candidates')
    result = first[['available']].copy()
    result['score'] = np.mean([f.score.to_numpy() for f in indexed], axis=0)
    result['mu_log'] = np.mean([f.mu_log.to_numpy() for f in indexed], axis=0)
    for key in COMPONENTS:
        values = []
        for rows in zip(*(f[key] for f in indexed)):
            joined = [x for row in rows for x in row]
            values.append([x / len(indexed) for x in joined] if key == 'component_weight' else joined)
        result[key] = values
    for key in CONTRIBUTIONS:
        if all(key in f for f in indexed):
            result[key] = np.mean([f[key].to_numpy() for f in indexed], axis=0)
    result['variance_log'] = [float(np.dot(w, np.square(s) + np.square(np.asarray(m) - mean)))
                              if len(w) else np.nan for m,s,w,mean in zip(
                                  result.component_mu,result.component_std,result.component_weight,result.mu_log)]
    result['distribution_version'] = VERSION
    return result.reset_index()


def fuse_probability_epochs(frame, epochs, member='model'):
    selected = frame.loc[frame.epoch.isin(epochs)].copy()
    validate_predictions(selected)
    if set(selected.epoch) != set(epochs) or len(set(epochs)) != len(epochs):
        raise ValueError('missing or duplicate probability epochs')
    frames = []
    for epoch in epochs:
        rows = selected.loc[selected.epoch.eq(epoch)].copy()
        mixture = rows.distribution_family.iloc[0] == MIXTURE
        multiplier, weight = ([1., 3.], [.9, .1]) if mixture else ([math.sqrt(1.8)], [1.])
        rows['component_mu'] = [[float(mu)] * len(weight) if keep else []
                                for mu,keep in zip(rows.mu_log, rows.available)]
        rows['component_std'] = [[float(s) * a for a in multiplier] if keep else []
                                 for s,keep in zip(rows.scale_log, rows.available)]
        rows['component_weight'] = [weight.copy() if keep else [] for keep in rows.available]
        rows['component_member'] = [[f'{member}:epoch_{epoch}:scale_{k}' for k in range(len(weight))]
                                    if keep else [] for keep in rows.available]
        frames.append(rows)
    return _aggregate(frames)


def fuse_probability_seeds(frames):
    if not frames or not all(set(COMPONENTS).issubset(f) for f in frames):
        raise ValueError('cannot mix probability and legacy score members')
    return _aggregate(frames)


def probability_diagnostics(fused, labels):
    """Per-observation log-density, PIT and intervals, then equal-date summaries.

    labels contains date/symbol/realized_return in log units and has already
    passed the evaluator's label maturity boundary. It never selects candidates.
    """
    joined = fused.merge(labels[KEY + ['realized_return']], on=KEY, how='left', validate='one_to_one')
    selected = joined.loc[joined.available & np.isfinite(joined.realized_return)].copy()
    if selected.empty:
        return selected, pd.DataFrame()
    mu = torch.tensor(np.stack(selected.component_mu), dtype=torch.float64)
    std = torch.tensor(np.stack(selected.component_std), dtype=torch.float64)
    weights = torch.tensor(np.stack(selected.component_weight), dtype=torch.float64)
    y = torch.tensor(selected.realized_return.to_numpy(), dtype=torch.float64)
    if not ((std > 0).all() and torch.isfinite(mu).all() and torch.isfinite(std).all()
            and (weights > 0).all() and torch.allclose(weights.sum(1), torch.ones_like(y))):
        raise ValueError('invalid fused Gaussian components')
    def cdf(x):
        return (weights * (.5 + .5 * torch.erf((x[:,None] - mu) / (math.sqrt(2) * std)))).sum(1)
    density = torch.logsumexp(weights.log() - std.log() - .5 * math.log(2 * math.pi)
                              - .5 * ((y[:,None] - mu) / std).square(), dim=1)
    selected['nll'] = -density.numpy()
    selected['pit'] = cdf(y).numpy()
    selected['squared_error'] = (selected.realized_return - selected.mu_log) ** 2
    selected['mean_error'] = selected.mu_log - selected.realized_return
    for coverage in (50, 90):
        bounds = []
        for prob in ((1-coverage/100)/2, (1+coverage/100)/2):
            lo, hi = (mu - 12 * std).min(1).values, (mu + 12 * std).max(1).values
            for _ in range(60):
                mid = (lo+hi)/2
                below = cdf(mid) < prob
                lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
            bounds.append(((lo+hi)/2).numpy())
        selected[f'lower{coverage}'], selected[f'upper{coverage}'] = bounds
        selected[f'coverage{coverage}'] = (y.numpy() >= bounds[0]) & (y.numpy() <= bounds[1])
        selected[f'width{coverage}'] = bounds[1] - bounds[0]
    expected_simple = torch.expm1(torch.logsumexp(weights.log()+mu+.5*std.square(), dim=1))
    if not torch.isfinite(expected_simple).all():
        raise FloatingPointError('simple-return moment overflow; inspect predicted scales')
    selected['expected_simple_return'] = expected_simple.numpy()
    keys = ['nll','squared_error','mean_error','pit','coverage50','width50','coverage90','width90']
    daily = selected.groupby('date')[keys].mean()
    daily['rank_ic'] = selected.groupby('date').apply(
        lambda f: f.mu_log.corr(f.realized_return, method='spearman') if len(f)>2 else np.nan)
    daily['count'] = selected.groupby('date').size()
    # Ties stay together; the risk grouping is diagnostic only, after scoring.
    selected['risk_bucket'] = selected.groupby('date').variance_log.transform(
        lambda s: np.minimum(2, np.floor(s.rank(method='average', pct=True) * 3)).astype(int))
    return selected, daily.reset_index()
