"""State-conditioned, identifiable log-return means and a shared-location density.

The legacy ranker remains the default. This module owns financial units and
probability semantics; a scale is never treated as a ranking score.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .model import AttentionEncoder

MODEL_TYPE = 'financial_return_v1'
MIXTURE = 'shared_location_scale_mixture_log'
NORMAL = 'normal_log'
VERSION = 'shared_location_v1'
CONTRIBUTIONS = ('market_log', 'industry_log', 'alpha_log')
CS_DIAGNOSTICS = ('cs_within_log', 'cs_industry_log')
POOL_DIAGNOSTICS = ('industry_pool_weight',)
PROBABILITY_COLUMNS = ('mu_log', 'scale_log', 'effective_group', 'available',
                       'distribution_family', 'distribution_version', 'score_semantics',
                       *CONTRIBUTIONS, *CS_DIAGNOSTICS, *POOL_DIAGNOSTICS)


def is_financial(cfg):
    return cfg.get('model_type') in (MODEL_TYPE, 'financial_return_v2_cs')


def validate_config(cfg):
    if cfg.get('model_type') != 'financial_return_v2_cs' and (
        cfg.get('stock_norm_variant', 'layernorm') != 'layernorm'
        or cfg.get('financial_cs_mapping', 'none') != 'none'
        or cfg.get('financial_industry_pooling', 'mean') != 'mean'
    ):
        raise ValueError('DyT/CS/industry pooling options require financial_return_v2_cs')
    if cfg.get('financial_industry_pooling', 'mean') not in ('mean', 'bounded_attention'):
        raise ValueError('unsupported financial_industry_pooling')
    history = cfg.get('market_history')
    frozen_gru = cfg.get('market_history_checkpoint')
    if history not in (None, 'summary', 'gru', 'adaln') or (
        frozen_gru and history not in ('gru', 'adaln')
    ) or (history == 'adaln' and not frozen_gru):
        raise ValueError('invalid M6 history configuration')
    tail_weight = cfg.get('decision_tail_weight', 0.)
    if not isinstance(tail_weight, (int, float)) or not math.isfinite(tail_weight) or tail_weight < 0:
        raise ValueError('invalid decision_tail_weight')
    if tail_weight and not cfg.get('decision_residual_head', False):
        raise ValueError('decision tail loss requires residual head')
    if cfg.get('time_half_life_years') is not None or cfg.get('price_volume_quality', 'off') != 'off':
        raise ValueError('financial_return_v1 does not combine the separate D3/D4 data trials')
    if cfg.get('distribution_family', MIXTURE) not in (MIXTURE, NORMAL):
        raise ValueError('unsupported financial distribution_family')
    if cfg.get('mean_variant', 'decomposed_state') not in (
            'flat_state', 'decomposed_no_mean_state', 'decomposed_state'):
        raise ValueError('unsupported financial mean_variant')
    if cfg.get('temporal_encoder', 'attn') != 'attn' or cfg.get('market_features', 6) != 6:
        raise ValueError('financial_return_v1 requires Attention and M6')
    incompatible = ('score_weight', 'rankic_weight', 'temporal_weight', 'industry_exposure_weight',
                    'industry_head_weight', 'turnover_control_weight', 'nextweek_head_weight',
                    'week2_aux_weight', 'cutoff_pairwise_weight', 'next_latent_width',
                    'conditional_score', 'cross_summary', 'conditional_bias', 'adaptive_norm',
                    'market_film', 'daily_path', 'industry_ids_path', 'industry_relative_names',
                    'cell_balanced_weight', 'industry_balanced_weight', 'tail_within_industry',
                    'train_tradable_mask', 'continuous_tail_weighting', 'score_smoothing',
                    'pretrained_temporal', 'research_stage', 'freeze_input_after_epoch',
                    'augmentation', 'temporal_block', 'weekly_residual_width', 'weekly_dw_kernel',
                    'attn_swiglu_width', 'anchor_query_from', 'cross_stock_layers',
                    'score_residual_width', 'block_rank_weight', 'group_weight', 'next_latent_lambda', 'fox_forget', 'differential_attention')
    active = [k for k in incompatible if cfg.get(k)]
    if active:
        raise ValueError(f'financial_return_v1 incompatible options: {active}')
    if cfg.get('loss', 'date_mean_nll') not in ('date_mean_nll', 'faithful_mean_nll'):
        raise ValueError('unsupported financial loss')
    weight = cfg.get('within_group_pair_weight', 0.)
    projection_weight = cfg.get('industry_projection_weight', 0.)
    if not isinstance(projection_weight, (int, float)) or not math.isfinite(projection_weight) or projection_weight < 0:
        raise ValueError('invalid industry_projection_weight')
    if projection_weight and (cfg.get('loss') != 'faithful_mean_nll' or cfg.get('mean_variant') == 'flat_state'):
        raise ValueError('industry projection requires faithful decomposed means')
    gap_weighted = cfg.get('within_group_pair_gap_weighted', False)
    if not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
        raise ValueError('invalid within_group_pair_weight')
    if not isinstance(gap_weighted, bool) or (gap_weighted and not weight):
        raise ValueError('gap weighting requires an active within-group pair loss')
    if weight and (cfg.get('loss') != 'faithful_mean_nll' or cfg.get('mean_variant', 'decomposed_state') == 'flat_state'):
        raise ValueError('within-group ranking requires faithful decomposed means')
    for key, value in dict(state_rank=4, state_hidden=8, mean_hidden=16, small_group_min=5).items():
        if cfg.get(key, value) != value:
            raise ValueError(f'financial_return_v1 fixes {key}={value}')


def training_anchors(cfg, valid_y, available):
    reserve = max(cfg['temporal_horizon'], cfg.get('common_training_horizon', cfg['temporal_horizon']))
    start = max(cfg['lookback'], cfg.get('min_train_anchor', 0))
    return np.array([t for t in range(start, cfg['train_end'] - reserve)
                     if (valid_y[t] & available[t]).sum() >= 10], dtype=np.int64)


def financial_statistics(cfg, y, valid_y, available, dates):
    frozen = cfg.get('frozen_preprocessing')
    if frozen is not None:
        stats = frozen.get('financial_return')
        if not isinstance(stats, dict):
            raise ValueError('missing frozen financial_return statistics / s_ref')
    else:
        if cfg.get('scores_only'):
            raise ValueError('financial scores_only requires frozen preprocessing')
        ts = training_anchors(cfg, valid_y, available)
        if not len(ts):
            raise ValueError('no mature financial training anchors')
        keep = valid_y[ts] & available[ts]
        samples = [y[t, mask].astype(np.float64) for t, mask in zip(ts, keep)]
        if any(not np.isfinite(v).all() for v in samples):
            raise ValueError('nonfinite valid financial label')
        mad = [1.4826 * np.median(np.abs(v - np.median(v))) for v in samples if len(v) >= 3]
        def digest(a):
            return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
        stats = dict(version=VERSION, target='log_scheduled_open_open',
                     s_ref=float(max(1e-4, np.median(mad))),
                     mean_init=float(np.mean([v.mean() for v in samples])),
                     train_dates=[str(pd.Timestamp(dates[t]).date()) for t in ts],
                     train_dates_sha256=digest(ts), label_mask_sha256=digest(keep),
                     labels_sha256=digest(np.where(keep, y[ts], 0)))
    if (stats.get('version') != VERSION or stats.get('target') != 'log_scheduled_open_open'
            or not np.isfinite(stats.get('s_ref', np.nan)) or stats['s_ref'] < 1e-4
            or not np.isfinite(stats.get('mean_init', np.nan))
            or not all(stats.get(k) for k in ('train_dates', 'train_dates_sha256',
                                              'label_mask_sha256', 'labels_sha256'))):
        raise ValueError('invalid frozen financial_return statistics')
    return dict(stats)


def distribution_metadata(cfg, preprocessing):
    return dict(model_type=MODEL_TYPE, distribution_family=cfg.get('distribution_family', MIXTURE),
                distribution_version=VERSION, mean_variant=cfg.get('mean_variant', 'decomposed_state'),
                score_semantics=('residual_decision_log_scale' if cfg.get('decision_residual_head') else 'conditional_mean_log_return'), scale_semantics='base_scale_log',
                mixture_weights=[.9, .1], mixture_scale_multipliers=[1., 3.],
                normal_scale_multiplier=math.sqrt(1.8),
                s_ref=preprocessing['financial_return']['s_ref'], fusion='raw_mean_density_mixture')


def build_model(cfg, industry_ids, preprocessing=None):
    if is_financial(cfg):
        model = FinancialReturnModel(cfg, industry_ids, preprocessing)
        if cfg.get('temporal_ffn_activation', 'gelu') == 'squared_relu':
            from .cross_section import SquaredReLU
            for block in model.encoder.blocks:
                block.ffn[1] = SquaredReLU()
        if cfg.get('model_type') == 'financial_return_v2_cs':
            from .cross_section import configure
            model = configure(model, cfg)
        return model
    if cfg.get('model_type', 'hierarchical_market') != 'hierarchical_market':
        raise ValueError(f'unsupported model_type: {cfg["model_type"]}')
    from .hierarchy import HierarchicalRanker
    return HierarchicalRanker(cfg, industry_ids)


class FinancialReturnModel(nn.Module):
    def __init__(self, cfg, industry_ids, preprocessing):
        super().__init__()
        validate_config(cfg)
        if not isinstance(preprocessing, dict):
            raise ValueError('financial model requires frozen preprocessing')
        stats = financial_statistics(dict(cfg, frozen_preprocessing=preprocessing), None, None, None, None)
        self.variant = cfg.get('mean_variant', 'decomposed_state')
        self.family = cfg.get('distribution_family', MIXTURE)
        self.faithful = cfg.get('loss', 'date_mean_nll') == 'faithful_mean_nll'
        self.unknown = cfg.get('unknown_industry_id', -1)
        ids = torch.as_tensor(np.asarray(industry_ids).copy(), dtype=torch.long)
        if ids.ndim != 1 or not len(ids) or bool((ids < -1).any()):
            raise ValueError('invalid static industry ids')
        self.register_buffer('industry_ids', ids)
        self.register_buffer('s_ref', torch.tensor(stats['s_ref'], dtype=torch.float32))
        dim = cfg['embedding_dim']
        self.chunk_size = int(cfg.get('encoder_chunk_size', 512))
        if self.chunk_size < 1:
            raise ValueError('encoder_chunk_size must be positive')
        self.encoder = AttentionEncoder(cfg['n_features'], d_model=cfg['d_model'], embedding_dim=dim,
            n_layers=cfg['n_layers'], n_heads=cfg.get('temporal_heads', 4),
            ffn_mult=cfg.get('attn_ffn_mult', 3), dropout=cfg.get('dropout', .1),
            causal=cfg.get('temporal_causal', True),
            attention_sink_token=cfg.get('attention_sink_token', False))
        self.encoder.activation_checkpointing = cfg.get('activation_checkpointing', False)
        self.final_norm = nn.LayerNorm(dim)
        self.industry_pooling = cfg.get('financial_industry_pooling', 'mean')
        self.industry_pool_score = None
        if self.industry_pooling == 'bounded_attention':
            # A zero score gives uniform weights exactly.  The residual form in
            # _industry_pool preserves the existing mean-pool forward path at
            # initialisation while retaining gradients for this scorer.
            with torch.random.fork_rng(devices=[]):
                self.industry_pool_score = nn.Linear(dim, 1, bias=False)
            nn.init.zeros_(self.industry_pool_score.weight)
        self.decision_head = None
        if cfg.get('decision_residual_head', False):
            with torch.random.fork_rng(devices=[]):
                self.decision_head = nn.Linear(dim, 1, bias=False)
            nn.init.zeros_(self.decision_head.weight)
        if self.variant == 'flat_state':
            self.flat_head = nn.Sequential(nn.Linear(3 * dim, 16), nn.GELU(), nn.Linear(16, 1))
            heads = [self.flat_head[-1]]
        else:
            self.market_head = nn.Sequential(nn.Linear(dim, 16), nn.GELU(), nn.Linear(16, 1))
            self.industry_head = nn.Sequential(nn.Linear(2 * dim, 16), nn.GELU(), nn.Linear(16, 1, bias=False))
            self.alpha_head = nn.Linear(dim, 1, bias=False)
            heads = [self.market_head[-1], self.industry_head[-1], self.alpha_head]
        # Forking gives all arms the same state/risk initialisation despite different mean heads.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(cfg.get('seed', 42)) + 1701)
            self.state_head = nn.Sequential(nn.Linear(6, 8), nn.GELU(), nn.Linear(8, 4))
            self.state_projection = nn.Linear(dim, 4, bias=False)
            self.market_gain = nn.Parameter(torch.zeros(4))
            self.industry_gain = nn.Parameter(torch.zeros(4))
            self.alpha_gain = nn.Parameter(torch.zeros(4))
            self.scale_head = nn.Linear(dim + 6, 1)
            self.market_history = cfg.get('market_history')
            self.market_gru = None
            if self.market_history in ('gru', 'adaln'):
                self.market_gru = nn.GRU(6, 8, batch_first=True)
                if source := cfg.get('market_history_checkpoint'):
                    if not cfg.get('scores_only'):
                        checkpoint = Path(source)
                        metadata = checkpoint.parents[2]/'scores'/checkpoint.parent.name/'validation.json'
                        expected = json.loads(metadata.read_text(encoding='utf-8'))['checkpoint_sha256']['8']
                        if checkpoint.name != 'epoch_8.pt' or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected:
                            raise ValueError('frozen market encoder checkpoint changed')
                        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
                        self.market_gru.load_state_dict({
                            k.removeprefix('market_gru.'): v for k, v in state.items()
                            if k.startswith('market_gru.')
                        })
                    self.market_gru.requires_grad_(False)
            if self.market_history:
                width = 12 if self.market_history == 'summary' else 8
                out = 2 * cfg['d_model'] if self.market_history == 'adaln' else 4
                self.market_history_projection = nn.Linear(width, out, bias=False)
                nn.init.zeros_(self.market_history_projection.weight)
        for head in heads:
            nn.init.zeros_(head.weight)
            if head.bias is not None:
                nn.init.constant_(head.bias, stats['mean_init'] / stats['s_ref'])
        nn.init.zeros_(self.scale_head.weight)
        nn.init.constant_(self.scale_head.bias, math.log(math.expm1(.99)))
        if self.variant == 'decomposed_no_mean_state':
            for module in (self.state_head, self.state_projection):
                module.requires_grad_(False)
            for p in (self.market_gain, self.industry_gain, self.alpha_gain):
                p.requires_grad_(False)

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        for key in ('s_ref', 'industry_ids'):
            if key not in state_dict or not torch.equal(state_dict[key].cpu(), getattr(self, key).cpu()):
                raise ValueError(f'financial checkpoint {key} differs from frozen preprocessing')
        return super().load_state_dict(state_dict, strict=strict, **kwargs)

    def _industry_pool(self, values, inverse, count):
        groups = len(count)
        mean = values.new_zeros((groups, values.size(-1))).index_add(0, inverse, values)
        mean = mean / count[:, None].clamp_min(1)
        uniform = count[inverse].reciprocal()
        if self.industry_pool_score is None:
            return mean, uniform
        logits = self.industry_pool_score(values).squeeze(-1).tanh()
        weights = logits.new_zeros(logits.shape)
        for group in range(groups):
            positions = torch.where(inverse.eq(group))[0]
            weights = weights.index_copy(0, positions, logits[positions].softmax(0))
        residual = values.new_zeros(mean.shape).index_add(
            0, inverse, (weights - uniform)[:, None] * values)
        return mean + residual, weights

    def forward(self, windows, daily, market, available):
        if daily is not None:
            raise ValueError('financial_return_v1 has no daily branch')
        if windows.ndim != 4 or available.shape != windows.shape[:2] or available.dtype != torch.bool:
            raise ValueError('expected windows [B,N,L,F] and boolean available [B,N]')
        b, n = available.shape
        market_shape = (b, 8, 6) if self.market_history else (b, 6)
        if n != len(self.industry_ids) or market.shape != market_shape:
            raise ValueError('financial input identity/shape mismatch')
        if not torch.isfinite(market).all() or not torch.isfinite(windows[available]).all():
            raise ValueError('nonfinite market or available financial inputs')
        safe = windows.masked_fill(~available[..., None, None], 0)
        flat = safe.flatten(0, 1)
        adjustment = modulation = None
        if self.market_history:
            if self.market_gru is None:
                history = torch.cat((market.mean(1), market[:, -1] - market[:, 0]), dim=-1)
            else:
                history = self.market_gru(market)[1][0]
            adjustment = self.market_history_projection(history)
            market = market[:, -1]
            if self.market_history == 'adaln':
                modulation = adjustment.repeat_interleave(n, dim=0).split(self.chunk_size)
                adjustment = None
        encoded = torch.cat([self.encoder(chunk, normalize=False,
                                          modulation=None if modulation is None else modulation[i])
                             for i, chunk in enumerate(flat.split(self.chunk_size))])
        z = F.normalize(self.final_norm(encoded), dim=-1).reshape(b, n, -1)
        z = z.masked_fill(~available[..., None], 0)
        cs_delta = self.cs_refiner(z, available) if hasattr(self, 'cs_refiner') else None
        c = self.state_head(market)
        if adjustment is not None:
            c = c + adjustment
        q = self.state_projection(z)
        mean_state = self.variant != 'decomposed_no_mean_state'
        outputs = {k: [] for k in ('mu_log', 'scale_log', 'effective_group', *POOL_DIAGNOSTICS)}
        if self.variant != 'flat_state':
            outputs.update({k: [] for k in CONTRIBUTIONS})
            if cs_delta is not None:
                outputs.update({k: [] for k in CS_DIAGNOSTICS})
        for t in range(b):
            mask = available[t]
            ids = self.industry_ids
            unique, inverse, counts = torch.unique(ids[mask], return_inverse=True, return_counts=True)
            small = unique[(counts < 5) | unique.eq(self.unknown) | unique.lt(0)]
            other = int(ids.max().item()) + 1
            effective = torch.where(torch.isin(ids, small), other, ids)
            _, inv = torch.unique(effective[mask], return_inverse=True)
            count = torch.bincount(inv).to(z.dtype)
            groups = len(count)
            cg, pool_weight = self._industry_pool(z[t, mask], inv, count)
            cm = z[t, mask].sum(0) / mask.sum().clamp_min(1)
            qg = self.state_projection(cg)
            dm = (self.market_gain * c[t]).sum() if mean_state else c[t].sum() * 0
            dg = (qg * c[t] * self.industry_gain).sum(-1) if mean_state else qg.sum(-1) * 0
            da = (q[t, mask] * c[t] * self.alpha_gain).sum(-1) if mean_state else q[t, mask].sum(-1) * 0
            if self.variant == 'flat_state':
                mu = self.flat_head(torch.cat((z[t, mask], cg[inv], cm.expand(mask.sum(), -1)), -1)).squeeze(-1)
                mu = mu + dm + dg[inv] + da
            else:
                m = self.market_head(cm).squeeze(-1) + dm
                d = self.industry_head(torch.cat((cg, cm.expand(groups, -1)), -1)).squeeze(-1) + dg
                delta = d - (d * count).sum() / count.sum().clamp_min(1)
                a = self.alpha_head(z[t, mask]).squeeze(-1) + da
                if cs_delta is None or self.cs_industry_gain == 0:
                    if cs_delta is not None:
                        a = a + cs_delta[t, mask]
                    a_mean = a.new_zeros(groups).index_add(0, inv, a) / count.clamp_min(1)
                    alpha = a - a_mean[inv]
                else:
                    a_mean = a.new_zeros(groups).index_add(0, inv, a) / count.clamp_min(1)
                    alpha = a - a_mean[inv]
                if cs_delta is not None:
                    r = cs_delta[t, mask]
                    rg = r.new_zeros(groups).index_add(0, inv, r) / count.clamp_min(1)
                    within = r - rg[inv]
                    industry = rg - (rg * count).sum() / count.sum().clamp_min(1)
                    if self.cs_industry_gain != 0:
                        alpha = alpha + within
                        delta = delta + self.cs_industry_gain * industry
                    for key, value in zip(CS_DIAGNOSTICS, (within, industry[inv])):
                        outputs[key].append(z.new_full((n,), float('nan')).masked_scatter(mask, value * self.s_ref))
                mu = m + delta[inv] + alpha
                for key, value in zip(CONTRIBUTIONS, (m.expand_as(mu), delta[inv], alpha)):
                    outputs[key].append(z.new_full((n,), float('nan')).masked_scatter(mask, value * self.s_ref))
            risk_z = z[t, mask].detach() if self.faithful else z[t, mask]
            u = self.scale_head(torch.cat((risk_z, market[t].expand(mask.sum(), -1)), -1)).squeeze(-1)
            s = self.s_ref * (.01 + F.softplus(u))
            outputs['mu_log'].append(z.new_full((n,), float('nan')).masked_scatter(mask, mu * self.s_ref))
            outputs['scale_log'].append(z.new_full((n,), float('nan')).masked_scatter(mask, s))
            outputs['effective_group'].append(effective.masked_fill(~mask, -1))
            outputs['industry_pool_weight'].append(
                z.new_full((n,), float('nan')).masked_scatter(mask, pool_weight))
        result = {**{key: torch.stack(values) for key, values in outputs.items()}, 'available': available}
        if self.decision_head is not None:
            residual = self.decision_head(z).squeeze(-1).masked_fill(~available, float('nan'))
            result['decision_score'] = result['mu_log'].detach() + self.s_ref * residual
        if not (torch.isfinite(result['mu_log'][available]).all()
                and torch.isfinite(result['scale_log'][available]).all()
                and (result['scale_log'][available] > 0).all()):
            raise FloatingPointError('nonfinite financial prediction')
        return result

    def clip_grad_norm_(self, max_norm):
        if not self.faithful:
            return nn.utils.clip_grad_norm_(self.parameters(), max_norm)
        # Joint clipping would let the risk gradient rescale mean-only updates.
        mean = [p for name, p in self.named_parameters() if not name.startswith('scale_head.')]
        norms = [nn.utils.clip_grad_norm_(mean, max_norm),
                 nn.utils.clip_grad_norm_(self.scale_head.parameters(), max_norm)]
        return torch.stack(norms).norm()


def log_density(y, mu, scale, family=MIXTURE):
    if family == NORMAL:
        std = math.sqrt(1.8) * scale
        return -.5 * math.log(2 * math.pi) - std.log() - .5 * ((y - mu) / std).square()
    if family != MIXTURE:
        raise ValueError('unsupported financial distribution_family')
    a = y.new_tensor([1., 3.])
    log_pi = y.new_tensor([.9, .1]).log()
    std = scale[..., None] * a
    terms = log_pi - std.log() - .5 * math.log(2 * math.pi) - .5 * ((y - mu)[..., None] / std).square()
    return torch.logsumexp(terms, dim=-1)


def date_mean_nll(output, y, valid, family=MIXTURE, *, mean_s_ref=None, industry_projection_weight=0.):
    """Date-equal NLL, or stop-gradient NLL + standardized half-MSE for training."""
    keep = valid & output['available']
    if not keep.any():
        return None  # Caller must skip the optimizer, including weight decay.
    mu, scale, target = output['mu_log'][keep], output['scale_log'][keep], y[keep]
    if not (torch.isfinite(mu).all() and torch.isfinite(scale).all()
            and torch.isfinite(target).all() and (scale > 0).all()):
        raise ValueError('nonfinite/invalid supervised probability values')
    loss = -log_density(target, mu if mean_s_ref is None else mu.detach(), scale, family)
    if mean_s_ref is not None:
        if not torch.isfinite(torch.as_tensor(mean_s_ref)).all() or mean_s_ref <= 0:
            raise ValueError('invalid mean reference scale')
        loss = loss + .5 * ((target - mu) / mean_s_ref).square()
    date_ids = keep.nonzero()[:, 0]
    totals = loss.new_zeros(y.size(0)).index_add(0, date_ids, loss)
    counts = keep.sum(1)
    objective = (totals[counts > 0] / counts[counts > 0]).mean()
    if industry_projection_weight:
        if mean_s_ref is None:
            raise ValueError('industry projection requires faithful mean scaling')
        objective = objective + industry_projection_weight * industry_projection_loss(output, y, keep, mean_s_ref)
    return objective


def industry_projection_loss(output, y, valid, s_ref):
    """Penalize relative group-mean residuals on the supervised subset of each date."""
    losses = []
    for t, mask in enumerate(valid & output['available']):
        if not mask.any():
            continue
        error = (output['mu_log'][t, mask] - y[t, mask]) / s_ref
        _, group = torch.unique(output['effective_group'][t, mask], return_inverse=True)
        counts = torch.bincount(group).to(error.dtype)
        group_error = error.new_zeros(len(counts)).index_add(0, group, error) / counts
        losses.append(.5 * ((group_error - error.mean()).square() * counts).sum() / counts.sum())
    return torch.stack(losses).mean() if losses else None


def within_group_pair_loss(output, y, valid, s_ref, *, gap_weighted=False):
    """Sample at most four valid unequal-label peers per stock; average dates equally."""
    keep = valid & output['available']
    losses = []
    for t in range(y.shape[0]):
        idx = keep[t].nonzero(as_tuple=True)[0]
        if idx.numel() < 2:
            continue
        target = y[t, idx]
        score = output['mu_log'][t, idx]
        group = output['effective_group'][t, idx]
        allowed = group[:, None].eq(group[None, :]) & target[:, None].ne(target[None, :])
        if not allowed.any():
            continue
        random = torch.rand(allowed.shape, device=y.device).masked_fill(~allowed, -1.)
        k = min(4, idx.numel())
        peer = random.topk(k, dim=1).indices
        chosen = allowed.gather(1, peer)
        delta = (score[:, None] - score[peer]) / s_ref
        gap = target[:, None] - target[peer]
        pair_losses = F.softplus(-gap.sign() * delta)[chosen]
        if gap_weighted:
            magnitude = gap[chosen].abs()
            weights = magnitude / (magnitude + s_ref)
            losses.append((weights * pair_losses).sum() / weights.sum())
        else:
            losses.append(pair_losses.mean())
    return torch.stack(losses).mean() if losses else None


def score_columns(frame):
    return ['date', 'symbol', 'score'] + [k for k in PROBABILITY_COLUMNS if k in frame]
