"""L-G-L-G-L industry attention with one market token and temporal-only InfoNCE."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .model import (MambaEncoder, Mamba2FullEncoder, AttentionEncoder,
                    ConvAttentionEncoder)


class GatedAttention(nn.Module):
    def __init__(self, dim, heads, dropout=.1, gate=.1):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(dim, 2*dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2*dim, dim))
        self.dropout = nn.Dropout(dropout)
        self.attn_gate = nn.Parameter(torch.full((dim,), math.atanh(gate)))
        self.ffn_gate = nn.Parameter(torch.full((dim,), math.atanh(gate)))

    def forward(self, x, valid):
        h = self.norm1(x)
        update, _ = self.attn(h, h, h, key_padding_mask=~valid, need_weights=False)
        x = x + torch.tanh(self.attn_gate)*self.dropout(update)
        return x + torch.tanh(self.ffn_gate)*self.dropout(self.ffn(self.norm2(x)))


class CrossStockBlock(nn.Module):
    """One MASTER-style inter-stock attention block.

    Runs on the per-date cross-section [N, D], so the batch stays grouped by
    date (the engine already samples 16 dates and all 580 stocks).  Both
    residual branches are zero-initialised: the block is an exact identity at
    the start of training.  Gate names deliberately avoid the
    ``attn_gate``/``ffn_gate`` suffixes so ``freeze_relation_gates`` does not
    freeze this new block.
    """
    def __init__(self, dim, heads=4, ffn_mult=2, dropout=0.1, gate_init=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout,
                                          batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(ffn_mult * dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim))
        self.drop = nn.Dropout(dropout)
        g = math.atanh(gate_init) if gate_init > 0 else 0.0
        self.cs_gate_attn = nn.Parameter(torch.full((dim,), g))
        self.cs_gate_ffn = nn.Parameter(torch.full((dim,), g))

    def forward(self, h, valid, date_chunk=0):
        # h [B, N, D], valid [B, N].  Chunking dates is exact: the attention
        # is independent per date; it only bounds the N-by-N score matrix.
        if date_chunk and h.shape[0] > date_chunk:
            parts = [self.forward(hc, vc, 0) for hc, vc in
                     zip(h.split(date_chunk, dim=0),
                         valid.split(date_chunk, dim=0))]
            return torch.cat(parts, dim=0)
        q = self.norm1(h)
        update, _ = self.attn(q, q, q, key_padding_mask=~valid,
                              need_weights=False)
        h = h + torch.tanh(self.cs_gate_attn) * self.drop(update)
        h = h + torch.tanh(self.cs_gate_ffn) * self.drop(
            self.ffn(self.norm2(h)))
        return h


class FeatureTokenEncoder(nn.Module):
    """iTransformer-style inverted encoder: the features are the tokens.

    ``input_proj`` mixes each feature's whole lookback into one token, then
    full self-attention runs across the features.  The same stock/industry
    attention in :class:`HierarchicalRanker` already covers the variate axis
    over stocks, so this arm adds the missing feature axis rather than
    duplicating the existing hierarchy.  The anchor row also enters the CLS
    token directly: without that shortcut the last-token readout of the
    baseline would be replaced by a 40-to-d linear mixture of the whole window
    and the arm would be confounded with losing the anchor signal.

    No positional encoding is applied: features are an unordered set.  The
    fixed-length tokenizer is intentional; combining this encoder with the
    variable-lookback augmentation would require resampling the window first.
    """
    backend = 'feature_attn'
    using_mamba = False

    def __init__(self, input_dim: int, d_model: int = 128, embedding_dim: int = 128,
                 lookback: int = 40, n_layers: int = 2, n_heads: int = 4,
                 dropout: float = 0.1, gate: float = 0.1, **_: object):
        super().__init__()
        self.input_dim, self.lookback = int(input_dim), int(lookback)
        self.tokenizer = nn.Linear(self.lookback, d_model)
        self.feature_embedding = nn.Parameter(torch.randn(self.input_dim, d_model) * .02)
        self.anchor_proj = nn.Linear(self.input_dim, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * .02)
        self.blocks = nn.ModuleList(
            GatedAttention(d_model, n_heads, dropout=dropout, gate=gate)
            for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.embedding = nn.Linear(d_model, embedding_dim)

    def forward(self, x, normalize=True, return_sequence=False):
        if x.ndim != 3 or x.shape[-1] != self.input_dim:
            raise ValueError('FeatureTokenEncoder expects [batch, time, features]')
        if return_sequence:
            raise ValueError('FeatureTokenEncoder has no time axis to return')
        if x.shape[1] != self.lookback:
            # The training-only InfoNCE teacher encodes a 5-week future window;
            # resample it onto the tokenizer grid so this arm still has one
            # encoder and the objective is unchanged.  The scoring path always
            # has the full lookback and is never resampled.  Adaptive average
            # pooling is used instead of linear interpolation because the
            # teacher path runs under no_grad and the pooling kernel is the
            # simpler length-agnostic operation for both 5->40 and 40->40.
            x = F.adaptive_avg_pool1d(x.transpose(1, 2).contiguous(),
                                      self.lookback).transpose(1, 2)
        n = x.shape[0]
        tokens = self.tokenizer(x.transpose(1, 2)) + self.feature_embedding
        cls = self.cls_token.expand(n, -1, -1) + self.anchor_proj(x[:, -1]).unsqueeze(1)
        h = torch.cat([cls, tokens], dim=1)
        valid = torch.ones(n, h.shape[1], dtype=torch.bool, device=x.device)
        for block in self.blocks:
            h = block(h, valid)
        z = self.embedding(self.norm(h[:, 0]))
        return F.normalize(z, dim=-1) if normalize else z


class TemporalTower(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim = cfg['embedding_dim']
        kind = cfg.get('temporal_encoder', 'mamba2')
        encoder_kwargs = dict(d_model=cfg['d_model'], embedding_dim=dim,
            n_layers=cfg['n_layers'], dropout=cfg.get('dropout', .1))
        if kind == 'mamba2':
            self.encoder = MambaEncoder(cfg['n_features'], **encoder_kwargs)
        elif kind == 'mamba2full':
            self.encoder = Mamba2FullEncoder(cfg['n_features'],
                headdim=cfg.get('mamba_headdim', 64), **encoder_kwargs)
        elif kind == 'attn':
            self.encoder = AttentionEncoder(cfg['n_features'],
                n_heads=cfg.get('temporal_heads', 4),
                ffn_mult=cfg.get('attn_ffn_mult', 3),
                causal=cfg.get('temporal_causal', True),
                fox_forget=cfg.get('fox_forget', False),
                differential_attention=cfg.get('differential_attention', False),
                block_size=int(cfg.get('temporal_block', 0) or 0),
                block_learn=bool(cfg.get('temporal_block_learn', False)),
                weekly_residual_width=int(cfg.get('weekly_residual_width', 0) or 0),
                attn_swiglu_width=int(cfg.get('attn_swiglu_width', 0) or 0),
                weekly_dw_kernel=int(cfg.get('weekly_dw_kernel', 0) or 0),
                attention_sink_token=cfg.get('attention_sink_token', False),
                **encoder_kwargs)
        elif kind == 'conv_attn':
            self.encoder = ConvAttentionEncoder(cfg['n_features'],
                n_heads=cfg.get('temporal_heads', 4),
                ffn_mult=cfg.get('attn_ffn_mult', 3),
                causal=cfg.get('temporal_causal', True),
                conv_kernel=cfg.get('conv_kernel', 5), **encoder_kwargs)
        elif kind == 'feature_attn':
            feature_kwargs = dict(encoder_kwargs)
            feature_kwargs['n_layers'] = cfg.get('feature_attn_layers', 2)
            self.encoder = FeatureTokenEncoder(cfg['n_features'],
                lookback=cfg['lookback'],
                n_heads=cfg.get('feature_attn_heads', 4), **feature_kwargs)
        else:
            raise ValueError(f'Unknown temporal_encoder: {kind}')
        self.projector = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, windows):
        return F.normalize(self.projector(self.encoder(windows, normalize=False)), dim=-1)


class HierarchicalRanker(nn.Module):
    def __init__(self, cfg, industry_ids):
        super().__init__()
        if cfg.get('fox_forget') and (cfg.get('temporal_encoder') != 'attn' or cfg.get('anchor_query_from') is not None):
            raise ValueError('FoX requires full-sequence attention')
        if cfg.get('differential_attention') and (cfg.get('temporal_encoder') != 'attn' or cfg.get('anchor_query_from') is not None):
            raise ValueError('differential attention requires full-sequence attention')
        # Weekly-architecture runbook §3.1: every experimental key is validated
        # here so a mistyped or unsupported arm fails before any training.
        for key in ('anchor_query_from', 'score_residual_width',
                    'weekly_residual_width', 'attn_swiglu_width',
                    'weekly_dw_kernel', 'next_latent_width', 'cross_summary',
                    'attention_sink_token'):
            value = cfg.get(key)
            # anchor_query_from=0 (Q0) is a real request, not a disabled key.
            requested = (value is not None) if key == 'anchor_query_from' else bool(value)
            if not requested:
                continue
            if cfg.get('temporal_encoder') != 'attn':
                raise ValueError(f'{key} requires temporal_encoder=attn, got {cfg.get("temporal_encoder")!r}')
        if cfg.get('temporal_encoder') == 'attn' and int(cfg['lookback']) > 512:
            raise ValueError(f'lookback {cfg["lookback"]} exceeds the RoPE table (512 weeks)')
        self.anchor_query_from = cfg.get('anchor_query_from')
        if self.anchor_query_from is not None:
            if not (0 <= int(self.anchor_query_from) <= int(cfg.get('n_layers', 4))):
                raise ValueError(f'anchor_query_from {self.anchor_query_from} out of range '
                                 f'for {cfg.get("n_layers", 4)} blocks')
        for key in ('score_residual_width', 'weekly_residual_width',
                    'attn_swiglu_width', 'next_latent_width'):
            width = int(cfg.get(key, 0) or 0)
            if width < 0:
                raise ValueError(f'{key} must be >= 0, got {width}')
        if int(cfg.get('next_latent_width', 0) or 0) and not float(cfg.get('temporal_weight', 0.) or 0.):
            raise ValueError('next_latent_width requires the EMA teacher (temporal_weight > 0)')
        self.temporal = TemporalTower(cfg)
        dim = cfg['embedding_dim']
        if cfg.get('daily_path'):
            with torch.random.fork_rng(devices=[], enabled=bool(cfg.get('daily_weekly_blocks'))):
                self.daily_encoder = MambaEncoder(len(cfg['daily_feature_names']),
                    d_model=cfg.get('daily_d_model', 32), embedding_dim=dim,
                    n_layers=cfg.get('daily_layers', 2), dropout=cfg.get('dropout', .1))
            self.daily_gate = nn.Parameter(
                torch.full((dim,), math.atanh(cfg.get('daily_gate_init', .1))))
        ids = torch.as_tensor(industry_ids, dtype=torch.long)
        self.unknown_industry = cfg.get('unknown_industry_id') if cfg.get('industry_ids_path') else None
        if self.unknown_industry is not None:
            unsupported = ('industry_head_weight', 'market_film', 'cross_stock_layers', 'score_residual_width')
            if (not cfg.get('freeze_relation_gates') or float(cfg.get('relation_gate_init', 0.1)) != 0.
                    or any(cfg.get(k) for k in unsupported)):
                raise ValueError('dated industry routing requires the frozen B0/CS scoring path')
        self.register_buffer('industry_ids', ids)
        self.n_industries = int(ids.max())+1
        counts = torch.bincount(ids, minlength=self.n_industries)
        if int(counts.min()) < 1:
            raise ValueError('Every industry group must hold at least one stock')
        # Groups may be unequal (a full-market universe is 25..157 per SW L1).
        # Industries are laid out padded to the largest group and the padding
        # slots are masked out everywhere, so the equal-count path is the
        # special case max_group == group_size.
        self.group_sizes = counts.tolist()
        self.group_size = int(counts.max())
        order = torch.argsort(ids, stable=True)
        slots, real_pos, inverse = [], [], []
        cursor = 0
        for g, size in enumerate(self.group_sizes):
            base = g * self.group_size
            members = order[cursor:cursor+size]
            slots.extend(members.tolist())
            real_pos.extend((base + torch.arange(size)).tolist())
            slots.extend([int(order[0])] * (self.group_size - size))   # dummy, masked
            cursor += size
        self.register_buffer('_slots', torch.as_tensor(slots, dtype=torch.long), persistent=False)
        self.register_buffer('_real_pos', torch.as_tensor(real_pos, dtype=torch.long), persistent=False)
        pad_valid = []
        for size in self.group_sizes:
            pad_valid.extend([True] * size + [False] * (self.group_size - size))
        self.register_buffer('_pad_valid', torch.tensor(pad_valid, dtype=torch.bool), persistent=False)
        self.register_buffer('_inverse', torch.argsort(order), persistent=False)
        self.industry_tokens = nn.Parameter(torch.randn(self.n_industries, dim)*.02)
        self.market_token = nn.Parameter(torch.randn(1, dim)*.02)
        self.market_projection = nn.Sequential(nn.Linear(cfg.get('market_features',6),dim), nn.GELU(), nn.Linear(dim,dim))
        # Optional market-state FiLM on the stock representation.  The baseline
        # freezes the relation gates, so the market token never reaches the
        # score head; this gate is the minimal explicit path.  The last layer is
        # zero-initialised, so the arm starts as the exact baseline.
        self.market_film = None
        if cfg.get('market_film'):
            hidden = int(cfg.get('market_film_hidden', 16))
            self.market_film = nn.Sequential(
                nn.Linear(cfg.get('market_features', 6), hidden),
                nn.GELU(),
                nn.Linear(hidden, 2 * dim),
            )
            nn.init.zeros_(self.market_film[-1].weight)
            nn.init.zeros_(self.market_film[-1].bias)
        layers = cfg.get('global_layers',2)
        args = dict(dim=dim, heads=cfg.get('attention_heads',4), dropout=cfg.get('dropout',.1), gate=cfg.get('relation_gate_init',.1))
        self.local_layers = nn.ModuleList([GatedAttention(**args) for _ in range(layers+1)])
        self.global_layers = nn.ModuleList([GatedAttention(**args) for _ in range(layers)])
        # Optional MASTER-style inter-stock attention.  This is the only
        # cross-stock path in the current baseline because the L-G-L-G-L
        # relation gates are frozen to identity.
        self.cross_stock = None
        n_cs = int(cfg.get('cross_stock_layers', 0) or 0)
        if n_cs:
            self.cross_stock = nn.ModuleList([
                CrossStockBlock(dim, heads=cfg.get('cross_stock_heads', 4),
                                ffn_mult=cfg.get('cross_stock_ffn_mult', 2),
                                dropout=cfg.get('cross_stock_dropout',
                                                cfg.get('dropout', .1)),
                                gate_init=float(cfg.get('cross_stock_gate_init', 0.0)))
                for _ in range(n_cs)])
        self.cross_stock_date_chunk = int(cfg.get('cross_stock_date_chunk', 0) or 0)
        self.final_norm = nn.LayerNorm(dim)
        self.score = nn.Linear(dim,1)
        self.industry_head = nn.Linear(dim,1) if float(cfg.get('industry_head_weight',0.))>0 else None
        # Optional next-week representation head (experiment 580 / E2).  Created
        # strictly AFTER every baseline module above, so turning it on never
        # perturbs the random init of the shared path: with the weight at zero
        # the model's logits and losses are identical to the E1 configuration.
        self.nextweek_head = None
        if float(cfg.get('nextweek_head_weight',0.)) > 0:
            self.nextweek_head = nn.Linear(dim, int(cfg.get('nextweek_label_dim',9)))
        # Weekly-architecture runbook §4.1/§4.5/§4.7 optional heads.  Created
        # strictly AFTER every baseline module, each inside a forked RNG, so
        # with every key disabled the init stream, state-dict keys and outputs
        # are the exact baseline (§3.1 smoke).
        width = int(cfg.get('score_residual_width', 0) or 0)
        self.score_residual = None
        if width > 0:
            with torch.random.fork_rng(devices=[]):
                self.score_residual = nn.Sequential(nn.Linear(dim, width), nn.GELU(),
                                                    nn.Linear(width, 1))
            nn.init.zeros_(self.score_residual[-1].weight)
            nn.init.zeros_(self.score_residual[-1].bias)
        self.cross_summary = None
        self.week2_head = None
        if float(cfg.get('week2_aux_weight', 0)) > 0:
            with torch.random.fork_rng(devices=[]):
                self.week2_head = nn.Linear(dim, 1)
        if cfg.get('cross_summary'):
            with torch.random.fork_rng(devices=[]):
                self.cross_summary = nn.Linear(2 * dim, dim, bias=False)
            nn.init.zeros_(self.cross_summary.weight)
        # CS split arms (followup runbook §4.1): which leave-one-out summaries
        # feed the projection.  Defaults to the full CS arm, so the original CS
        # checkpoints strict-load unchanged.  Setting the key without the arm
        # is a config typo and must fail before any training.
        if 'cross_summary_parts' in cfg and not cfg.get('cross_summary'):
            raise ValueError('cross_summary_parts requires cross_summary: true')
        parts = tuple(cfg.get('cross_summary_parts', ('industry', 'market')))
        if not parts:
            raise ValueError('cross_summary_parts must be non-empty')
        if len(set(parts)) != len(parts):
            raise ValueError(f'cross_summary_parts has duplicates: {parts}')
        if not set(parts) <= {'industry', 'market'}:
            raise ValueError(f'cross_summary_parts members must be industry/market: {parts}')
        self.cross_summary_parts = parts
        width = int(cfg.get('next_latent_width', 0) or 0)
        self.next_latent = None
        if width > 0:
            with torch.random.fork_rng(devices=[]):
                self.next_latent = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width),
                                                 nn.GELU(), nn.Linear(width, dim))
        self.conditional_score = cfg.get('conditional_score')
        self.conditional_context = cfg.get('conditional_context', 'cross')
        if self.conditional_score is not None:
            if self.conditional_score not in ('bilinear', 'adaln') or self.conditional_context not in ('cross', 'self'):
                raise ValueError('invalid conditional scoring mode or context')
            if (not cfg.get('freeze_relation_gates') or float(cfg.get('relation_gate_init', .1)) != 0.
                    or any(cfg.get(k) for k in ('cross_summary', 'market_film', 'cross_stock_layers',
                                                'score_residual_width', 'industry_head_weight'))):
                raise ValueError('conditional scoring requires the frozen B0 scoring path')
            rank = int(cfg.get('conditional_rank', 8))
            if not 1 <= rank <= dim:
                raise ValueError('conditional rank must be between 1 and embedding_dim')
            with torch.random.fork_rng(devices=[]):
                self.condition_projection = nn.Linear(2 * dim, rank, bias=False)
                if self.conditional_score == 'bilinear':
                    self.signal_projection = nn.Linear(dim, rank, bias=False)
                    self.condition_gain = nn.Parameter(torch.zeros(rank))
                else:
                    self.condition_scale = nn.Linear(rank, dim, bias=False)
                    nn.init.zeros_(self.condition_scale.weight)
        self.chunk_size = cfg.get('encoder_chunk_size',580)
        self.activation_checkpointing = cfg.get('activation_checkpointing',True)

    def encode(self, windows, anchor_query_from=None):
        """Student scoring path only.  The EMA teacher calls TemporalTower.forward
        directly and keeps the default (full-sequence) path (runbook §4.3)."""
        from torch.utils.checkpoint import checkpoint
        anchor = self.anchor_query_from if anchor_query_from is None else anchor_query_from
        flat = windows.reshape(-1, *windows.shape[-2:])
        result=[]
        for chunk in flat.split(self.chunk_size):
            if self.training and self.activation_checkpointing and torch.is_grad_enabled():
                h = checkpoint(self.temporal.encoder, chunk, normalize=False, use_reentrant=False,
                               anchor_query_from=anchor)
            else:
                h = self.temporal.encoder(chunk, normalize=False, anchor_query_from=anchor)
            result.append(h)
        return torch.cat(result).reshape(*windows.shape[:2], -1)

    def encode_daily(self, daily_windows):
        """Same chunked encoding as the weekly tower; output is [batch, stocks, dim]."""
        flat = daily_windows.reshape(-1, *daily_windows.shape[-2:])
        return self.daily_encoder(flat).reshape(*daily_windows.shape[:2], -1)

    def relate(self, temporal, market, available, industry_ids=None):
        ids = self.industry_ids if industry_ids is None else industry_ids
        batch, stocks, dim = temporal.shape
        if self.cross_summary is not None:
            # CS arm (weekly-architecture runbook §4.7): same-week industry and
            # market leave-one-out summaries added on the scoring branch only.
            # The caller's ``temporal`` — consumed by InfoNCE and the A2 aux
            # head as the pre-relation vector — stays untouched because this
            # reassigns a local name.
            temporal = self._cross_summary_context(temporal, available, ids)
        if self.market_film is not None:
            # Modulate each stock's temporal embedding by the current market
            # state.  Applied before the (frozen-identity) relation layers, so
            # the gate is the only market-to-stock path.  The ``temporal``
            # returned to the caller for InfoNCE is deliberately left ungated.
            film = self.market_film(market)
            scale, shift = film[:, :dim], film[:, dim:]
            temporal = (temporal * (1. + torch.tanh(scale)[:, None])
                        + torch.tanh(shift)[:, None])
        if self.cross_stock is not None:
            # Scoring-path only: the caller's temporal tensor (used by
            # InfoNCE) is untouched because this reassigns a local name.
            for block in self.cross_stock:
                temporal = block(temporal, available,
                                 self.cross_stock_date_chunk)
        if bool((ids == self.industry_ids).all()):
            slots, real_pos, pad_valid, inverse = self._slots, self._real_pos, self._pad_valid, self._inverse
            maxg = self.group_size
        else:
            # Ad-hoc id vector: derive the same padded layout from scratch.
            order = torch.argsort(ids, stable=True)
            sizes = torch.bincount(ids, minlength=int(ids.max())+1).tolist()
            maxg = max(sizes)
            slots, real_pos, pad_valid, cursor = [], [], [], 0
            for g, size in enumerate(sizes):
                slots.extend(order[cursor:cursor+size].tolist())
                real_pos.extend((g*maxg + np.arange(size)).tolist())
                slots.extend([int(order[0])]*(maxg-size))
                pad_valid.extend([True]*size + [False]*(maxg-size))
                cursor += size
            slots = torch.as_tensor(slots, device=temporal.device)
            real_pos = torch.as_tensor(real_pos, device=temporal.device)
            pad_valid = torch.tensor(pad_valid, dtype=torch.bool, device=temporal.device)
            inverse = torch.argsort(order)
        # Padded layout: each industry occupies exactly maxg slots, with the
        # surplus slots pointing at a dummy stock and forced invalid.  Padding
        # never enters the pooled mean (mask.sum) nor the local attention
        # (key_padding_mask), and _real_pos drops it before the score head.
        mask = available[:, slots].reshape(batch, self.n_industries, maxg)
        mask = mask & pad_valid.view(1, self.n_industries, maxg)
        h = temporal[:, slots].reshape(batch, self.n_industries, maxg, dim)
        h = h.masked_fill(~mask[..., None], 0.)
        group_valid = mask.any(-1)
        pooled = h.sum(2)/mask.sum(2).clamp_min(1)[..., None]
        reps = pooled + self.industry_tokens[None]
        market_token = self.market_token[None].expand(batch,-1,-1) + self.market_projection(market)[:,None]
        market_token = market_token + (pooled*group_valid[...,None]).sum(1,keepdim=True)/group_valid.sum(1).clamp_min(1)[:,None,None]
        for index, local in enumerate(self.local_layers):
            tokens = torch.cat([h,reps[:,:,None]],2).reshape(batch*self.n_industries,maxg+1,dim)
            valid = torch.cat([mask,torch.ones_like(mask[:,:,:1])],2).reshape(batch*self.n_industries,-1)
            tokens = local(tokens,valid).reshape(batch,self.n_industries,maxg+1,dim)
            h, reps = tokens[:,:,:maxg],tokens[:,:,-1]
            if index < len(self.global_layers):
                shared = torch.cat([reps,market_token],1)
                valid = torch.cat([group_valid,torch.ones_like(group_valid[:,:1])],1)
                shared = self.global_layers[index](shared,valid)
                reps,market_token = shared[:,:-1],shared[:,-1:]
        h = h.reshape(batch, self.n_industries*maxg, dim)[:, real_pos]
        h = h[:, inverse]
        z, score = self._score_context(h, temporal, available, ids)
        industry = self.industry_head(reps).squeeze(-1) if self.industry_head is not None else None
        if self.score_residual is not None:
            # H32 arm (runbook §4.1): zero-initialised last layer, so the arm
            # starts as the exact baseline and the residual MLP learns from there.
            score = score + self.score_residual(z)
        return z, score.squeeze(-1), industry

    def _score_context(self, h, temporal, available, ids):
        x = self.final_norm(h)
        condition = None
        if self.conditional_score is not None:
            safe = temporal.masked_fill(~available[..., None], 0.)
            context = (torch.cat((safe, safe), dim=-1) if self.conditional_context == 'self'
                       else self._cross_summary_means(temporal, available, ids))
            condition = self.condition_projection(context)
            if self.conditional_score == 'adaln':
                x = x * (1. + self.condition_scale(condition))
        z = F.normalize(x, dim=-1)
        score = self.score(z)
        if self.conditional_score == 'bilinear':
            delta = (self.signal_projection(z) * condition * self.condition_gain).sum(-1, keepdim=True)
            score = score + delta
        return z, score

    def _cross_summary_context(self, temporal, available, ids):
        return temporal + self.cross_summary(self._cross_summary_means(temporal, available, ids))

    def _cross_summary_means(self, temporal, available, ids):
        """Leave-one-out same-week industry and market means, CS arm (§4.7).

        ``available`` gates every contribution: a masked-out stock adds nothing
        to any mean, a group whose only available member is the stock itself
        gets a zero sector summary, and the same holds for the market mean.
        """
        if ids.ndim == 2:
            if self.unknown_industry is None or ids.shape != available.shape:
                raise ValueError('dated industry IDs must match the score mask')
            return torch.cat([
                self._cross_summary_means(temporal[b:b+1], available[b:b+1], ids[b])
                for b in range(len(temporal))
            ])
        safe = temporal.masked_fill(~available[..., None], 0)
        groups = int(self.n_industries) if bool((ids == self.industry_ids).all()) else int(ids.max().item()) + 1
        by_group = safe.new_zeros(safe.size(0), groups, safe.size(-1))
        by_group.index_add_(1, ids, safe)
        counts = safe.new_zeros(safe.size(0), groups)
        counts.index_add_(1, ids, available.to(safe.dtype))
        count_self = available.to(safe.dtype)
        sector = (by_group[:, ids] - safe) / (counts[:, ids] - count_self).clamp_min(1)[..., None]
        market_mean = (safe.sum(1, keepdim=True) - safe) / \
            (count_self.sum(1, keepdim=True) - count_self).clamp_min(1)[..., None]
        # CS split arms (followup runbook §4.1): a disabled part contributes an
        # exact zero summary, so the projection sees the same 2*dim input layout.
        if "industry" not in self.cross_summary_parts:
            sector = torch.zeros_like(sector)
        elif self.unknown_industry is not None:
            sector = sector.masked_fill(ids.eq(self.unknown_industry)[None, :, None], 0)
        if "market" not in self.cross_summary_parts:
            market_mean = torch.zeros_like(market_mean)
        return torch.cat((sector, market_mean), dim=-1)

    def forward(self, windows, daily_windows, market, available, industry_ids=None):
        temporal = self.encode(windows)
        if daily_windows is not None and hasattr(self, 'daily_encoder'):
            # Gated additive fusion (scheme 1): the daily embedding enters the
            # initial temporal embedding through a per-dimension tanh gate whose
            # small init (tanh ~ daily_gate_init) keeps the training start near
            # the weekly-only baseline; worst case the gate closes and the model
            # degrades exactly to it.
            temporal = temporal + torch.tanh(self.daily_gate) * self.encode_daily(daily_windows)
        if industry_ids is not None:
            if self.unknown_industry is None or industry_ids.shape != available.shape:
                raise ValueError('dated industry routing is not configured')
            # All relation gates are identically zero on this path. A missing
            # classification contributes only to the market leave-one-out mean.
            h = (self._cross_summary_context(temporal, available, industry_ids)
                 if self.cross_summary is not None else temporal)
            h = h.masked_fill(~available[..., None], 0)
            z, scores = self._score_context(h, temporal, available, industry_ids)
            return temporal,z,scores.squeeze(-1),None
        z,scores,industry = self.relate(temporal,market,available)
        return temporal,z,scores,industry


def industry_exposure_loss(scores, industry_ids, valid, industries=None, date_weight=None):
    """Week-wise share of score variance explained by industry means (eta squared).

    Minimising it makes the cross-industry part of the score flat while leaving
    within-industry ordering free.  Returns values in [0, 1]; a random score of
    the usual width already sits near ``groups/stocks``, so read it together
    with ``industry_exposure_baseline``.
    """
    if industries is None:industries=int(industry_ids.max())+1
    losses=[]
    for row,(score,group,keep) in enumerate(zip(scores,industry_ids,valid)):
        score,score_group=score[keep],group[keep]
        if score_group.numel()<3 or float(score.std())<=1e-6:continue
        z=(score-score.mean())/(score.std(unbiased=False)+1e-6)
        onehot=F.one_hot(score_group.long(),industries).to(z.dtype)
        totals=(onehot.T@z).square()/onehot.sum(0).clamp_min(1)
        losses.append(totals.sum()/z.numel() * (1 if date_weight is None else date_weight[row]))
    return torch.stack(losses).mean() if losses else scores.sum()*0


def industry_exposure_baseline(counts_per_industry):
    """Eta squared expected from a score unrelated to industry.

    Averaging over the assignments of one week's scores to its own industry
    groups gives ``E[eta2] = (G - (N-G)/(N-1)) / N`` for ``G`` non-empty groups
    holding ``N`` names: exactly 1 when every name is its own group, 0 when the
    week has a single group, and about ``G/N`` for a balanced market.
    """
    kept=[int(count) for count in counts_per_industry if count>0]
    stocks=sum(kept);groups=len(kept)
    if stocks<3 or groups<2:return None
    return (groups-(stocks-groups)/(stocks-1))/stocks


def top_k_weight_vector(scores, capacity, iterations=40):
    """Water-filling projection of each row onto ``{0 <= w <= capacity, sum w = 1}``.

    With ``capacity = 1/top_n`` this is the traded book itself: the names above the
    threshold saturate at ``1/top_n``, the rest get exactly zero, and only the
    marginal names around the cut carry gradient.  The threshold is solved without
    gradient and the result is renormalised, so the row sums to one differentiably.
    """
    lower = scores.min(dim=1, keepdim=True).values - 1.
    upper = scores.max(dim=1, keepdim=True).values
    for _ in range(iterations):
        middle = (lower + upper) / 2
        overflow = (scores - middle).clamp(min=0., max=capacity).sum(dim=1, keepdim=True) > 1.
        lower = torch.where(overflow, middle, lower)
        upper = torch.where(overflow, upper, middle)
    weights = (scores - lower).clamp(min=0., max=capacity)
    return weights / weights.sum(dim=1, keepdim=True)


def weekly_stickiness_loss(scores, past_scores, valid, past_valid, temperature_mult=.5, capacity=None, dead_zone=None):
    """Mean L1 distance between this week's and last week's score-induced weights.

    Turnover, not ranking, is what the costs are spent on here, and mass is
    conserved (the universe is fixed, so the FP source term is zero), which makes
    ``|w_t - w_{t-1}|_1 / 2`` the minimal flux carrying the change, i.e. the traded
    amount itself.  ``capacity`` projects onto the Top-N weight simplex, which is
    the book exactly; otherwise the Gibbs measure ``softmax(s / temperature_mult sd)``
    is used, which is smoother but also charges churn below rank N.  Uncovered
    names carry zero mass rather than diluting the comparison.

    ``dead_zone`` is stated in traded fraction of the book and turns the penalty
    into the hinge ``relu(|dw|_1 - 2 dead_zone)``, i.e. the no-trade region: churn
    the execution band already tolerates is free and only the excess is billed,
    which is the policy the band measures rather than a demand for a frozen book.
    """
    losses=[]
    for score,past,keep,past_keep in zip(scores,past_scores,valid,past_valid):
        if int(keep.sum())<3 or int(past_keep.sum())<3:continue
        if capacity is None:
            temperature=score.detach()[keep].std(unbiased=True).clamp_min(1e-6)*temperature_mult
            current=torch.zeros_like(score); previous=torch.zeros_like(past)
            current[keep]=F.softmax(score[keep]/temperature,dim=-1)
            previous[past_keep]=F.softmax(past[past_keep]/temperature,dim=-1)
        else:
            masked=torch.where(keep,score,score.detach().min()-2.)
            past_masked=torch.where(past_keep,past,past.detach().min()-2.)
            current=top_k_weight_vector(masked[None],capacity)[0]
            previous=top_k_weight_vector(past_masked[None],capacity)[0]
        flow=(current-previous).abs().sum()
        losses.append(flow if not dead_zone else F.relu(flow-2*dead_zone))
    return torch.stack(losses).mean() if losses else scores.sum()*0


def masked_infonce(query, key, valid, temperature=.1, groups=None, date_weight=None):
    """Week-local contrastive task. ``groups`` optionally restricts negatives
    to the same industry, turning the task from market-wide identification into
    within-industry identification (the anchor's own future stays positive)."""
    losses=[]
    for row,(q,k,mask) in enumerate(zip(query,key,valid)):
        q,k=q[mask],k[mask]
        if len(q)<2:continue
        logits=F.normalize(q,dim=-1)@F.normalize(k,dim=-1).T/temperature
        labels=torch.arange(len(q),device=q.device)
        if groups is not None:
            same=groups[row][mask]
            same=same[:,None]==same[None,:]
            logits=logits.masked_fill(~same,-1e9)
        losses.append((F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))/2
                      * (1 if date_weight is None else date_weight[row]))
    return torch.stack(losses).mean() if losses else query.sum()*0
