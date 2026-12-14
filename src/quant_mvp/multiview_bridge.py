"""Small trainable adapters and leg queries over frozen time-series views."""
import math

import torch
from torch import nn


def _embedding_adapter(dimension, dropout):
    return nn.Sequential(
        nn.LayerNorm(dimension, elementwise_affine=False),
        nn.Linear(dimension, 64), nn.GELU(), nn.Linear(64, 128),
        nn.LayerNorm(128), nn.Dropout(dropout),
    )


class MultiViewBridge(nn.Module):
    """Read the fixed 40/10 roster without freezing the trainable adapters.

    Kronos has two summary tokens per stock; Chronos has two tokens for each
    of six channels. Their adapters are shared across tokens and stocks.
    State-only arms may pass ``None`` for both embedding inputs.
    """

    def __init__(self, pool='query', use_embeddings=True, use_state=True,
                 residual=False, dropout=.1):
        super().__init__()
        if pool not in ('query', 'mean'):
            raise ValueError(f'Unknown pooling: {pool}')
        self.pool = pool
        self.use_embeddings = use_embeddings
        self.use_state = use_state
        self.residual = residual
        self.kronos_adapter = _embedding_adapter(512, dropout)
        self.chronos_adapter = _embedding_adapter(768, dropout)
        self.state_adapter = nn.Sequential(
            nn.Linear(30, 16), nn.GELU(), nn.Linear(16, 128),
            nn.LayerNorm(128), nn.Dropout(dropout),
        )
        self.kronos_summary = nn.Parameter(torch.randn(2, 128) * .02)
        self.chronos_channel = nn.Parameter(torch.randn(6, 128) * .02)
        self.chronos_summary = nn.Parameter(torch.randn(2, 128) * .02)
        self.queries = nn.Parameter(torch.zeros(2, 4, 32))
        self.leg_norm = nn.LayerNorm(128)
        self.readout = nn.Sequential(
            nn.Linear(256, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1),
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    @staticmethod
    def _check(value, expected, name):
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != expected:
            raise ValueError(f'{name} must have shape {expected}')
        if not value.is_floating_point() or not bool(torch.isfinite(value).all()):
            raise ValueError(f'{name} must contain finite floating-point values')

    def _pool_view(self, tokens):
        batch = tokens.shape[0]
        legs = []
        for leg, (left, right) in enumerate(((0, 40), (40, 50))):
            values = tokens[:, left:right].reshape(batch, -1, 128)
            if self.pool == 'mean':
                pooled = values.mean(1)
            else:
                heads = values.reshape(batch, -1, 4, 32)
                scores = torch.einsum('bnhd,hd->bhn', heads, self.queries[leg]) / math.sqrt(32)
                attention = scores.softmax(dim=-1)
                pooled = torch.einsum('bhn,bnhd->bhd', attention, heads).reshape(batch, 128)
            legs.append(pooled)
        return torch.stack(legs, dim=1)

    def forward(self, kronos, chronos, state, base_logit=None):
        if not isinstance(state, torch.Tensor) or state.ndim != 3 or state.shape[0] < 1:
            raise ValueError('state must have shape (batch, 50, 30) with batch > 0')
        batch = state.shape[0]
        self._check(state, (batch, 50, 30), 'state')
        if self.residual:
            self._check(base_logit, (batch,), 'base_logit')
            if base_logit.device != state.device or base_logit.dtype != state.dtype:
                raise ValueError('base_logit and state must share device and dtype')
        views = []
        if self.use_embeddings:
            self._check(kronos, (batch, 50, 2, 512), 'kronos')
            self._check(chronos, (batch, 50, 6, 2, 768), 'chronos')
            if any(x.device != state.device or x.dtype != state.dtype for x in (kronos, chronos)):
                raise ValueError('embedding inputs and state must share device and dtype')
            k = self.kronos_adapter(kronos) + self.kronos_summary
            c = (self.chronos_adapter(chronos)
                 + self.chronos_channel[:, None, :]
                 + self.chronos_summary)
            views.extend((self._pool_view(k), self._pool_view(c)))
        scales = state if self.use_state else torch.zeros_like(state)
        views.append(self._pool_view(self.state_adapter(scales).unsqueeze(2)))
        # Equal view weights prevent twelve Chronos tokens dominating two Kronos tokens.
        pooled = self.leg_norm(torch.stack(views, dim=0).mean(0))
        raw = self.readout(pooled.flatten(1)).flatten()
        return base_logit.detach() + .5 * raw.tanh() if self.residual else raw
