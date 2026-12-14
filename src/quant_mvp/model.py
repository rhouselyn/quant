"""Mamba2 ranking encoder with dependency-free fallback and regularisers."""

from __future__ import annotations

import math

import torch
import numpy as np
from torch import nn
from torch.nn import functional as F


class _FallbackBlock(nn.Module):
    """Small causal-ish sequence block used when mamba-ssm is not installed."""

    def __init__(self, d_model: int, kernel_size: int = 5, expand: int = 2):
        super().__init__()
        self.conv = nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size - 1, groups=d_model)
        self.in_proj = nn.Linear(d_model, d_model * 2)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * expand), nn.GELU(), nn.Linear(d_model * expand, d_model))
        self.norm = nn.LayerNorm(d_model)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.conv(x.transpose(1, 2)).transpose(1, 2)[:, : x.shape[1]]
        gate, value = self.in_proj(y).chunk(2, dim=-1)
        y = self.out_proj(torch.sigmoid(gate) * torch.tanh(value))
        h = self.norm(residual + self.dropout(y))
        return self.ffn_norm(h + self.dropout(self.ffn(h)))


class _TorchMamba2(nn.Module):
    """Dependency-free Mamba2-style selective state-space block.

    This is a compact PyTorch implementation intended for Windows/CPU
    environments where ``mamba-ssm`` (the CUDA fused kernel) cannot be
    installed.  It keeps the key Mamba2 ingredients: an expanded input and
    gate projection, causal depthwise convolution, input-dependent delta
    (selective time step), and a recurrent diagonal state-space update.  The
    state is diagonal and one scalar per channel, which is considerably
    cheaper than materialising ``[batch, time, channel, d_state]`` while
    retaining the selective memory behaviour needed by this MVP.

    The public call signature matches ``mamba_ssm.Mamba2`` so the encoder can
    switch to the fused implementation without changing model code.
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, **_: object):
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_inner = int(expand * d_model)
        self.d_conv = max(2, int(d_conv))
        # Mamba's input projection produces a state/input branch and a gate.
        self.in_proj = nn.Linear(self.d_model, 2 * self.d_inner)
        self.conv = nn.Conv1d(self.d_inner, self.d_inner, self.d_conv,
                              padding=self.d_conv - 1,
                              groups=self.d_inner, bias=True)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner)
        # A is constrained to be negative through softplus for stable decay.
        self.a_log = nn.Parameter(torch.zeros(self.d_inner))
        self.d_skip = nn.Parameter(torch.ones(self.d_inner))
        self.norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError("_TorchMamba2 expects [batch, time, d_model]")
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        # Conv1d with left padding is causal; drop the right-hand padding.
        u = self.conv(u.transpose(1, 2)).transpose(1, 2)[:, :x.shape[1]]
        u = F.silu(u)
        # Delta is selective: every token/channel gets its own positive step.
        delta = F.softplus(self.dt_proj(u)).clamp_(min=1e-4, max=5.0)
        decay = torch.exp(-delta * F.softplus(self.a_log).view(1, 1, -1))
        state = torch.zeros_like(u[:, 0])
        outputs = []
        # Sequence lengths are short (weekly lookbacks are usually <= 64),
        # making this explicit scan both stable and fast enough on CPU.
        for t in range(u.shape[1]):
            state = decay[:, t] * state + (1.0 - decay[:, t]) * u[:, t]
            outputs.append(state)
        y = torch.stack(outputs, dim=1)
        y = self.norm(y * self.d_skip.view(1, 1, -1))
        return self.out_proj(y * F.silu(gate))


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def _rope_tables(head_dim: int, max_len: int, device: torch.device, dtype: torch.dtype):
    inv = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=device, dtype=dtype) / head_dim))
    freqs = torch.arange(max_len, device=device, dtype=dtype).unsqueeze(1) * inv.unsqueeze(0)
    return freqs.cos(), freqs.sin()


class SwiGLU(nn.Module):
    """Equal-parameter gate-value FFN (weekly-architecture runbook §4.2).

    Replaces the ``128->384->128`` GELU FFN with ``gate/value`` branches of 256
    and a 256->128 output: the weight matrices keep the exact parameter count
    (3*128*256 == 2*128*384 == 98,304 per layer) and only the bias count grows
    (+128 per layer).  Constructed inside a forked RNG after the original FFN
    so every shared module keeps the baseline random stream.
    """

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(dim, hidden)
        self.value = nn.Linear(dim, hidden)
        self.out = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.out(F.silu(self.gate(x)) * self.value(x))


class _GatedSelfAttentionBlock(nn.Module):
    """Causal transformer block with the Qwen3-Next gated-attention output gate.

    The attention output is elementwise multiplied by ``sigmoid(gate_proj(x))``
    before the output projection, mirroring the sigmoid output gate Qwen applies
    to standard attention layers (the mechanism borrowed from gated linear
    attention), plus RMSNorm on Q/K.  RoPE supplies the positional information
    that Mamba carries natively.  The block owns both residual branches, unlike
    the Mamba blocks whose residual is added by the encoder loop.
    """

    def __init__(self, d_model: int, n_heads: int = 4, ffn_mult: int = 3,
                 dropout: float = 0.1, max_len: int = 512,
                 causal: bool = True, swiglu_width: int = 0):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f'd_model {d_model} not divisible by heads {n_heads}')
        head_dim = d_model // n_heads
        if head_dim % 2:
            raise ValueError(f'head_dim {head_dim} must be even for RoPE')
        if int(swiglu_width) < 0:
            raise ValueError(f'swiglu_width must be >= 0, got {swiglu_width}')
        self.n_heads, self.head_dim = n_heads, head_dim
        # The window ends at the scoring anchor, so causality inside the window
        # is an optional inductive bias rather than a leakage guard; the flag
        # lets a derived arm test bidirectional context without a second pass.
        self.causal = bool(causal)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.q_norm = _RMSNorm(head_dim)
        self.k_norm = _RMSNorm(head_dim)
        # The gate is projected from the block input, matching the Qwen3-Next
        # attention layer; sigmoid keeps it in (0, 1) per channel.
        self.gate_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        d_ff = ffn_mult * d_model
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(),
                                 nn.Linear(d_ff, d_model))
        if int(swiglu_width) > 0:
            # Equal-parameter SwiGLU arm (runbook §4.2): the original GELU FFN
            # was constructed first so shared-module init matches the baseline
            # random stream exactly; the SwiGLU itself is built and initialised
            # inside a forked RNG.  Disabled -> state dict stays ffn.0/ffn.2.
            with torch.random.fork_rng(devices=[]):
                self.ffn = SwiGLU(d_model, int(swiglu_width))
        self.dropout = nn.Dropout(dropout)
        cos, sin = _rope_tables(head_dim, max_len, torch.device('cpu'), torch.float32)
        self.register_buffer('rope_cos', cos, persistent=False)
        self.register_buffer('rope_sin', sin, persistent=False)

    def _rope(self, x: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        # x: [batch, heads, time, head_dim]; tables are [time, head_dim // 2].
        # ``positions`` overrides the default 0..t-1 token index with real
        # time indices (experiment 20261111 / 3.4: block tokens carry their
        # block-END week index so RoPE keeps the weekly relative geometry).
        t = x.shape[2]
        if positions is None:
            cos = self.rope_cos[:t].to(x.dtype)[None, None]
            sin = self.rope_sin[:t].to(x.dtype)[None, None]
        else:
            idx = positions.to(x.device)
            cos = self.rope_cos[idx].to(x.dtype)[None, None]
            sin = self.rope_sin[idx].to(x.dtype)[None, None]
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None,
                modulation: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.q_proj.in_features:
            raise ValueError('_GatedSelfAttentionBlock expects [batch, time, d_model]')
        h = self.norm1(x)
        if modulation is not None:
            scale, shift = modulation[:, None].chunk(2, dim=-1)
            h = h * (1 + scale) + shift
        b, t, _ = h.shape
        q = self._rope(self.q_norm(self.q_proj(h).view(b, t, self.n_heads, self.head_dim)).transpose(1, 2), positions)
        k = self._rope(self.k_norm(self.k_proj(h).view(b, t, self.n_heads, self.head_dim)).transpose(1, 2), positions)
        v = self.v_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        p = self.dropout.p if self.training else 0.0
        if hasattr(self, 'forget_proj') or hasattr(self, 'forget_bias'):
            if hasattr(self, 'forget_bias'):
                positions = torch.arange(t, device=h.device)
                distance = positions[:, None] - positions[None, :]
                bias = F.logsigmoid(self.forget_bias)[None, :, None, None] * distance
            else:
                decay = F.logsigmoid(self.forget_proj(h)).transpose(1, 2).cumsum(-1)
                bias = decay.unsqueeze(-1) - decay.unsqueeze(-2)
            future = torch.ones(t, t, device=h.device, dtype=torch.bool).triu(1)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.masked_fill(future, float('-inf')), dropout_p=p)
        else:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=self.causal)
        if hasattr(self, 'diff_q_proj'):
            q2 = self._rope(self.q_norm(self.diff_q_proj(h).view(b, t, self.n_heads, self.head_dim)).transpose(1, 2), positions)
            y2 = F.scaled_dot_product_attention(q2, k, v, dropout_p=p, is_causal=self.causal)
            mixing = torch.sigmoid(self.diff_lambda(h)).transpose(1, 2).unsqueeze(-1)
            y = y - mixing * y2
        y = y.transpose(1, 2).reshape(b, t, -1)
        y = self.o_proj(y * torch.sigmoid(self.gate_proj(h)))
        x = x + self.dropout(y)
        h = self.norm2(x)
        if modulation is not None:
            h = h * (1 + scale) + shift
        return x + self.dropout(self.ffn(h))

    def forward_anchor(self, query: torch.Tensor, memory: torch.Tensor,
                       positions: torch.Tensor | None = None) -> torch.Tensor:
        """Single-query step of the same block (weekly-architecture runbook §4.3).

        ``query`` is [B, 1, d] (the anchor token so far) and ``memory`` the
        frozen per-block K/V source sequence (the same tensor within one
        forward).  Reuses this layer's own Q/K/V, gate, FFN and RoPE weights;
        ``is_causal=False`` because a single query against K/V already limited
        to the decision week and its past must see every position (the default
        causal mask of a rectangular SDPA would align the lone Q to the first
        week).  At eval time with memory = the pre-block full sequence the last
        position reproduces the full-sequence forward bitwise up to fp order.
        """
        if hasattr(self, 'diff_q_proj'):
            raise ValueError('differential attention does not support single-anchor inference')
        if hasattr(self, 'forget_proj') or hasattr(self, 'forget_bias'):
            raise ValueError('FoX does not support the single-anchor path')
        if query.shape[1] != 1:
            raise ValueError('forward_anchor expects a single query token')
        hq, hm = self.norm1(query), self.norm1(memory)
        b, t, _ = hm.shape
        q = self.q_proj(hq).view(b, 1, self.n_heads, self.head_dim)
        k = self.k_proj(hm).view(b, t, self.n_heads, self.head_dim)
        v = self.v_proj(hm).view(b, t, self.n_heads, self.head_dim)
        q = self._rope(self.q_norm(q).transpose(1, 2), None if positions is None else positions[-1:])
        k = self._rope(self.k_norm(k).transpose(1, 2), positions)
        y = F.scaled_dot_product_attention(
            q, k, v.transpose(1, 2),
            dropout_p=self.dropout.p if self.training else 0.0, is_causal=False,
        )
        y = y.transpose(1, 2).reshape(b, 1, -1)
        h = query + self.dropout(self.o_proj(y * torch.sigmoid(self.gate_proj(hq))))
        return h + self.dropout(self.ffn(self.norm2(h)))


class Mamba2FullEncoder(nn.Module):
    """Drop-in full-Mamba2 replacement for ``MambaEncoder`` with the same call
    signature, residual wiring and embedding head.  Used by the third encoder
    arm so the comparison covers the complete SSD architecture rather than
    only the light scalar-state variant."""

    backend = 'torch_mamba2_full'

    def __init__(self, input_dim: int, d_model: int = 64, embedding_dim: int = 128,
                 n_layers: int = 4, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 headdim: int = 64, dropout: float = 0.1, **_: object):
        super().__init__()
        self.using_mamba = True
        self.input_proj = nn.Sequential(nn.Linear(input_dim, d_model), nn.LayerNorm(d_model))
        self.blocks = nn.ModuleList(
            _TorchMamba2Full(d_model, d_state=d_state, d_conv=d_conv, expand=expand,
                             headdim=headdim)
            for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.embedding = nn.Linear(d_model, embedding_dim)

    def _forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for block in self.blocks:
            if getattr(self, 'activation_checkpointing', False) and self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                output = checkpoint(block, h, use_reentrant=False)
            else:
                output = block(h)
            h = h + self.dropout(output)
        return self.norm(h)

    def forward(self, x: torch.Tensor, normalize: bool = True,
                return_sequence: bool = False) -> torch.Tensor:
        h = self._forward_hidden(x)
        if return_sequence:
            z = self.embedding(h)
            return F.normalize(z, dim=-1) if normalize else z
        z = self.embedding(h[:, -1])
        return F.normalize(z, dim=-1) if normalize else z


class AttentionEncoder(nn.Module):
    """Drop-in attention replacement for ``MambaEncoder`` with the same call
    signature, embedding head and ``backend`` attribute, so the hierarchical
    model, its EMA teacher and the metadata plumbing need no changes."""

    backend = 'attn_gated_rope'

    def __init__(self, input_dim: int, d_model: int = 64, embedding_dim: int = 128,
                 n_layers: int = 4, n_heads: int = 4, ffn_mult: int = 3,
                 dropout: float = 0.1, causal: bool = True,
                 block_size: int = 0, block_learn: bool = False,
                 weekly_residual_width: int = 0, attn_swiglu_width: int = 0,
                 weekly_dw_kernel: int = 0, fox_forget: bool | str = False,
                 differential_attention: bool = False,
                 attention_sink_token: bool = False, **_: object):
        super().__init__()
        if not isinstance(attention_sink_token, bool):
            raise ValueError('attention_sink_token must be boolean')
        self.using_mamba = False
        self.block_size = int(block_size or 0)
        self.input_dim = int(input_dim)
        self.input_proj = nn.Sequential(nn.Linear(input_dim, d_model), nn.LayerNorm(d_model))
        self.blocks = nn.ModuleList(
            _GatedSelfAttentionBlock(d_model, n_heads, ffn_mult, dropout,
                                     max_len=513 if attention_sink_token else 512,
                                     causal=causal,
                                     swiglu_width=int(attn_swiglu_width or 0))
            for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.embedding = nn.Linear(d_model, embedding_dim)
        self.sink_token = None
        if attention_sink_token:
            # Keep every shared parameter and later module on the baseline RNG stream.
            with torch.random.fork_rng(devices=[]):
                self.sink_token = nn.Parameter(torch.randn(1, 1, d_model) * .02)
        if not isinstance(differential_attention, bool):
            raise ValueError('differential_attention must be boolean')
        if differential_attention:
            if fox_forget or block_size or not causal:
                raise ValueError('differential attention requires causal uncompressed attention and no FoX')
            with torch.random.fork_rng(devices=[]):
                for block in self.blocks:
                    block.diff_q_proj = nn.Linear(d_model, d_model)
                    block.diff_lambda = nn.Linear(d_model, n_heads)
                    nn.init.zeros_(block.diff_lambda.weight)
                    nn.init.zeros_(block.diff_lambda.bias)
        if not (isinstance(fox_forget, bool) or fox_forget == 'constant'):
            raise ValueError('fox_forget must be a boolean or constant')
        if fox_forget:
            if not causal or block_size:
                raise ValueError('FoX requires causal uncompressed attention')
            with torch.random.fork_rng(devices=[]):
                for block in self.blocks:
                    if fox_forget == 'constant':
                        block.forget_bias = nn.Parameter(torch.full((n_heads,), 4.59511985013459))
                    else:
                        block.forget_proj = nn.Linear(d_model, n_heads)
                        nn.init.zeros_(block.forget_proj.weight)
                        nn.init.constant_(block.forget_proj.bias, 4.59511985013459)
        # Weekly-architecture runbook §4.1/§4.4: optional weekly-projection
        # residual MLP (P64) and causal depthwise stem convolution (C3).  Both
        # are created after every shared module and inside a forked RNG, so a
        # disabled key leaves the baseline random stream and state-dict keys
        # untouched.  block_size compression and the new weekly branch are
        # mutually exclusive by construction.
        width = int(weekly_residual_width or 0)
        self.weekly_residual = None
        if width < 0:
            raise ValueError(f'weekly_residual_width must be >= 0, got {width}')
        if width > 0:
            if self.block_size:
                raise ValueError('weekly_residual_width is incompatible with block_size compression')
            with torch.random.fork_rng(devices=[]):
                self.weekly_residual = nn.Sequential(
                    nn.Linear(input_dim, width), nn.GELU(), nn.Linear(width, d_model))
            nn.init.zeros_(self.weekly_residual[-1].weight)
            nn.init.zeros_(self.weekly_residual[-1].bias)
        kernel = int(weekly_dw_kernel or 0)
        self.weekly_dw = None
        if kernel < 0:
            raise ValueError(f'weekly_dw_kernel must be >= 0, got {kernel}')
        if kernel > 0:
            with torch.random.fork_rng(devices=[]):
                self.weekly_dw = nn.Conv1d(d_model, d_model, kernel,
                                           groups=d_model, bias=False)
            nn.init.zeros_(self.weekly_dw.weight)
        # Experiment 20261111 / 3.4: compress the 40-week scoring path into
        # block_size-week mean tokens through the SHARED weekly projection.
        # Only the path whose length equals ``compress_len`` is compressed, so
        # the InfoNCE teacher's 5-week windows keep their original weekly
        # tokens and positions.  The learnable arm adds a zero-initialised
        # linear term over the de-meaned inner rows (order-preserving), so it
        # starts as an exact C-MEAN arm.
        # 8 blocks x block_size weeks must cover the 40-week scoring path.
        self.compress_len = self.block_size * 8 if self.block_size else 0
        self.block_learn = bool(block_learn and self.block_size)
        if self.block_learn:
            # Fork the RNG around construction: the zero-initialised inner
            # linear must not perturb the random init of the modules created
            # after this encoder (same discipline as the E2 aux head).
            state = torch.random.get_rng_state()
            self.block_inner = nn.Linear(self.block_size * self.input_dim, d_model)
            torch.random.set_rng_state(state)
            nn.init.zeros_(self.block_inner.weight)
            nn.init.zeros_(self.block_inner.bias)

    def _compress(self, x: torch.Tensor):
        """[B, L, F] -> (tokens [B, L/bs, d_model], positions [L/bs])."""
        bs = self.block_size
        b, L, F = x.shape
        blocks = x.view(b, L // bs, bs, F)
        # carried-forward week detection: arrays() copies the previous row for
        # unobserved weeks, so a row equal to its predecessor is a carry.
        carried = torch.zeros_like(x[:, :, 0], dtype=torch.bool)
        if L > 1:
            carried[:, 1:] = (x[:, 1:] == x[:, :-1]).all(-1)
        valid = (~carried).to(x.dtype)                       # [B, L]
        valid_blocks = valid.view(b, L // bs, bs)
        mean = (blocks * valid_blocks[..., None]).sum(2) / valid_blocks.sum(
            2, keepdim=True).clamp_min(1.0)
        tokens = self.input_proj(mean)
        missing = valid_blocks.sum(2) == 0
        tokens = tokens.masked_fill(missing[..., None], 0.0)
        positions = (torch.arange(L // bs, device=x.device) + 1) * bs - 1
        if self.block_learn:
            inner = blocks - mean[..., None, :]
            inner = inner * valid_blocks[..., None]
            tokens = tokens + self.block_inner(inner.reshape(b, L // bs, bs * F))
        return tokens, positions

    def project_week(self, x: torch.Tensor) -> torch.Tensor:
        """Weekly projection shared by the scoring stem and the A2 teacher target.

        Without the P64 residual this is exactly ``input_proj`` (Linear +
        LayerNorm); with it the residual branch is added before the shared
        LayerNorm (runbook §4.1).  Works on any leading shape whose last dim is
        input_dim, so the teacher can encode single [B, N, F] week points.
        """
        if self.weekly_residual is None:
            return self.input_proj(x)
        return self.input_proj[1](self.input_proj[0](x) + self.weekly_residual(x))

    def _forward_hidden(self, x: torch.Tensor,
                        anchor_query_from: int | None = None,
                        modulation: torch.Tensor | None = None) -> torch.Tensor:
        from torch.utils.checkpoint import checkpoint
        positions = None
        if self.block_size and x.shape[1] == self.compress_len:
            x, positions = self._compress(x)
        h = self.project_week(x) if positions is None else x
        if self.weekly_dw is not None:
            # C3 causal depthwise residual on the weekly tokens: only the
            # history side is zero-padded, stride 1, applied before the first
            # block so both the student and the teacher read the same stem.
            signal = F.pad(h.transpose(1, 2), (self.weekly_dw.kernel_size[0] - 1, 0))
            h = h + self.weekly_dw(signal).transpose(1, 2)
        if self.sink_token is not None:
            h = torch.cat((self.sink_token.expand(h.shape[0], -1, -1), h), dim=1)
            if positions is not None:
                positions = torch.cat((positions.new_zeros(1), positions + 1))
        anchor_from = None if anchor_query_from is None else int(anchor_query_from)
        if anchor_from is not None and modulation is not None:
            raise ValueError('market modulation requires the full attention path')
        if anchor_from is not None and self.block_size:
            raise ValueError('anchor query path does not support block compression')
        memory = None
        for index, block in enumerate(self.blocks):
            use_ckpt = getattr(self, 'activation_checkpointing', False) and self.training and torch.is_grad_enabled()
            if anchor_from is not None and index >= anchor_from:
                # Anchor-query path (runbook §4.3): blocks before anchor_from
                # update the full sequence; afterwards the query stays the
                # single latest token [B, 1, d] and K/V stay frozen at the
                # memory (Q0: the stem projection; Q2: the full output of the
                # first anchor_from blocks).
                if memory is None:
                    memory, h = h, h[:, -1:]
                positions = torch.arange(memory.shape[1], device=h.device) if positions is None else positions
                if use_ckpt:
                    h = checkpoint(block.forward_anchor, h, memory, positions,
                                   use_reentrant=False)
                else:
                    h = block.forward_anchor(h, memory, positions)
            else:
                if use_ckpt:
                    h = checkpoint(block, h, positions, modulation, use_reentrant=False)
                else:
                    h = block(h, positions, modulation)
        return self.norm(h)

    def forward(self, x: torch.Tensor, normalize: bool = True,
                return_sequence: bool = False,
                anchor_query_from: int | None = None,
                modulation: torch.Tensor | None = None) -> torch.Tensor:
        if anchor_query_from is not None and return_sequence:
            # return_sequence is the InfoNCE/teacher shape; the anchor path
            # only produces the scoring token, so refuse rather than silently
            # mix the two (runbook §4.3).
            raise ValueError('anchor query path cannot return the full sequence')
        h = self._forward_hidden(x, anchor_query_from=anchor_query_from, modulation=modulation)
        if return_sequence:
            if self.sink_token is not None:
                h = h[:, 1:]
            z = self.embedding(h)
            return F.normalize(z, dim=-1) if normalize else z
        z = self.embedding(h[:, -1])
        return F.normalize(z, dim=-1) if normalize else z


class ConvAttentionEncoder(nn.Module):
    """Attention encoder with a causal local-convolution tokenizer.

    The baseline's pointwise ``Linear(input_dim -> d_model)`` is replaced by
    a causal Conv1d over the time axis plus a pointwise residual, so the
    tokenizer can learn local path shapes (k-week windows) without losing the
    baseline shortcut.  The attention blocks are unchanged.
    """
    backend = 'conv_attn'

    def __init__(self, input_dim: int, d_model: int = 64, embedding_dim: int = 128,
                 n_layers: int = 4, n_heads: int = 4, ffn_mult: int = 3,
                 dropout: float = 0.1, causal: bool = True,
                 conv_kernel: int = 5, **_: object):
        super().__init__()
        self.using_mamba = False
        self.conv_kernel = int(conv_kernel)
        self.conv = nn.Conv1d(input_dim, d_model, kernel_size=self.conv_kernel,
                              padding=self.conv_kernel - 1)
        self.residual = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.blocks = nn.ModuleList(
            _GatedSelfAttentionBlock(d_model, n_heads, ffn_mult, dropout,
                                     causal=causal)
            for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.embedding = nn.Linear(d_model, embedding_dim)

    def _forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        # x [B, L, F].  Symmetric padding k-1 gives L+k-1 outputs; the first
        # L are causal (output t sees inputs t-k+1..t), the trailing k-1
        # outputs would use right padding and are discarded.
        y = self.conv(x.transpose(1, 2))[:, :, :x.shape[1]].transpose(1, 2)
        h = self.input_norm(F.gelu(y) + self.residual(x))
        for block in self.blocks:
            if getattr(self, 'activation_checkpointing', False) and self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                h = checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)
        return self.norm(h)

    def forward(self, x: torch.Tensor, normalize: bool = True,
                return_sequence: bool = False) -> torch.Tensor:
        h = self._forward_hidden(x)
        if return_sequence:
            z = self.embedding(h)
            return F.normalize(z, dim=-1) if normalize else z
        z = self.embedding(h[:, -1])
        return F.normalize(z, dim=-1) if normalize else z


class _RMSNormGated(nn.Module):
    """Mamba2's RMSNormGated: normalise the branch x, then multiply by silu(z).

    Weight shape is [nheads, d_state] (per-head, per-state), broadcast over
    the time axis; eps and no bias match mamba_ssm's implementation.
    """

    def __init__(self, nheads: int, d_state: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(nheads, d_state))
        self.eps = eps

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        # x, z: [batch, time, nheads, headdim]  (the readout contracts N, so
        # the output lives on the P = headdim axis, not on d_state).
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
        return x * F.silu(z)


class _TorchMamba2Full(nn.Module):
    """Full Mamba2 (SSD) block, pure PyTorch, API-compatible with mamba_ssm.Mamba2.

    Unlike :class:`_TorchMamba2` (a light single-head scalar-state variant),
    this keeps the complete architecture: multi-head state with d_state=16
    per head, per-head scalar decay A, shared single-group B/C, causal
    depthwise conv, input-dependent delta with softplus + clamp, and
    RMSNormGated with the silu gate branch.  The recurrence is evaluated in
    its chunked matrix form (SSD dual to masked linear attention), so the
    time axis never enters a Python loop:

        within chunk:  Y_intra = (C Bᵀ ⊙ L) X     with L_ij = exp(cumsum(a)_i - cumsum(a)_j)
        across chunks: states decay by exp(cumsum(a)_end) and accumulate Bᵀ X

    Defaults follow mamba_ssm: d_inner = expand*d_model, nheads = d_inner/headdim,
    ngroups = 1, d_conv = 4, A_log initialised so A ~ U[1, 16], dt bias so
    dt ~ U[0.001, 0.1], D = 1.
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, headdim: int = 64, chunk_size: int = 64, **_):
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_inner = int(expand * d_model)
        if self.d_inner % headdim:
            raise ValueError(f'd_inner {self.d_inner} not divisible by headdim {headdim}')
        self.nheads = self.d_inner // headdim
        self.headdim = int(headdim)
        self.ngroups = 1
        self.chunk_size = int(chunk_size)
        d_in_proj = 2 * self.d_inner + 2 * self.ngroups * d_state + self.nheads
        self.in_proj = nn.Linear(self.d_model, d_in_proj)
        self.conv = nn.Conv1d(self.d_inner + 2 * self.ngroups * d_state,
                              self.d_inner + 2 * self.ngroups * d_state,
                              d_conv, padding=d_conv - 1,
                              groups=self.d_inner + 2 * self.ngroups * d_state, bias=True)
        self.dt_bias = nn.Parameter(torch.empty(self.nheads))
        self.a_log = nn.Parameter(torch.empty(self.nheads))
        self.d_skip = nn.Parameter(torch.ones(self.nheads))
        self.norm = _RMSNormGated(self.nheads, self.headdim)
        self.out_proj = nn.Linear(self.d_inner, self.d_model)
        self.reset_parameters()

    def reset_parameters(self):
        # Match mamba_ssm: A_log = log(A), A ~ U[1, 16]; dt bias so that
        # softplus(dt + dt_bias) spreads over [0.001, 0.1] before training.
        with torch.no_grad():
            a = torch.empty(self.nheads).uniform_(1, 16)
            self.a_log.copy_(a.log())
            dt = torch.exp(torch.empty(self.nheads).uniform_(
                math.log(0.001), math.log(0.1)))
            # Inverse softplus on the desired initial dt.
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def _ssd(self, x, dt, a, b, c):
        # x: [B, T, H, P], dt/a: [B, T, H], b/c: [B, T, G=1, N]
        # SSD state is [H, N, P]; the readout contracts N, so y is [B, T, H, P].
        # ``a`` is the raw per-head A (negative scalar); the cumulative decay
        # uses dA = dt * A exactly as in the official _chunk_cumsum_fwd.
        B, T, H, P = x.shape
        N = b.shape[-1]
        L = self.chunk_size
        pad = (-T) % L
        if pad:
            x = F.pad(x, (0, 0, 0, 0, 0, pad))
            dt = F.pad(dt, (0, 0, 0, pad))
            a = F.pad(a, (0, 0, 0, pad))
            b = F.pad(b, (0, 0, 0, 0, 0, pad))
            c = F.pad(c, (0, 0, 0, 0, 0, pad))
        nc = (T + pad) // L
        x = x.reshape(B, nc, L, H, P)
        dt = dt.reshape(B, nc, L, H)
        a = a.reshape(B, nc, L, H)
        b = b.reshape(B, nc, L, 1, N)
        c = c.reshape(B, nc, L, 1, N)
        xdt = x * dt.unsqueeze(-1)                       # [B, nc, L, H, P]
        a_cum = (a * dt).cumsum(dim=2)                   # dA = dt*A, then inclusive cumsum
        # Decay ratio between any two positions inside the chunk.  Clamp at 0
        # BEFORE exp (as the Triton kernel does): the j > i branch would
        # otherwise overflow to inf and turn into NaN after the causal mask.
        # diff[b, c, i, j, h] = a_cum_i - a_cum_j.  a_cum is [B, nc, L, H], so
        # the i-axis is dim 3 after unsqueeze(3) and the j-axis is dim 2.
        diff = a_cum.unsqueeze(3) - a_cum.unsqueeze(2)   # [B, nc, i, j, H]
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=x.device))
        decay = torch.exp(diff.clamp_max(0.))
        # CB^T per head: [B, nc, i, j, H]; single shared group broadcasts over H.
        cb = torch.einsum('bcin,bcjn->bcij', c[:, :, :, 0], b[:, :, :, 0])
        cb = cb.unsqueeze(-1).expand(-1, -1, -1, -1, H)
        attn = (cb * decay).masked_fill(~causal[None, None, :, :, None], 0.)
        # Intra-chunk readout plus the D skip (per head).  mamba_ssm adds
        # y += D*x before the gated norm; the skip lives on the P axis.
        y_intra = torch.einsum('bcijh,bcjhp->bcihp', attn, xdt)
        y_intra = y_intra + x * self.d_skip.view(1, 1, 1, H, 1)
        # Chunk states: decayed input sums per head/state.
        decay_in = torch.exp(a_cum[:, :, -1:].transpose(2, 3) - a_cum.transpose(2, 3))  # [B, nc, H, L]
        states = torch.einsum('bchl,bclhn,bclhp->bchnp', decay_in,
                              b.expand(-1, -1, -1, H, -1), xdt)
        # Inter-chunk state recurrence: a short loop over chunks (nc = 1 here
        # for T = 40 <= chunk_size, so this is a no-op by default).  The readout
        # needs scale_m = exp(a_cum_i) because prev_states is anchored at the
        # chunk start, exactly as in the Triton kernel's tl.dot(C, states) * scale_m.
        chunk_decay = torch.exp(a_cum[:, :, -1])         # [B, nc, H]
        state = torch.zeros(B, H, N, P, device=x.device, dtype=x.dtype)
        outs = []
        for k in range(nc):
            y_inter = torch.einsum('bcn,bhnp->bchp', c[:, k, :, 0], state)
            y_inter = y_inter * torch.exp(a_cum[:, k]).unsqueeze(-1)
            y = y_intra[:, k] + y_inter
            outs.append(y)
            state = state * chunk_decay[:, k][..., None, None] + states[:, k]
        y = torch.stack(outs, dim=1)                     # [B, nc, L, H, P]
        y = y.reshape(B, nc * L, H, P)[:, :T]
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError('_TorchMamba2Full expects [batch, time, d_model]')
        zxbcdt = self.in_proj(x)
        z, xbc, dt = torch.split(zxbcdt,
                                 [self.d_inner, self.d_inner + 2 * self.ngroups * self.d_state, self.nheads],
                                 dim=-1)
        xbc = self.conv(xbc.transpose(1, 2)).transpose(1, 2)[:, :x.shape[1]]
        xbc = F.silu(xbc)
        x, b, c = torch.split(xbc, [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1)
        B, T, _ = x.shape
        x = x.reshape(B, T, self.nheads, self.headdim)
        b = b.reshape(B, T, self.ngroups, self.d_state)
        c = c.reshape(B, T, self.ngroups, self.d_state)
        dt = F.softplus(dt + self.dt_bias)
        a = -torch.exp(self.a_log)
        y = self._ssd(x, dt, a.expand(B, T, -1), b, c)
        z = z.reshape(B, T, self.nheads, self.headdim)
        y = self.norm(y, z)
        y = y.reshape(B, T, self.d_inner)
        return self.out_proj(y)


def _make_mamba(d_model: int, d_state: int, d_conv: int, expand: int):
    try:
        from mamba_ssm import Mamba2  # type: ignore

        try:
            return Mamba2(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        except TypeError:
            return Mamba2(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand, headdim=32)
    except Exception:
        # Keep the Mamba2 architecture available without CUDA/fused kernels.
        # The encoder exposes ``backend='torch_mamba2'`` for experiment
        # reports, distinguishing this implementation from the legacy conv
        # fallback retained below for backwards compatibility.
        try:
            return _TorchMamba2(d_model=d_model, d_state=d_state,
                                d_conv=d_conv, expand=expand)
        except Exception:
            return None


class MambaEncoder(nn.Module):
    """Encode ``[batch, time, features]`` into an L2-normalised vector."""

    def __init__(self, input_dim: int, d_model: int = 64, embedding_dim: int = 128,
                 n_layers: int = 4, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(input_dim, d_model), nn.LayerNorm(d_model))
        blocks = []
        self.using_mamba = True
        self.backend = "mamba_ssm"
        for _ in range(n_layers):
            mamba = _make_mamba(d_model, d_state, d_conv, expand)
            if mamba is None:
                self.using_mamba = False
                self.backend = "torch_fallback"
                blocks.append(_FallbackBlock(d_model, d_conv + 1, expand=expand))
            else:
                if isinstance(mamba, _TorchMamba2):
                    self.backend = "torch_mamba2"
                blocks.append(mamba)
        # Mixed fused/fallback blocks are possible if a custom Mamba install
        # only supports a subset of layers.  Keep a per-block type flag so a
        # single failed layer cannot silently change residual semantics for
        # every other block.
        self._mamba_block_flags = [not isinstance(b, _FallbackBlock) for b in blocks]
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.embedding = nn.Linear(d_model, embedding_dim)

    def _forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        """Return hidden states at every time step, before the embedding head."""
        h = self.input_proj(x)
        for block, is_mamba in zip(self.blocks, self._mamba_block_flags):
            if getattr(self, 'activation_checkpointing', False) and self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                output = checkpoint(block, h, use_reentrant=False)
            else:
                output = block(h)
            h = h + self.dropout(output) if is_mamba else output
        return self.norm(h)

    def forward(self, x: torch.Tensor, normalize: bool = True,
                return_sequence: bool = False) -> torch.Tensor:
        """Encode a sequence.

        ``return_sequence=True`` is used by multi-positive temporal contrastive
        learning: the j-th future prefix gets its own embedding.  The default
        remains the final-token embedding used for score inference.
        """
        h = self._forward_hidden(x)
        if return_sequence:
            z = self.embedding(h)
            return F.normalize(z, dim=-1) if normalize else z
        z = self.embedding(h[:, -1])
        return F.normalize(z, dim=-1) if normalize else z


class PairRanker(nn.Module):
    """Shared encoder with multiple score heads averaged for ranking."""

    def __init__(self, input_dim: int, n_score_heads: int = 8, **encoder_kwargs):
        super().__init__()
        self.encoder = MambaEncoder(input_dim, **encoder_kwargs)
        dim = encoder_kwargs.get("embedding_dim", 128)
        self.n_score_heads = max(int(n_score_heads), 1)
        self.score = nn.Linear(dim, self.n_score_heads)

    def forward(self, x: torch.Tensor):
        z = self.encoder(x, normalize=True)
        # Each head produces an independent scalar score.  The mean is the
        # score consumed by the ranking loss and by inference/backtesting.
        return z, self.score(z).mean(dim=-1)

    def pair_forward(self, x1: torch.Tensor, x2: torch.Tensor):
        z1, s1 = self(x1)
        z2, s2 = self(x2)
        return z1, z2, s1, s2


def ranknet_loss(score1: torch.Tensor, score2: torch.Tensor, y: torch.Tensor,
                 temperature: float = 1.0, return_mask: bool = False):
    """Stable RankNet loss where ``y`` is -1 or +1."""
    diff = (score1 - score2) / max(float(temperature), 1e-6)
    mask = y.abs() > 0
    loss = F.softplus(-y[mask] * diff[mask]).mean() if mask.any() else diff.sum() * 0.0
    return (loss, mask) if return_mask else loss


def cutoff_pairwise_loss(score: torch.Tensor, long_pairs, short_pairs,
                         temperature: float = 1.0):
    """Rank core tail names against their candidate rings within each date."""
    tau = max(float(temperature), 1e-6)
    side_losses = []
    for pairs, direction in ((long_pairs, 1.0), (short_pairs, -1.0)):
        rows = []
        for row, (core, candidates) in enumerate(pairs):
            if core.numel() == 0 or candidates.numel() == 0:
                continue
            diff = direction * (score[row, core, None] - score[row, candidates][None, :]) / tau
            rows.append(F.softplus(-diff).mean())
        if rows:
            side_losses.append(torch.stack(rows).mean())
    if not side_losses:
        return score.sum() * 0.0
    return torch.stack(side_losses).mean()


def extreme_score_loss(score: torch.Tensor, label: torch.Tensor,
                       temperature: float = 1.0, return_mask: bool = False,
                       top_weight: float = 1.0, bottom_weight: float = 1.0,
                       sample_weight: torch.Tensor | None = None, date_weight=None):
    """Binary logistic loss for a *single-stock* score.

    ``label`` is -1 for the bottom cross-sectional tail and +1 for the top
    tail; zeros are the middle 60% and are ignored.  This is deliberately a
    per-stock objective (there is no pair subtraction as in RankNet), while
    the score remains comparable within each date because labels are formed
    from that date's cross-section.
    """
    mask = label.abs() > 0
    margin = score / max(float(temperature), 1e-6)
    if mask.any():
        per_item = F.softplus(-label[mask] * margin[mask])
        weights = torch.where(label[mask] > 0,
                              torch.as_tensor(float(top_weight), dtype=margin.dtype, device=margin.device),
                              torch.as_tensor(float(bottom_weight), dtype=margin.dtype, device=margin.device))
        if sample_weight is not None:
            weights = weights * torch.broadcast_to(sample_weight.to(score), score.shape)[mask]
        numerator = per_item * weights
        if date_weight is not None:
            numerator = numerator * date_weight[:, None].expand_as(score)[mask]
        loss = numerator.sum() / weights.sum().clamp_min(1e-12)
    else:
        loss = margin.sum() * 0.0
    return (loss, mask) if return_mask else loss


def _soft_rank(x: torch.Tensor, temperature: float = 0.1,
               valid: torch.Tensor | None = None) -> torch.Tensor:
    """Differentiable approximation to the ascending rank of each row.

    ``x`` is ``[..., N]``.  The pairwise sigmoid is inexpensive for the
    weekly cross-sections used by the project (typically 100--200 names) and
    gives a useful gradient to the score head.  A larger temperature makes
    the approximation smoother; it is deliberately separate from the
    InfoNCE temperature.
    """
    tau = max(float(temperature), 1e-4)
    # For a high x_i, more x_j satisfy x_i > x_j, hence a larger rank.
    pair = (x.unsqueeze(-1) - x.unsqueeze(-2)) / tau
    probs = torch.sigmoid(pair)
    if valid is not None:
        # The last axis indexes the item being compared against.  Excluding
        # invalid names here (rather than after summation) avoids changing a
        # valid stock's rank merely because a missing name was filled with 0.
        probs = probs * valid.to(probs.dtype).unsqueeze(-2)
    return probs.sum(dim=-1)


def extreme_return_mask(realized_return, mask=None, fraction=0.1):
    """Select equal-size return tails per date, without using predicted scores."""
    if not 0 < fraction <= 0.5:
        raise ValueError('tail fraction must be in (0, 0.5]')
    valid = torch.isfinite(realized_return)
    if mask is not None:
        valid = valid & mask.bool()
    selected = torch.zeros_like(valid)
    for row in range(len(realized_return)):
        indices = valid[row].nonzero().flatten()
        n = len(indices)
        if n < 2:
            continue
        k = min(max(1, int(n * fraction)), n // 2)
        order = indices[torch.argsort(realized_return[row, indices].detach(), stable=True)]
        selected[row, order[:k]] = True
        selected[row, order[-k:]] = True
    return selected


def rank_ic_loss(score: torch.Tensor, realized_return: torch.Tensor,
                 mask: torch.Tensor | None = None, temperature: float = 0.1,
                 return_ic: bool = False, sample_weight: torch.Tensor | None = None, date_weight=None):
    """Differentiable cross-sectional Spearman/RankIC objective.

    ``score`` and ``realized_return`` may be ``[N]`` or ``[B, N]``.  Each row
    is one date (or week), so ranks are never mixed across dates.  Invalid or
    non-tradable names can be excluded with ``mask``.  The loss is
    ``1 - mean(RankIC)``; maximizing RankIC therefore minimizes this term.
    Rows with fewer than three valid names or zero variance contribute zero.

    This is intentionally a soft-rank Pearson correlation rather than a
    detached metric: gradients flow through the model scores while returns
    remain fixed labels.  ``return_ic=True`` returns ``(loss, mean_ic)`` for
    logging.
    """
    if score.ndim == 1:
        score = score.unsqueeze(0)
        realized_return = realized_return.unsqueeze(0)
        squeezed = True
    elif score.ndim == 2:
        squeezed = False
    else:
        raise ValueError("rank_ic_loss expects score with shape [N] or [B, N]")
    if realized_return.shape != score.shape:
        raise ValueError("score and realized_return must have the same shape")
    valid = torch.isfinite(score) & torch.isfinite(realized_return)
    if mask is not None:
        valid = valid & mask.to(device=score.device, dtype=torch.bool)
    # Masking with the row mean keeps invalid values out of both ranks and the
    # correlation.  The subsequent per-row validity check handles sparse
    # cross-sections without introducing a NaN into the batch loss.
    safe_score = torch.where(valid, score, torch.zeros_like(score))
    safe_ret = torch.where(valid, realized_return, torch.zeros_like(realized_return))
    sr = _soft_rank(safe_score, temperature, valid)
    # A constant zero rank for invalid names must not affect valid ranks.  We
    # re-centre with valid counts below and multiply invalid entries out.
    sr = sr * valid.to(sr.dtype)
    rr = _soft_rank(safe_ret.detach(), temperature, valid).detach() * valid.to(sr.dtype)
    count = valid.sum(-1)
    # Ranks still use the complete valid cross-section. Only the correlation
    # moments are weighted, so low-weight names remain ranking competitors.
    weights = valid.to(score.dtype)
    if sample_weight is not None:
        weights = weights * torch.broadcast_to(sample_weight.to(score), score.shape)
    denom = weights.sum(-1).clamp_min(1e-12)
    sr = sr - ((sr * weights).sum(-1, keepdim=True) / denom.unsqueeze(-1))
    rr = rr - ((rr * weights).sum(-1, keepdim=True) / denom.unsqueeze(-1))
    cov = (sr * rr * weights).sum(-1)
    var_s = (sr.square() * weights).sum(-1)
    var_r = (rr.square() * weights).sum(-1)
    ic = cov / (var_s.mul(var_r).clamp_min(1e-8).sqrt())
    row_ok = (count >= 3) & (var_s > 1e-8) & (var_r > 1e-8)
    ic_safe = torch.where(row_ok, ic, torch.zeros_like(ic))
    n_ok = row_ok.sum()
    mean_ic = ic_safe.sum() / n_ok.clamp_min(1).to(ic_safe.dtype)
    loss = 1.0 - mean_ic
    if date_weight is not None:
        loss = ((1.0 - ic_safe) * row_ok * date_weight).sum() / n_ok.clamp_min(1)
    if return_ic:
        return loss, mean_ic.detach()
    return loss


def block_rank_ic_loss(score: torch.Tensor, realized_return: torch.Tensor,
                       mask: torch.Tensor | None = None, n_blocks: int = 4,
                       temperature: float = 0.1,
                       return_stats: bool = False):
    """Rank scores only *between* return quantile blocks.

    ``realized_return`` is sorted independently for every cross-section and
    split into ``n_blocks`` (four by default).  Pairwise constraints are
    generated only for stocks in different blocks; stocks in the same block
    are deliberately left unconstrained.  This reduces noisy gradients when
    two names have nearly identical realised returns while still teaching
    the score head the coarse top-to-bottom ordering.  Return values are
    detached labels, so no future value enters the model input.

    The loss is a smooth pairwise logistic objective:

    ``softplus(-sign(block_i-block_j) * (score_i-score_j) / temperature)``

    for each valid cross-block pair ``i < j``.  Rows with fewer than two
    valid names contribute zero.  With ``return_stats=True`` the function
    returns ``(loss, {"pair_count": ..., "pair_accuracy": ...})``; the
    default remains a scalar tensor for drop-in use in existing training
    loops.
    """
    if score.ndim == 1:
        score = score.unsqueeze(0)
        realized_return = realized_return.unsqueeze(0)
        squeezed = True
    elif score.ndim == 2:
        squeezed = False
    else:
        raise ValueError("block_rank_ic_loss expects score with shape [N] or [B, N]")
    if realized_return.shape != score.shape:
        raise ValueError("score and realized_return must have the same shape")
    blocks_n = max(int(n_blocks), 2)
    valid = torch.isfinite(score) & torch.isfinite(realized_return)
    if mask is not None:
        valid = valid & mask.to(device=score.device, dtype=torch.bool)

    # Assign labels from detached realised returns.  A small row loop is
    # intentional: cross-sections are at most a few hundred names and this
    # avoids fragile tie handling in a vectorised quantile implementation.
    block = torch.full(score.shape, -1, dtype=torch.long, device=score.device)
    for b in range(score.shape[0]):
        idx = torch.nonzero(valid[b], as_tuple=False).flatten()
        count = int(idx.numel())
        if count < 2:
            continue
        order = torch.argsort(realized_return[b, idx].detach(), descending=False,
                              stable=True)
        # Position based assignment gives balanced blocks even when returns
        # contain ties or the number of names is not divisible by n_blocks.
        positions = torch.empty(count, dtype=torch.long, device=score.device)
        positions[order] = torch.arange(count, device=score.device)
        block[b, idx] = torch.div(positions * blocks_n, count,
                                  rounding_mode="floor").clamp_max(blocks_n - 1)

    # Use one copy of every unordered pair.  Besides avoiding duplicate work,
    # this keeps the reported pair count interpretable (for 100 names split
    # into four equal blocks it is 3,750 cross-block pairs).
    n = score.shape[-1]
    upper = torch.triu(torch.ones((n, n), dtype=torch.bool, device=score.device), diagonal=1)
    bi = block.unsqueeze(-1)
    bj = block.unsqueeze(-2)
    pair_mask = upper.unsqueeze(0) & valid.unsqueeze(-1) & valid.unsqueeze(-2)
    pair_mask = pair_mask & (bi >= 0) & (bj >= 0) & (bi != bj)
    direction = torch.sign((bi - bj).to(score.dtype))
    diff = score.unsqueeze(-1) - score.unsqueeze(-2)
    tau = max(float(temperature), 1e-6)
    pair_count = pair_mask.sum()
    if pair_count.item() == 0:
        loss = score.sum() * 0.0
        accuracy = score.sum().detach() * 0.0
    else:
        margins = direction * diff / tau
        loss = F.softplus(-margins[pair_mask]).mean()
        accuracy = (margins[pair_mask] > 0).to(score.dtype).mean().detach()
    if return_stats:
        stats = {
            "pair_count": float(pair_count.detach().item()),
            "pair_accuracy": float(accuracy.item()),
            "block_count": float(blocks_n),
        }
        return loss, stats
    return loss


# Explicit aliases make the objective discoverable under both terminology
# used in experiment configs and the research notes.
quartile_block_loss = block_rank_ic_loss
block_rank_loss = block_rank_ic_loss


def extreme_label_stats(label: torch.Tensor) -> dict[str, float]:
    """Return positive/negative tail counts and balance diagnostics."""
    x = label.detach().reshape(-1)
    pos = int((x > 0).sum().item())
    neg = int((x < 0).sum().item())
    mid = int((x == 0).sum().item())
    total = pos + neg
    return {
        "positive_count": float(pos),
        "negative_count": float(neg),
        "middle_count": float(mid),
        "negative_to_positive": float(neg / max(pos, 1)),
        "tail_balance": float(min(pos, neg) / max(total, 1)),
    }


@torch.no_grad()
def contrastive_diagnostics(z_query: torch.Tensor, z_key: torch.Tensor,
                            labels: torch.Tensor | None = None) -> dict[str, float]:
    """Measure positive/negative counts and cosine separation for InfoNCE.

    For date-grouped tensors ``[B, N, D]`` positives are diagonal pairs and
    all off-diagonal same-date pairs are negatives.  The returned means make
    it easy to detect an accidental excess of negatives or a representation
    that treats every future window as the same stock.
    """
    q = F.normalize(z_query, dim=-1)
    # For multi-positive keys [B,N,H,D], aggregate diagnostics over horizons
    # while preserving the same-date stock denominator.
    if z_key.ndim == 4 and z_query.ndim == 3:
        vals = [contrastive_diagnostics(q, z_key[:, :, j, :]) for j in range(z_key.shape[2])]
        if not vals:
            return {"positive_pairs": 0.0, "negative_pairs": 0.0,
                    "negative_to_positive": 0.0, "positive_cosine": 0.0,
                    "negative_cosine": 0.0, "hardest_negative_cosine": 0.0}
        out = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
        # Pair counts are additive across independent horizon tasks.
        out["positive_pairs"] = float(sum(v["positive_pairs"] for v in vals))
        out["negative_pairs"] = float(sum(v["negative_pairs"] for v in vals))
        out["negative_to_positive"] = out["negative_pairs"] / max(out["positive_pairs"], 1.0)
        return out
    k = F.normalize(z_key, dim=-1)
    if q.ndim == 3:
        sim = torch.einsum("bnd,bmd->bnm", q, k)
        n = sim.shape[-1]
        eye = torch.eye(n, dtype=torch.bool, device=sim.device).unsqueeze(0).expand(sim.shape[0], -1, -1)
    elif q.ndim == 2:
        sim = q @ k.transpose(0, 1)
        n = sim.shape[0]
        eye = torch.eye(n, dtype=torch.bool, device=sim.device)
    else:
        raise ValueError("contrastive_diagnostics expects [N,D] or [B,N,D]")
    pos = sim[eye]
    neg = sim[~eye]
    out = {
        "positive_pairs": float(pos.numel()),
        "negative_pairs": float(neg.numel()),
        "negative_to_positive": float(neg.numel() / max(pos.numel(), 1)),
        "positive_cosine": float(pos.mean().item()) if pos.numel() else 0.0,
        "negative_cosine": float(neg.mean().item()) if neg.numel() else 0.0,
        "hardest_negative_cosine": float(neg.max().item()) if neg.numel() else 0.0,
    }
    if labels is not None:
        out.update({f"score_{k}": v for k, v in extreme_label_stats(labels).items()})
    return out


def temporal_infonce(z_query: torch.Tensor, z_key: torch.Tensor,
                     temperature: float = 0.1,
                     stock_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Symmetric in-batch contrastive loss for same-stock future windows.

    ``z_query[k]`` and ``z_key[k]`` are the same stock at two separated times;
    other rows in the batch are negatives. The future encoder is the same
    encoder during MVP pretraining, so no future tensor is used at inference.
    """
    # Multi-positive future prefixes: z_key is [B, N, H, D].  Each horizon is
    # treated as a separate positive task and losses are averaged over H, so
    # increasing the number of future views does not silently reweight the
    # whole objective.
    if z_query.ndim == 3 and z_key.ndim == 4:
        b, n, h, _ = z_key.shape
        if n < 2 or h < 1:
            return z_query.sum() * 0.0
        q = F.normalize(z_query, dim=-1)
        k = F.normalize(z_key, dim=-1)
        losses = []
        for j in range(h):
            logits = torch.einsum('bnd,bmd->bnm', q, k[:, :, j, :]) / max(float(temperature), 1e-6)
            labels = torch.arange(n, device=q.device).expand(b, n)
            losses.append(0.5 * (F.cross_entropy(logits.reshape(b*n, n), labels.reshape(-1)) +
                                 F.cross_entropy(logits.transpose(1, 2).reshape(b*n, n), labels.reshape(-1))))
        return torch.stack(losses).mean()

    # For date-grouped batches, dimensions are [batch_dates, stocks, embed].
    # Compute negatives within each date's stock cross-section, so no sample
    # from another date can become a false negative.
    if z_query.ndim == 3:
        b, n, _ = z_query.shape
        if n < 2:
            return z_query.sum() * 0.0
        q = F.normalize(z_query, dim=-1)
        k = F.normalize(z_key, dim=-1)
        logits = torch.einsum('bnd,bmd->bnm', q, k) / max(float(temperature), 1e-6)
        labels = torch.arange(n, device=q.device).expand(b, n)
        return 0.5 * (F.cross_entropy(logits.reshape(b*n, n), labels.reshape(-1)) +
                      F.cross_entropy(logits.transpose(1, 2).reshape(b*n, n), labels.reshape(-1)))
    if z_query.shape[0] < 2:
        return z_query.sum() * 0.0
    q = F.normalize(z_query, dim=-1)
    k = F.normalize(z_key, dim=-1)
    logits = q @ k.transpose(0, 1) / max(float(temperature), 1e-6)
    labels = torch.arange(q.shape[0], device=q.device)
    # A shuffled loader can put two windows of the same stock in one batch.
    # They are not valid negatives: mask those pairs while preserving the
    # diagonal positive.  This keeps the loss focused on temporal identity
    # rather than allowing the model to separate a stock from itself.
    if stock_ids is not None:
        sid = stock_ids.to(logits.device).reshape(-1)
        same = sid[:, None].eq(sid[None, :])
        same.fill_diagonal_(False)
        logits = logits.masked_fill(same, torch.finfo(logits.dtype).min)
        logits_t = logits.transpose(0, 1)
    else:
        logits_t = logits.transpose(0, 1)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits_t, labels))


def group_decorrelation_loss(z: torch.Tensor, group_size: int = 8,
                             balance_weight: float = 0.1, variance_weight: float = 0.1):
    """Penalise covariance between different groups of embedding dimensions.

    The covariance is computed across the batch after centring and scaling,
    while the diagonal is excluded.  Small variance and unbalanced groups are
    softly penalised to avoid the trivial constant-vector solution.
    """
    if z.ndim != 2 or z.shape[0] < 2:
        return z.sum() * 0.0
    n, dim = z.shape
    groups = torch.arange(dim, device=z.device) // max(int(group_size), 1)
    x = z - z.mean(0, keepdim=True)
    std = x.std(0, unbiased=False).clamp_min(1e-4)
    xn = x / std
    cov = xn.T @ xn / max(n - 1, 1)
    different = groups[:, None] != groups[None, :]
    off_group = cov[different]
    decor = (off_group.square().mean() if off_group.numel() else cov.sum() * 0.0)
    group_energy = z.reshape(n, -1, max(int(group_size), 1)).square().mean((0, 2))
    balance = (group_energy - group_energy.mean()).square().mean()
    variance = F.relu(0.05 - std).square().mean()
    return decor + balance_weight * balance + variance_weight * variance


def output_decorrelation_loss(head_scores: torch.Tensor,
                              mask: torch.Tensor | None = None) -> torch.Tensor:
    """Optional ``|offdiag(Corr(s_1, ..., s_K))|_F^2`` objective.

    For [B, N, K], compute a separate K-by-K correlation across N stocks
    for each week, then average the off-diagonal squared Frobenius norms.
    A mask excludes missing labels. Constant heads are stabilized by epsilon;
    this penalty alone does not guarantee non-collapsing or profitable heads.
    """
    if head_scores.ndim < 2:
        raise ValueError("head_scores must have shape [..., n_heads]")
    x = head_scores
    if x.shape[-2] < 2 or x.shape[-1] < 2:
        return x.sum() * 0.0
    valid = torch.isfinite(x).all(-1)
    if mask is not None:
        valid = valid & mask.bool()
    count = valid.sum(-1)
    safe = torch.where(valid.unsqueeze(-1), x, torch.zeros_like(x))
    mean = safe.sum(-2, keepdim=True) / count.clamp_min(1)[..., None, None]
    centered = (safe - mean) * valid.unsqueeze(-1)
    cov = centered.transpose(-2, -1) @ centered / (count-1).clamp_min(1)[..., None, None]
    std = cov.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12).sqrt()
    corr = cov / (std.unsqueeze(-1) * std.unsqueeze(-2)).clamp_min(1e-12)
    offdiag = corr - torch.diag_embed(torch.diagonal(corr, dim1=-2, dim2=-1))
    per_week = offdiag.square().sum(dim=(-2,-1))
    usable = count >= 2
    return torch.where(usable, per_week, torch.zeros_like(per_week)).sum() / usable.sum().clamp_min(1)
