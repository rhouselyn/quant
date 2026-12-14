"""Weekly set refiner and feature-wise Dynamic Tanh."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class DynamicTanh(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor([.5]))
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return torch.tanh(self.alpha * x) * self.weight + self.bias


class SquaredReLU(nn.Module):
    def forward(self, x):
        return F.relu(x).square()


def replace_layernorm(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.LayerNorm):
            replacement = DynamicTanh(child.normalized_shape[0])
            with torch.no_grad():
                replacement.weight.copy_(child.weight)
                replacement.bias.copy_(child.bias)
            setattr(module, name, replacement)
        else:
            replace_layernorm(child)


class _Entmax15(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits):
        x = (logits - logits.max(-1, keepdim=True).values) / 2
        lo, hi = x[..., :1] * 0 - 1, x[..., :1] * 0
        for _ in range(40):
            tau = (lo + hi) / 2
            mass = (x-tau).clamp_min(0).square().sum(-1, keepdim=True)
            lo, hi = torch.where(mass > 1, tau, lo), torch.where(mass > 1, hi, tau)
        p = (x-(lo+hi)/2).clamp_min(0).square()
        ctx.save_for_backward(p)
        return p

    @staticmethod
    def backward(ctx, grad):
        root = ctx.saved_tensors[0].sqrt()
        weighted = grad * root
        return weighted - root * weighted.sum(-1, keepdim=True) / root.sum(-1, keepdim=True)


def entmax15(logits):
    """Alpha=1.5 map, bisection threshold and implicit active-support gradient."""
    return _Entmax15.apply(logits)


class CrossSectionRefiner(nn.Module):
    def __init__(self, dim=128, mapping='softmax', dropout=.1, date_chunk=4):
        super().__init__()
        if dim % 4 or mapping not in ('self', 'softmax', 'entmax15', 'entmax15_signmag'):
            raise ValueError('invalid cross-sectional dimensions/mapping')
        self.mapping, self.heads, self.chunk = mapping, 4, date_chunk
        self.signmag = mapping == 'entmax15_signmag'
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        if mapping == 'self':
            self.local = nn.Sequential(nn.Linear(dim, 2*dim), nn.GELU(), nn.Linear(2*dim, dim))
        else:
            self.qkv = nn.Linear(dim, 3*dim)
            self.out = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2*dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2*dim, dim))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(dim, 2 if self.signmag else 1)
        nn.init.normal_(self.head.weight, std=.001)
        nn.init.zeros_(self.head.bias)
        self.gain = nn.Parameter(torch.tensor(.1))

    def forward(self, z, available):
        if z.ndim != 3 or available.shape != z.shape[:2] or available.dtype != torch.bool:
            raise ValueError('expected z[B,N,D] and boolean available[B,N]')
        if self.chunk and len(z) > self.chunk:
            return torch.cat([self(a, b) for a, b in zip(z.split(self.chunk), available.split(self.chunk))])
        # Ensure even an entirely empty date has a finite attention row.
        safe = available.clone()
        safe[~safe.any(-1), 0] = True
        clean = z.masked_fill(~available[..., None], 0)
        x = self.norm1(clean)
        if self.mapping == 'self':
            update = self.local(x)
        else:
            b, n, d = x.shape
            q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d//self.heads).permute(2, 0, 3, 1, 4).unbind(0)
            logits = (q @ k.transpose(-1, -2)) / math.sqrt(d//self.heads)
            logits = logits.masked_fill(~safe[:, None, None, :], -1e9)
            weights = logits.softmax(-1) if self.mapping == 'softmax' else entmax15(logits)
            update = self.out((self.drop(weights) @ v).transpose(1, 2).reshape(b, n, d))
        h = clean + self.drop(update)
        h = h + self.drop(self.ffn(self.norm2(h)))
        score = self.head(h-clean)
        delta = (torch.tanh(score[..., 0]) * F.softplus(score[..., 1])
                 if self.signmag else score.squeeze(-1))
        delta = self.gain * delta
        return delta.masked_fill(~available | (available.sum(-1, keepdim=True) < 2), 0)


def configure(model, cfg):
    norm = cfg.get('stock_norm_variant', 'layernorm')
    mapping = cfg.get('financial_cs_mapping', 'none')
    industry_gain = float(cfg.get('financial_cs_industry_gain', 0.))
    if norm not in ('layernorm', 'dyt_ln') or mapping not in ('none', 'self', 'softmax', 'entmax15', 'entmax15_signmag'):
        raise ValueError('unsupported first-stage norm/mapping')
    if not 0 <= industry_gain <= 1 or (mapping == 'none' and industry_gain):
        raise ValueError('invalid financial_cs_industry_gain')
    model.cs_industry_gain = industry_gain
    if norm == 'dyt_ln':
        replace_layernorm(model)
    if mapping != 'none':
        with torch.random.fork_rng(devices=[]):
            model.cs_refiner = CrossSectionRefiner(cfg['embedding_dim'], mapping, cfg.get('dropout', .1))
    return model
