"""Small frozen-encoder policy heads and AllocFlow transition arithmetic.

This module has no data access or training entry point. All portfolios have a
single unpadded asset axis; callers preserve the preselected roster.
"""
import hashlib
import json
import math

import torch
from torch import nn
from torch.nn import functional as F


class _BoundedWeights(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, lower, upper):
        x = logits.double()
        n = x.shape[-1]
        lo_bound, hi_bound = lower / n, upper / n
        x = x - x.amax(dim=-1, keepdim=True)
        lo = x.amin(dim=-1, keepdim=True) - math.log(hi_bound)
        hi = x.amax(dim=-1, keepdim=True) - math.log(lo_bound)
        for _ in range(100):
            mid = (lo + hi) / 2
            q = (x - mid).clamp(math.log(lo_bound), math.log(hi_bound)).exp()
            excess = q.sum(-1, keepdim=True) > 1
            lo = torch.where(excess, mid, lo)
            hi = torch.where(excess, hi, mid)
        raw = x - (lo + hi) / 2
        q = raw.clamp(math.log(lo_bound), math.log(hi_bound)).exp()
        active = (raw > math.log(lo_bound)) & (raw < math.log(hi_bound))
        ctx.save_for_backward(q, active)
        ctx.input_dtype = logits.dtype
        return q

    @staticmethod
    def backward(ctx, grad):
        q, active = ctx.saved_tensors
        free = q * active
        mass = free.sum(-1, keepdim=True)
        average = (grad * free).sum(-1, keepdim=True) / mass.clamp_min(1e-300)
        return (free * (grad - average)).to(ctx.input_dtype), None, None


def bounded_weights(logits, lower=.5, upper=1.5):
    """Return float64 bounded simplex weights, with an active-set Jacobian."""
    if not logits.is_floating_point() or logits.ndim < 1 or logits.shape[-1] < 1:
        raise ValueError("logits need a nonempty floating point asset axis")
    if not torch.isfinite(logits).all() or not 0 < lower <= 1 <= upper:
        raise ValueError("finite logits and feasible positive bounds required")
    return _BoundedWeights.apply(logits, float(lower), float(upper))


def decode(z, side, gross=None):
    """Decode latent actions to signed weights under the fixed side budget."""
    if side not in ("L", "S"):
        raise ValueError("side must be L or S")
    n = z.shape[-1]
    q = bounded_weights(.25 * z, lower=1e-6, upper=n) if side == "S" else bounded_weights(.25 * z)
    cap = min(1., n / 20) if side == "L" else .72 * min(1., n / 10)
    g = q.new_tensor(cap) if gross is None else torch.as_tensor(gross, dtype=q.dtype, device=q.device)
    if not torch.isfinite(g).all() or (g < 0).any() or (g > cap).any():
        raise ValueError("gross must be finite and within the side budget")
    if g.ndim == q.ndim - 1:
        g = g.unsqueeze(-1)
    if g.ndim and g.shape[-1] != 1:
        raise ValueError("gross must be scalar or one value per portfolio")
    return q * g * (1 if side == "L" else -1)


def teacher_latent(q):
    """Invert a feasible bounded teacher portfolio into centered latent space."""
    if q.ndim < 1 or q.shape[-1] < 1 or not torch.isfinite(q).all() or (q <= 0).any():
        raise ValueError("teacher proportions must be positive and finite")
    q = q.double()
    if not torch.allclose(q.sum(-1), torch.ones_like(q.sum(-1)), atol=1e-10, rtol=0):
        raise ValueError("teacher proportions must sum to one")
    n = q.shape[-1]
    if (q < .5 / n - 1e-12).any() or (q > 1.5 / n + 1e-12).any():
        raise ValueError("teacher proportions violate the weight bounds")
    z = 4 * (q * n).log()
    return z - z.mean(-1, keepdim=True)


class PolicyHead(nn.Module):
    """Identical-capacity DET, GAUSS and FLOW heads without asset IDs."""
    def __init__(self, kind, stock_dim=132, context_dim=132):
        super().__init__()
        if kind not in ("DET", "GAUSS", "FLOW"):
            raise ValueError("unknown action kernel")
        self.kind = kind
        self.stock = nn.Linear(stock_dim + 1, 64)
        self.context = nn.Linear(context_dim, 64)
        self.time = nn.Sequential(nn.Linear(1, 64), nn.GELU(), nn.Linear(64, 64))
        layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0., activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.output = nn.Linear(64, 1)

    def forward(self, z, t, stock, context):
        if stock.ndim != 3 or z.shape != stock.shape[:2]:
            raise ValueError("stock must be [B,N,D] and z [B,N]")
        if context.ndim == 2:
            context = context.unsqueeze(1)
        if context.ndim != 3 or context.shape[0] != stock.shape[0]:
            raise ValueError("context must be [B,D] or [B,C,D]")
        time = torch.as_tensor(t, dtype=stock.dtype, device=stock.device)
        time = time.expand(stock.shape[0]).reshape(-1, 1) if time.ndim == 0 else time.reshape(-1, 1)
        if time.shape[0] != stock.shape[0]:
            raise ValueError("time must be scalar or one value per portfolio")
        token = self.stock(torch.cat((stock, z.unsqueeze(-1)), -1))
        joined = torch.cat((token, self.context(context)), 1) + self.time(time).unsqueeze(1)
        return self.output(self.encoder(joined)[:, :z.shape[1]]).squeeze(-1)

    def mean(self, stock, context):
        """DET output / fixed-sigma Gaussian mean, with no latent conditioning."""
        return self(stock.new_zeros(stock.shape[:2]), 0., stock, context)


def _check_k(K):
    if not isinstance(K, int) or K < 1:
        raise ValueError("K must be a positive integer")


def _transition(head, z, k, K, stock, context):
    # AllocFlow Appendix B.3 (12)-(14); every evaluated time is strictly < 1.
    t, dt = k / K, 1 / K
    s, d = 1 - t, (k / K if k else dt)
    gamma2 = .7 ** 2 * s / d
    velocity = head(z, t, stock, context)
    mean = z * (1 - gamma2 * dt / (2 * s)) + velocity * (1 + gamma2 * t / (2 * s)) * dt
    return mean, gamma2 * dt


def _log_density(value, mean, variance):
    return (-.5 * ((value - mean).square() / variance + math.log(2 * math.pi * variance))).mean(-1)


@torch.no_grad()
def flow_rollout(head, stock, context, generator, K=4):
    """Sample detached flow states [B,K+1,N] and per-dimension logdens [B,K]."""
    _check_k(K)
    if head.kind != "FLOW":
        raise ValueError("flow_rollout requires FLOW")
    z = torch.randn(stock.shape[:2], dtype=stock.dtype, device=stock.device, generator=generator)
    states, logdens = [z], []
    for k in range(K):
        mean, variance = _transition(head, z, k, K, stock, context)
        z = mean + math.sqrt(variance) * torch.randn(z.shape, dtype=z.dtype, device=z.device, generator=generator)
        states.append(z)
        logdens.append(_log_density(z, mean, variance))
    return torch.stack(states, 1), torch.stack(logdens, 1)


@torch.no_grad()
def gaussian_rollout(head, stock, context, generator):
    """One unit-variance Gaussian action; same state/logdensity axes as flow."""
    if head.kind != "GAUSS":
        raise ValueError("gaussian_rollout requires GAUSS")
    mean = head.mean(stock, context)
    value = mean + torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
    return torch.stack((torch.zeros_like(value), value), 1), _log_density(value, mean, 1.).unsqueeze(1)


def recompute(head, states, stock, context):
    """Recompute sampled action logdens, with rollout states detached."""
    states = states.detach()
    if head.kind == "GAUSS":
        if states.shape[1] != 2:
            raise ValueError("Gaussian states must have one transition")
        return _log_density(states[:, 1], head.mean(stock, context), 1.).unsqueeze(1)
    if head.kind != "FLOW" or states.ndim != 3 or states.shape[1] < 2:
        raise ValueError("FLOW states must be [B,K+1,N]")
    K = states.shape[1] - 1
    return torch.stack([_log_density(states[:, k + 1], *_transition(head, states[:, k], k, K, stock, context))
                        for k in range(K)], 1)


def reference_kl(head, ref, states, stock, context):
    """Current-to-reference per-dimension KL using full transition variance."""
    if head.kind != ref.kind or head.kind not in ("FLOW", "GAUSS"):
        raise ValueError("reference and policy need the same stochastic kernel")
    states = states.detach()
    K = states.shape[1] - 1
    _check_k(K)
    if head.kind == "GAUSS":
        if K != 1:
            raise ValueError("Gaussian states must have one transition")
        with torch.no_grad():
            reference = ref.mean(stock, context)
        return (.5 * (head.mean(stock, context) - reference).square().mean(-1)).unsqueeze(1)
    terms = []
    for k in range(K):
        mean, variance = _transition(head, states[:, k], k, K, stock, context)
        with torch.no_grad():
            reference, _ = _transition(ref, states[:, k], k, K, stock, context)
        terms.append((mean - reference).square().mean(-1) / (2 * variance))
    return torch.stack(terms, 1)


def euler(head, noise, stock, context, K=4):
    """Deterministic FLOW deployment from a caller-supplied stable noise draw."""
    _check_k(K)
    if head.kind != "FLOW":
        raise ValueError("euler requires FLOW")
    z = noise
    for k in range(K):
        z = z + head(z, k / K, stock, context) / K
    return z


def stable_noise(decision, symbols, head_seed, side):
    """CPU float64 per-symbol normals invariant to asset ordering or hash seed."""
    if side not in ("L", "S"):
        raise ValueError("side must be L or S")
    values = []
    for symbol in symbols:
        key = json.dumps(["allocflow-transfer-small-v1", str(decision), str(symbol), int(head_seed), side],
                         ensure_ascii=False, separators=(",", ":")).encode("utf8")
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") & ((1 << 63) - 1)
        values.append(torch.randn((), dtype=torch.float64, generator=torch.Generator().manual_seed(seed)))
    return torch.stack(values) if values else torch.empty(0, dtype=torch.float64)


def imitation_loss(head, target, stock, context, side, generator, *, flow_noise=None, flow_time=None):
    """Registered IL latent loss plus percentage-point Huber weight/gross terms."""
    target = target.detach().to(dtype=stock.dtype, device=stock.device)
    if head.kind == "FLOW":
        if (flow_noise is None) != (flow_time is None):
            raise ValueError("provide both fixed flow draws or neither")
        noise = (torch.randn(target.shape, dtype=target.dtype, device=target.device, generator=generator)
                 if flow_noise is None else flow_noise.to(target))
        t = (.999 * torch.rand(target.shape[0], dtype=target.dtype, device=target.device, generator=generator)
             if flow_time is None else flow_time.to(target))
        if noise.shape != target.shape or t.shape != target.shape[:1]:
            raise ValueError("flow draw shape differs from the imitation batch")
        x = (1 - t[:, None]) * noise + t[:, None] * target
        velocity = head(x, t, stock, context)
        latent_loss = F.mse_loss(velocity, target - noise)
        endpoint = x + (1 - t[:, None]) * velocity
    else:
        endpoint = head.mean(stock, context)
        latent_loss = F.mse_loss(endpoint, target)
    weights, teacher = decode(endpoint, side), decode(target, side)
    weight_loss = F.huber_loss(100 * weights, 100 * teacher, delta=1.)
    gross_loss = F.huber_loss(100 * weights.abs().sum(-1), 100 * teacher.abs().sum(-1), delta=1.)
    return latent_loss + .5 * weight_loss + .1 * gross_loss
