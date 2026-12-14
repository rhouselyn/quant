"""Synthetic numerical contracts; no project data or experiment runs."""
import copy
import importlib.util
import math
from pathlib import Path

import pytest
import torch

SPEC = importlib.util.spec_from_file_location("allocflow_policy", Path(__file__).parents[1] / "scripts/allocflow_policy.py")
p = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(p)
torch.set_num_threads(1)


def inputs(n=7):
    g = torch.Generator().manual_seed(42)
    return torch.randn(2, n, 132, generator=g, dtype=torch.double), torch.randn(2, 2, 132, generator=g, dtype=torch.double)


@pytest.mark.parametrize("n", [1, 7, 10, 20])
def test_bounded_budget_and_teacher(n):
    z = torch.linspace(-1000, 1000, n, dtype=torch.double).repeat(2, 1)
    q = p.bounded_weights(z)
    assert q.dtype == torch.double
    torch.testing.assert_close(q.sum(-1), torch.ones(2, dtype=torch.double), atol=2e-13, rtol=0)
    assert (q >= .5 / n - 1e-14).all() and (q <= 1.5 / n + 1e-14).all()
    torch.testing.assert_close(p.bounded_weights(.25 * p.teacher_latent(q)), q, atol=2e-13, rtol=0)
    for side, cap in [("L", min(1., n / 20)), ("S", .72 * min(1., n / 10))]:
        w = p.decode(z, side)
        torch.testing.assert_close(w.abs().sum(-1), torch.full((2,), cap, dtype=torch.double), atol=2e-13, rtol=0)
        assert (w >= 0).all() if side == "L" else (w <= 0).all()
        assert torch.count_nonzero(p.decode(z, side, gross=0)) == 0


def test_projection_jacobian_and_gross_gradient():
    z = torch.tensor([[-2., -.2, 0., .1, .3, 2.]], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(p.bounded_weights, (z,), atol=1e-7, rtol=1e-5)
    g = torch.tensor([.2], dtype=torch.double, requires_grad=True)
    p.decode(z, "S", g).square().sum().backward()
    assert torch.isfinite(z.grad).all() and torch.isfinite(g.grad).all()


@pytest.mark.parametrize("n", [1, 7, 10, 17, 20])
def test_existing_teacher_roundtrip_under_both_side_decoders(n):
    q = p.bounded_weights(torch.linspace(-4, 4, n, dtype=torch.double)[None])
    latent = p.teacher_latent(q)
    for side, cap in [("L", min(1., n / 20)), ("S", .72 * min(1., n / 10))]:
        actual = p.decode(latent, side)
        torch.testing.assert_close(actual, (1 if side == "L" else -1) * cap * q, atol=2e-13, rtol=0)


def test_short_decode_has_expanded_domain_with_same_gross_and_finite_gradient():
    q = torch.tensor([[.4, .01] + [.59 / 8] * 8], dtype=torch.double)
    # These are valid new actions, but are deliberately not new teacher labels.
    with pytest.raises(ValueError, match="weight bounds"):
        p.teacher_latent(q)
    latent = 4 * (q * q.shape[-1]).log()
    latent = (latent - latent.mean(-1, keepdim=True)).requires_grad_()
    for gross in (None, .36, 0.):
        actual = p.decode(latent, "S", gross=gross)
        cap = .72 if gross is None else gross
        torch.testing.assert_close(actual, -cap * q, atol=2e-13, rtol=0)
        assert (actual <= 0).all()
        torch.testing.assert_close(actual.abs().sum(-1), torch.tensor([cap], dtype=torch.double), atol=2e-13, rtol=0)
    assert q[0, 0] > 1.5 / 10 and q[0, 1] < .5 / 10
    assert torch.autograd.gradcheck(lambda z: p.decode(z, "S"), (latent,), atol=1e-7, rtol=1e-5)
    (p.decode(latent, "S") * torch.arange(10, dtype=torch.double)).sum().backward()
    assert torch.isfinite(latent.grad).all() and latent.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="side budget"):
        p.decode(latent, "S", gross=.721)


def test_long_decode_remains_identical_to_original_bounded_rule():
    for n in (1, 7, 10, 17, 20):
        latent = torch.linspace(-100, 100, n, dtype=torch.double)[None]
        q = p.bounded_weights(.25 * latent)
        for gross in (None, 0., min(1., n / 20) / 2):
            cap = min(1., n / 20) if gross is None else gross
            torch.testing.assert_close(p.decode(latent, "L", gross), q * cap, atol=0, rtol=0)


def test_invalid_portfolios_fail():
    with pytest.raises(ValueError):
        p.bounded_weights(torch.empty(0))
    with pytest.raises(ValueError):
        p.bounded_weights(torch.tensor([math.nan]))
    with pytest.raises(ValueError):
        p.decode(torch.zeros(3), "L", .9)
    with pytest.raises(ValueError):
        p.teacher_latent(torch.tensor([.9, .1]))


def test_head_capacity_double_equivariance_and_stable_noise():
    counts = []
    stock, context = inputs()
    symbols = [f"stock{i}" for i in range(stock.shape[1])]
    order = torch.tensor([6, 1, 4, 0, 3, 2, 5])
    noise = p.stable_noise("2018-01-05T15:00:00+08:00", symbols, 42, "L")
    shuffled = p.stable_noise("2018-01-05T15:00:00+08:00", [symbols[i] for i in order], 42, "L")
    torch.testing.assert_close(shuffled, noise[order], rtol=0, atol=0)
    for kind in ("DET", "GAUSS", "FLOW"):
        torch.manual_seed(123)
        head = p.PolicyHead(kind).double()
        counts.append(sum(x.numel() for x in head.parameters()))
        z = noise.expand(stock.shape[0], -1)
        actual = head(z, .4, stock, context)
        shuffled = head(z[:, order], .4, stock[:, order], context)
        torch.testing.assert_close(shuffled, actual[:, order], atol=1e-12, rtol=1e-12)
        actual.square().mean().backward()
        assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in head.parameters())
        if kind != "FLOW":
            torch.testing.assert_close(head.mean(stock, context), head(torch.zeros_like(z), 0., stock, context))
    assert len(set(counts)) == 1 and counts[0] <= 200000


@pytest.mark.parametrize("kind", ["FLOW", "GAUSS"])
def test_rollout_recompute_kl_and_backward(kind):
    stock, context = inputs()
    head = p.PolicyHead(kind).double()
    ref = copy.deepcopy(head)
    rollout = p.flow_rollout if kind == "FLOW" else p.gaussian_rollout
    states, logdens = rollout(head, stock, context, torch.Generator().manual_seed(9))
    assert states.shape == (2, 5 if kind == "FLOW" else 2, 7)
    assert not states.requires_grad and not logdens.requires_grad
    torch.testing.assert_close(p.recompute(head, states, stock, context), logdens, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(p.reference_kl(head, ref, states, stock, context), torch.zeros_like(logdens), atol=0, rtol=0)
    with torch.no_grad():
        head.output.bias.add_(.3)
    kl = p.reference_kl(head, ref, states, stock, context)
    assert (kl > 0).all()
    (p.recompute(head, states, stock, context).mean() + kl.mean()).backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in head.parameters())
    assert all(x.grad is None for x in ref.parameters())
    again, _ = rollout(ref, stock, context, torch.Generator().manual_seed(9))
    torch.testing.assert_close(again, states, atol=0, rtol=0)


def test_appendix_transition_formula_and_full_variance_kl():
    class Constant:
        kind = "FLOW"
        def __init__(self, value):
            self.value = value
        def __call__(self, z, t, stock, context):
            return torch.full_like(z, self.value)
    stock, context = inputs()
    z = torch.ones(2, 7, dtype=torch.double)
    head, ref = Constant(2.), Constant(1.)
    mean, variance = p._transition(head, z, 0, 4, stock, context)
    torch.testing.assert_close(mean, torch.full_like(z, 1 - .49 * .5 + .5))
    assert variance == pytest.approx(.49)
    states = z.unsqueeze(1).expand(-1, 5, -1)
    kl = p.reference_kl(head, ref, states, stock, context)
    expected = []
    for k in range(4):
        t, dt, s = k / 4, .25, 1 - k / 4
        gamma2 = .49 * s / (t if k else dt)
        difference = (1 + gamma2 * t / (2 * s)) * dt
        expected.append(difference ** 2 / (2 * gamma2 * dt))
    torch.testing.assert_close(kl, torch.tensor(expected, dtype=torch.double).expand(2, -1))


def test_four_step_euler_and_permuted_deployment():
    stock, context = inputs()
    head = p.PolicyHead("FLOW").double()
    noise = torch.randn(2, 7, dtype=torch.double)
    expected = noise
    for k in range(4):
        expected = expected + head(expected, k / 4, stock, context) / 4
    actual = p.euler(head, noise, stock, context)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    order = torch.arange(6, -1, -1)
    shuffled = p.euler(head, noise[:, order], stock[:, order], context)
    torch.testing.assert_close(shuffled, actual[:, order], atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("kind", ["DET", "GAUSS", "FLOW"])
def test_imitation_loss_is_finite_and_differentiable(kind):
    stock, context = inputs()
    head = p.PolicyHead(kind).double()
    q = p.bounded_weights(torch.randn(2, 7, dtype=torch.double))
    loss = p.imitation_loss(head, p.teacher_latent(q), stock, context, "S", torch.Generator().manual_seed(42))
    assert torch.isfinite(loss)
    loss.backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in head.parameters())


def test_float_head_accepts_double_teacher_latent():
    stock, context = inputs()
    head = p.PolicyHead("FLOW")
    target = p.teacher_latent(torch.full((2, 7), 1 / 7, dtype=torch.double))
    loss = p.imitation_loss(head, target, stock.float(), context.float(), "L", torch.Generator().manual_seed(42))
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(x.grad).all() for x in head.parameters())


@pytest.mark.parametrize("kind", ["DET", "GAUSS", "FLOW"])
def test_packed_imitation_matches_per_example_loss_gradient_and_draw_order(kind):
    stock, context = inputs()
    torch.manual_seed(17)
    head = p.PolicyHead(kind).double()
    twin = copy.deepcopy(head)
    target = p.teacher_latent(p.bounded_weights(torch.randn(2, 7, dtype=torch.double) * .2))
    gen = torch.Generator().manual_seed(29)
    pieces = [p.imitation_loss(head, target[i:i+1], stock[i:i+1], context[i:i+1], "S", gen) for i in range(2)]
    single = torch.stack(pieces).mean()
    gen2 = torch.Generator().manual_seed(29)
    kwargs = {}
    if kind == "FLOW":
        noise, times = [], []
        for i in range(2):
            noise.append(torch.randn(1, 7, generator=gen2, dtype=torch.double))
            times.append(.999 * torch.rand(1, generator=gen2, dtype=torch.double))
        kwargs = dict(flow_noise=torch.cat(noise), flow_time=torch.cat(times))
    packed = p.imitation_loss(twin, target, stock, context, "S", gen2, **kwargs)
    torch.testing.assert_close(single, packed, atol=1e-12, rtol=1e-12)
    single.backward(); packed.backward()
    for a, b in zip(head.parameters(), twin.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-10, rtol=1e-9)
    assert torch.equal(gen.get_state(), gen2.get_state())
