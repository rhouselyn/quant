import pytest
import torch

from quant_mvp.multiview_bridge import MultiViewBridge


def inputs(batch=2):
    return (torch.randn(batch, 50, 2, 512),
            torch.randn(batch, 50, 6, 2, 768),
            torch.randn(batch, 50, 30))


def activate_readout(model):
    with torch.no_grad():
        model.readout[-1].weight.normal_(std=.03)


def test_zero_residual_preserves_baseline_and_detaches_it():
    torch.manual_seed(42)
    model = MultiViewBridge(residual=True).eval()
    x = inputs()
    baseline = torch.tensor([-.000432, .15], requires_grad=True)
    result = model(*x, base_logit=baseline)
    torch.testing.assert_close(result, baseline, atol=0, rtol=0)
    result.sum().backward()
    assert baseline.grad is None
    activate_readout(model)
    assert bool(((model(*x, base_logit=baseline)-baseline).abs() <= .5).all())


def test_last_layer_learns_first_then_adapters_and_queries_learn():
    torch.manual_seed(43)
    model = MultiViewBridge(residual=True, dropout=0.)
    x = inputs()
    baseline = torch.tensor([-.1, .2])
    target = torch.tensor([1., 0.])
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    initial = model.chronos_adapter[1].weight.detach().clone()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(*x, base_logit=baseline), target)
    loss.backward()
    assert model.readout[-1].weight.grad.abs().sum() > 0
    assert model.chronos_adapter[1].weight.grad.abs().sum() == 0
    opt.step()
    opt.zero_grad()
    torch.nn.functional.binary_cross_entropy_with_logits(model(*x, base_logit=baseline), target).backward()
    assert model.chronos_adapter[1].weight.grad.abs().sum() > 0
    assert model.kronos_adapter[1].weight.grad.abs().sum() > 0
    assert model.queries.grad.abs().sum() > 0
    opt.step()
    assert not torch.equal(initial, model.chronos_adapter[1].weight)


def test_zero_queries_match_mean_pooling_with_same_initialization():
    torch.manual_seed(44)
    query = MultiViewBridge(pool='query').eval()
    torch.manual_seed(44)
    mean = MultiViewBridge(pool='mean').eval()
    activate_readout(query)
    mean.load_state_dict(query.state_dict())
    x = inputs()
    torch.testing.assert_close(query(*x), mean(*x), atol=2e-7, rtol=1e-6)


@pytest.mark.parametrize('pool', ['query', 'mean'])
def test_stock_permutation_inside_each_leg_preserves_output(pool):
    torch.manual_seed(45)
    model = MultiViewBridge(pool=pool).eval()
    activate_readout(model)
    with torch.no_grad():
        model.queries.normal_(std=.2)
    x = inputs()
    order = torch.cat((torch.randperm(40), 40+torch.randperm(10)))
    torch.testing.assert_close(model(*x), model(*(value[:, order] for value in x)), atol=2e-7, rtol=1e-6)


def test_chronos_channel_adapter_is_shared_and_state_only_skips_embeddings():
    model = MultiViewBridge()
    linear = model.chronos_adapter[1]
    assert linear.weight.shape == (64, 768)
    assert sum(p.numel() for p in model.chronos_adapter.parameters()) == 57792
    assert not isinstance(model.chronos_adapter, torch.nn.ModuleList)
    k, c, state = inputs()
    state_only = MultiViewBridge(use_embeddings=False).eval()
    activate_readout(state_only)
    torch.testing.assert_close(state_only(None, None, state), state_only(k*100, c-500, state), atol=0, rtol=0)
    state_only(None, None, state).sum().backward()
    assert state_only.chronos_adapter[1].weight.grad is None
    assert state_only.state_adapter[0].weight.grad.abs().sum() > 0


def test_state_ablation_has_no_state_information_and_keeps_parameter_count():
    torch.manual_seed(46)
    model = MultiViewBridge(use_state=False).eval()
    activate_readout(model)
    k, c, state = inputs()
    torch.testing.assert_close(model(k, c, state), model(k, c, state*100+999), atol=0, rtol=0)
    full = MultiViewBridge()
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in full.parameters())


@pytest.mark.parametrize('bad', ['state_shape', 'kronos_shape', 'chronos_shape', 'state_nan', 'kronos_inf', 'chronos_nan', 'baseline_shape', 'baseline_nan'])
def test_invalid_inputs_are_rejected(bad):
    k, c, state = inputs()
    baseline = torch.zeros(2)
    if bad == 'state_shape':
        state = state[:, :49]
    elif bad == 'kronos_shape':
        k = k[..., :511]
    elif bad == 'chronos_shape':
        c = c[:, :, :5]
    elif bad == 'state_nan':
        state[0, 0, 0] = torch.nan
    elif bad == 'kronos_inf':
        k[0, 0, 0, 0] = torch.inf
    elif bad == 'chronos_nan':
        c[0, 0, 0, 0, 0] = torch.nan
    elif bad == 'baseline_shape':
        baseline = baseline[:, None]
    elif bad == 'baseline_nan':
        baseline[0] = torch.nan
    with pytest.raises(ValueError):
        MultiViewBridge(residual=True)(k, c, state, baseline)


def test_unknown_pool_is_rejected():
    with pytest.raises(ValueError, match='Unknown pooling'):
        MultiViewBridge(pool='max')
