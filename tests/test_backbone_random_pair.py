import torch
from test_training_resume import tiny_training, assert_tree_equal
from quant_mvp import hierarchy_engine as engine
from quant_mvp.hierarchy import HierarchicalRanker
from quant_mvp.hierarchy_engine import random_pair_loss


def test_uniform_nonself_pair_two_names_and_private_rng():
    scores = torch.tensor([[1., -1.]], requires_grad=True)
    target = torch.tensor([[.1, -.1]])
    state = torch.get_rng_state().clone()
    loss = random_pair_loss(scores, target, torch.ones_like(scores, dtype=torch.bool),
                            seed=42, date_indices=[123], epoch=0)
    torch.testing.assert_close(loss, torch.nn.functional.softplus(torch.tensor(-2.)))
    assert torch.equal(state, torch.get_rng_state())
    loss.backward()
    assert scores.grad[0, 0] < 0 and scores.grad[0, 1] > 0


def test_equal_empty_mask_and_date_equal_reduction():
    scores = torch.tensor([[1., -1., 3.], [2., -2., 4.]], requires_grad=True)
    target = torch.tensor([[.1, -.1, float('nan')], [.2, -.2, 0.]])
    mask = torch.tensor([[True, True, False], [True, True, True]])
    args = dict(seed=42, epoch=2)
    batch = random_pair_loss(scores, target, mask, date_indices=[3, 4], **args)
    separate = [random_pair_loss(scores[i:i+1], target[i:i+1], mask[i:i+1],
                                 date_indices=[3+i], **args) for i in range(2)]
    torch.testing.assert_close(batch, torch.stack(separate).mean())
    for valid, values in [(mask & False, target), (mask, torch.zeros_like(target))]:
        zero = random_pair_loss(scores, values, valid, date_indices=[3, 4], **args)
        assert zero.item() == 0 and zero.requires_grad
    batch.backward()
    assert scores.grad[0, 2] == 0


def test_pair_gradient_reaches_real_backbone_and_score_head():
    torch.manual_seed(42)
    cfg = dict(n_features=4, d_model=8, embedding_dim=8, n_layers=1, dropout=0.,
               attention_heads=2, global_layers=1, encoder_chunk_size=4, market_features=6,
               temporal_encoder='attn', temporal_heads=2, lookback=6)
    model = HierarchicalRanker(cfg, torch.tensor([0, 0, 1, 1]))
    windows = torch.randn(1, 4, 6, 4)
    available = torch.ones(1, 4, dtype=torch.bool)
    _, _, scores, _ = model(windows, None, torch.randn(1, 6), available)
    loss = random_pair_loss(scores, torch.tensor([[.2, -.1, .1, -.2]]), available,
                            seed=42, date_indices=[9], epoch=0)
    loss.backward()
    assert model.score.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in model.temporal.parameters())


def test_disabled_pair_is_exactly_legacy_training(tiny_training, tmp_path, monkeypatch):
    cfg, _ = tiny_training
    cfg['epochs'] = 1
    def forbidden(*args, **kwargs):
        raise AssertionError('Disabled pair loss must never sample')
    monkeypatch.setattr(engine, 'random_pair_loss', forbidden)
    engine.train(cfg, tmp_path/'default', defer_test=True, device='cpu')
    engine.train(dict(cfg, random_pair_weight=0.), tmp_path/'zero', defer_test=True, device='cpu')
    a, b = [torch.load(tmp_path/name/'training_state.pt', weights_only=True)
            for name in ['default', 'zero']]
    for key in ['model', 'optimizer', 'teacher', 'torch_rng', 'numpy_rng', 'python_rng']:
        assert_tree_equal(a[key], b[key])
