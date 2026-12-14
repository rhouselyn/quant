import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from attention_followup import LegPool
from quant_mvp.projected_leg_pool import ProjectedLegPool


def test_identity_adapter_and_original_initialization():
    torch.manual_seed(42)
    original = LegPool(False)
    torch.manual_seed(42)
    adapted = ProjectedLegPool(LegPool(False), 128, identity=True)
    x = torch.randn(4, 50, 129)
    torch.testing.assert_close(original(x), adapted(x), atol=0, rtol=0)
    for name, value in original.state_dict().items():
        torch.testing.assert_close(value, adapted.core.state_dict()[name], atol=0, rtol=0)


def test_external_adapter_learns_then_freezes_with_original_projection():
    torch.manual_seed(44)
    model = ProjectedLegPool(LegPool(False), 512)
    x = torch.randn(3, 50, 513)
    x[..., -1] = torch.tensor([.5] * 40 + [-2.] * 10)
    opt = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.01)
    initial = model.adapter.weight.detach().clone()
    model(x).sum().backward()
    opt.step()
    assert not torch.equal(initial, model.adapter.weight)
    model.freeze_input()
    frozen = {k: v.clone() for k, v in model.state_dict().items() if k.startswith(('adapter.', 'core.proj.'))}
    output = model.core.output.weight.detach().clone()
    opt.zero_grad()
    model(x).sum().backward()
    opt.step()
    for name, value in frozen.items():
        torch.testing.assert_close(model.state_dict()[name], value, atol=0, rtol=0)
    assert not torch.equal(output, model.core.output.weight)
    order = torch.cat((torch.randperm(40), 40 + torch.randperm(10)))
    torch.testing.assert_close(model(x), model(x[:, order]), atol=1e-6, rtol=1e-6)
