"""Direction from the very two rosters being compared, with no post-training selection."""
from pathlib import Path

import numpy as np
import torch

from legacy_training_check import LegPool, commit, signature

ARMS = ('SIGN20','SIZE20')


class PairReadout(LegPool):
    def pooled(self, x):
        if x.ndim != 3 or x.shape[1:] != (30, 32):
            raise ValueError('20 long and 10 short representations required')
        return torch.stack((x[:, :20].mean(1), x[:, 20:].mean(1)), dim=1)

    def components(self, x):
        p = self.norm(self.pooled(self.proj(x)))
        hidden = self.final_norm(p + self.ffn(p))
        return (hidden * self.output.weight.reshape(2, 32)).sum(2), self.output.bias.item()


def targets(gap):
    gap = np.asarray(gap, dtype=np.float64)
    if gap.ndim != 1 or not np.isfinite(gap).all():
        raise ValueError('need finite paired outcomes')
    scale = float(np.median(abs(gap)))
    if not scale > 0:
        raise ValueError('missing economic scale')
    return dict(SIGN20=np.where(gap > 0., 1., -1.).astype(np.float32),
                SIZE20=(gap / np.hypot(gap, scale)).astype(np.float32)), scale


def standardize(x):
    if x.shape[1:] != (30, 129) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError('invalid pair features')
    flat = x.reshape(-1, 129)
    return flat.mean(0), flat.std(0) + 1.e-6


def fit(x, target, seed, checkpoint: Path, stop=100):
    """Persist only complete updates. No validation features or outcomes are accepted."""
    x = torch.from_numpy(x)
    target = torch.from_numpy(target)
    if not (0 < stop <= 100 and target.shape == (len(x),) and len(x) and
            torch.isfinite(target).all() and (target.abs() <= 1.).all()):
        raise ValueError('invalid training population')
    torch.manual_seed(seed)
    net = PairReadout()
    opt = torch.optim.Adam(net.parameters(), lr=.001, weight_decay=.01)
    identity = [seed, signature(x), signature(target)]
    state = dict(identity=identity, epoch=0, losses=[])
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        if state['identity'] != identity or state['epoch'] != len(state['losses']) or state['epoch'] > stop:
            raise ValueError('different training identity')
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['optimizer'])
    projection = None
    for epoch in range(state['epoch'] + 1, stop + 1):
        if epoch > 10 and projection is None:
            net.proj.requires_grad_(False)
            with torch.no_grad():
                projection = net.pooled(net.proj(x))
        z = net(x) if projection is None else net.readout(projection)
        loss = ((torch.sqrt(4. + z.square()) - z * target) / 2.).mean()
        if not torch.isfinite(loss):
            raise ValueError('nonfinite training objective')
        opt.zero_grad()
        loss.backward()
        opt.step()
        state['losses'].append(loss.item())
        if epoch == 10:
            state['projection'] = [signature(a.detach()) for a in net.proj.parameters()]
        state.update(epoch=epoch, net=net.state_dict(), optimizer=opt.state_dict())
        commit(checkpoint, state)
    if stop >= 10:
        assert state['projection'] == [signature(a.detach()) for a in net.proj.parameters()]
    return dict(identity=identity, losses=state['losses'],
                weights={k: v.tolist() for k, v in net.state_dict().items()})


@torch.no_grad()
def explain(head, x):
    net = PairReadout().eval()
    net.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in head['weights'].items()})
    # Double precision makes cancellation and order checks independent of batch shape.
    net.double()
    data = torch.from_numpy(x).double()
    parts, bias = net.components(data)
    score = net(data)
    torch.testing.assert_close(parts.sum(1) + bias, score, rtol=0., atol=1.e-12)
    return parts.numpy(), bias, score.numpy()
