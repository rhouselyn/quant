"""Freeze the isolated optimizer/activation experiment without touching live queues."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/optimizer_activation_v1'
FROZEN = OUT / 'frozen_source'

MODULE = r'''"""Frozen experimental Muon routing and temporal FFN activations."""
import math
import torch
from torch import nn


class SquaredReLU(nn.Module):
    def forward(self, x):
        return torch.relu(x).square()


def apply_activation(model, cfg):
    name = cfg.get('temporal_ffn_activation', 'gelu')
    if name not in ('gelu', 'silu', 'squared_relu'):
        raise ValueError(f'Unsupported temporal FFN activation: {name}')
    if name == 'gelu':
        return model
    encoder = model.encoder if hasattr(model, 'encoder') else model.temporal.encoder
    from .model import _GatedSelfAttentionBlock
    if not encoder.blocks or not all(isinstance(b, _GatedSelfAttentionBlock) for b in encoder.blocks):
        raise ValueError('Experimental activation requires temporal gated attention')
    for block in encoder.blocks:
        if not isinstance(block.ffn, nn.Sequential) or not isinstance(block.ffn[1], nn.GELU):
            raise ValueError('Experimental activation requires the original GELU FFN')
        block.ffn[1] = nn.SiLU() if name == 'silu' else SquaredReLU()
    return model


def muon_parameter_names(model):
    prefix = 'encoder.blocks.' if hasattr(model, 'encoder') else 'temporal.encoder.blocks.'
    hidden = {'q_proj', 'k_proj', 'v_proj', 'gate_proj', 'o_proj', 'ffn.0', 'ffn.2'}
    return [name + '.weight' for name, module in model.named_modules()
            if isinstance(module, nn.Linear) and name.startswith(prefix)
            and name[len(prefix):].partition('.')[2] in hidden
            and module.weight.ndim == 2 and module.weight.requires_grad]


def orthogonalize(matrix):
    x = matrix.to(torch.bfloat16 if matrix.is_cuda else torch.float32)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(5):
        a = x @ x.T
        x = 3.4445 * x + (-4.775 * a + 2.0315 * (a @ a)) @ x
    return x.T if transposed else x


class HybridMuon(torch.optim.AdamW):
    """One checkpointable optimizer; standard AdamW owns all fallback updates."""
    def __init__(self, groups, muon_parameters, *, lr, weight_decay):
        super().__init__(groups, lr=lr, weight_decay=weight_decay)
        self.muon_ids = {id(p) for p in muon_parameters}
        if not self.muon_ids:
            raise ValueError('Muon routing selected no hidden linear weights')

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        selected = [(group, p, p.grad) for group in self.param_groups for p in group['params']
                    if id(p) in self.muon_ids and p.grad is not None]
        for _, _, grad in selected:
            if grad.is_sparse:
                raise RuntimeError('Muon does not support sparse gradients')
        try:
            for group, p, grad in selected:
                state = self.state[p]
                if not state:
                    state['momentum_buffer'] = torch.zeros_like(p)
                    state['step'] = torch.tensor(0.)
                state['step'].add_(1)
                buffer = state['momentum_buffer']
                buffer.lerp_(grad, .05)
                update = grad.lerp(buffer, .95)
                update = orthogonalize(update)
                p.mul_(1 - group['lr'] * group['weight_decay'])
                p.add_(update.to(p.dtype), alpha=-group['lr'] * .2 * math.sqrt(max(p.shape)))
                p.grad = None
            super().step()
        finally:
            for _, p, grad in selected:
                p.grad = grad
        return loss


def build_optimizer(model, groups, cfg):
    kind = cfg.get('optimizer', 'adamw')
    if kind == 'adamw':
        return torch.optim.AdamW(groups, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    if kind != 'muon':
        raise ValueError(f'Unsupported optimizer: {kind}')
    names = muon_parameter_names(model)
    named = dict(model.named_parameters())
    print('Muon hidden linear weights: ' + ', '.join(names), flush=True)
    return HybridMuon(groups, [named[n] for n in names], lr=cfg['learning_rate'],
                      weight_decay=cfg['weight_decay'])
'''


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new, 1)


def prepare():
    manifest_path = OUT / 'frozen_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        assert manifest['preparer_sha256'] == sha(Path(__file__)), 'Preparer changed after freeze'
        for relative, digest in manifest['frozen_files'].items():
            assert sha(FROZEN / relative) == digest, relative
        return
    assert not FROZEN.exists(), 'Inspect partial snapshot before reuse'
    originals = {}
    for directory in ('src/quant_mvp', 'scripts'):
        target = FROZEN / directory
        target.mkdir(parents=True)
        for source in sorted((ROOT / directory).glob('*.py')):
            shutil.copy2(source, target / source.name)
            originals[str(source.relative_to(ROOT))] = sha(source)
    (FROZEN / 'src/quant_mvp/overnight_variants.py').write_text(MODULE, encoding='utf-8')
    path = FROZEN / 'src/quant_mvp/financial_return.py'
    code = path.read_text(encoding='utf-8')
    code = replace_once(code, 'def build_model(cfg, industry_ids, preprocessing=None):',
                        'def _build_original_model(cfg, industry_ids, preprocessing=None):')
    code += '''\n\ndef build_model(cfg, industry_ids, preprocessing=None):
    model = _build_original_model(cfg, industry_ids, preprocessing)
    if cfg.get('temporal_ffn_activation', 'gelu') != 'gelu':
        from .overnight_variants import apply_activation
        model = apply_activation(model, cfg)
    return model
'''
    path.write_text(code, encoding='utf-8')
    path = FROZEN / 'src/quant_mvp/hierarchy_engine.py'
    code = path.read_text(encoding='utf-8')
    code = replace_once(code,
        "    optimizer=torch.optim.AdamW(groups,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])",
        "    from .overnight_variants import build_optimizer\n    optimizer=build_optimizer(model,groups,cfg)")
    path.write_text(code, encoding='utf-8')
    # Frozen CLIs must retain the real data root, without importing mutable source.
    path = FROZEN / 'scripts/r1111_common.py'
    code = replace_once(path.read_text(encoding='utf-8'),
                        'ROOT = Path(__file__).resolve().parents[1]', f'ROOT = Path({str(ROOT)!r})')
    path.write_text(code, encoding='utf-8')
    frozen = {str(p.relative_to(FROZEN)): sha(p) for p in sorted(FROZEN.rglob('*.py'))}
    manifest_path.write_text(json.dumps(dict(original_files=originals, frozen_files=frozen,
        preparer_sha256=sha(Path(__file__))), indent=2), encoding='utf-8')


if __name__ == '__main__':
    prepare()
    print(f'Frozen optimizer/activation source ready: {FROZEN}; no GPU work started')
