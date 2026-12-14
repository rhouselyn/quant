"""Freeze the grouped-FFN experiment on top of the accepted Muon/P6 source."""
import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/optimizer_activation_v1/frozen_source'
OUT = ROOT / 'outputs/grouped_ffn_single_seed_v1'
FROZEN = OUT / 'frozen_source'


GROUPED_MODULE = r'''"""Fixed-route replacement of a small slice of Transformer FFN neurons."""
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch import nn


class GroupedNeuronFFN(nn.Module):
    requires_group_ids = True

    def __init__(self, original, groups, neurons):
        super().__init__()
        if (not isinstance(original, nn.Sequential) or len(original) != 3
                or not isinstance(original[0], nn.Linear)
                or not isinstance(original[2], nn.Linear)):
            raise ValueError('grouped FFN requires Linear/activation/Linear')
        first, second = original[0], original[2]
        groups, neurons = int(groups), int(neurons)
        if groups < 1 or not 0 < neurons < first.out_features:
            raise ValueError('invalid grouped FFN groups or neuron count')
        if second.in_features != first.out_features:
            raise ValueError('FFN hidden dimensions disagree')
        shared = first.out_features - neurons
        # Construction is RNG-neutral.  Every parameter is overwritten by an
        # original slice, and later dropout draws therefore stay aligned.
        with torch.random.fork_rng(devices=[]):
            self.shared_in = nn.Linear(first.in_features, shared, bias=first.bias is not None)
            self.shared_out = nn.Linear(shared, second.out_features, bias=second.bias is not None)
            self.group_in = nn.ModuleList(
                nn.Linear(first.in_features, neurons, bias=first.bias is not None)
                for _ in range(groups))
            self.group_out = nn.ModuleList(
                nn.Linear(neurons, second.out_features, bias=False)
                for _ in range(groups))
        self.activation = copy.deepcopy(original[1])
        self.groups, self.neurons = groups, neurons
        self.in_features, self.out_features = first.in_features, second.out_features
        with torch.no_grad():
            self.shared_in.weight.copy_(first.weight[:-neurons])
            if first.bias is not None:
                self.shared_in.bias.copy_(first.bias[:-neurons])
            self.shared_out.weight.copy_(second.weight[:, :-neurons])
            if second.bias is not None:
                self.shared_out.bias.copy_(second.bias)
            for group in range(groups):
                self.group_in[group].weight.copy_(first.weight[-neurons:])
                if first.bias is not None:
                    self.group_in[group].bias.copy_(first.bias[-neurons:])
                self.group_out[group].weight.copy_(second.weight[:, -neurons:])

    def forward(self, x, group_ids):
        if x.ndim != 3 or x.shape[-1] != self.in_features:
            raise ValueError('grouped FFN expects [batch,time,d_model]')
        if (group_ids is None or group_ids.ndim != 1 or len(group_ids) != len(x)
                or group_ids.dtype != torch.long or group_ids.device != x.device):
            raise ValueError('group ids must be a device-aligned int64 batch vector')
        if bool((group_ids < 0).any()) or bool((group_ids >= self.groups).any()):
            raise ValueError('group id outside configured range')
        shared = self.shared_out(self.activation(self.shared_in(x)))
        specific = torch.zeros_like(shared)
        # Empty index tensors are legal, so this path has no host/device branch.
        for group in range(self.groups):
            positions = torch.where(group_ids.eq(group))[0]
            selected = x.index_select(0, positions)
            branch = self.group_out[group](self.activation(self.group_in[group](selected)))
            specific = specific.index_copy(0, positions, branch)
        return shared + specific


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def configure(model, cfg):
    spec = cfg.get('temporal_grouped_ffn')
    if not spec:
        return model
    if not isinstance(spec, dict) or set(spec) - {
            'layer', 'neurons', 'routing', 'group_ids_path', 'group_ids_sha256'}:
        raise ValueError('invalid temporal_grouped_ffn specification')
    layer, neurons = int(spec['layer']), int(spec['neurons'])
    if not 0 <= layer < len(model.encoder.blocks):
        raise ValueError('grouped FFN layer outside encoder')
    routing = spec.get('routing')
    if routing == 'industry':
        routes = model.industry_ids.detach().cpu().clone()
    elif routing == 'file':
        path = Path(spec.get('group_ids_path', ''))
        if not path.is_absolute() or _sha(path) != spec.get('group_ids_sha256'):
            raise ValueError('group route file is not frozen')
        payload = json.loads(path.read_text(encoding='utf-8'))
        routes = torch.tensor(payload['group_ids'], dtype=torch.long)
        if payload.get('n_groups') != len(set(payload['group_ids'])):
            raise ValueError('group route metadata disagrees with assignments')
    else:
        raise ValueError('grouped FFN routing must be industry or file')
    if routes.ndim != 1 or len(routes) != len(model.industry_ids) or bool((routes < 0).any()):
        raise ValueError('invalid temporal group assignments')
    unique = torch.unique(routes, sorted=True)
    if not torch.equal(unique, torch.arange(len(unique))):
        raise ValueError('temporal group ids must be contiguous from zero')
    if hasattr(model, 'temporal_group_ids'):
        raise ValueError('temporal group ids already configured')
    model.register_buffer('temporal_group_ids', routes)
    block = model.encoder.blocks[layer]
    block.ffn = GroupedNeuronFFN(block.ffn, len(unique), neurons)
    return model
'''


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise AssertionError(old)
    return text.replace(old, new, 1)


def patch_model(path):
    code = path.read_text(encoding='utf-8')
    code = replace_once(code,
        "    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None,\n"
        "                modulation: torch.Tensor | None = None) -> torch.Tensor:\n",
        "    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None,\n"
        "                modulation: torch.Tensor | None = None,\n"
        "                group_ids: torch.Tensor | None = None) -> torch.Tensor:\n")
    code = replace_once(code,
        "        return x + self.dropout(self.ffn(h))\n",
        "        ffn = self.ffn(h, group_ids) if getattr(self.ffn, 'requires_group_ids', False) else self.ffn(h)\n"
        "        return x + self.dropout(ffn)\n")
    code = replace_once(code,
        "    def forward_anchor(self, query: torch.Tensor, memory: torch.Tensor,\n"
        "                       positions: torch.Tensor | None = None) -> torch.Tensor:\n",
        "    def forward_anchor(self, query: torch.Tensor, memory: torch.Tensor,\n"
        "                       positions: torch.Tensor | None = None,\n"
        "                       group_ids: torch.Tensor | None = None) -> torch.Tensor:\n")
    code = replace_once(code,
        "        return h + self.dropout(self.ffn(self.norm2(h)))\n",
        "        normalized = self.norm2(h)\n"
        "        ffn = self.ffn(normalized, group_ids) if getattr(self.ffn, 'requires_group_ids', False) else self.ffn(normalized)\n"
        "        return h + self.dropout(ffn)\n")
    code = replace_once(code,
        "    def _forward_hidden(self, x: torch.Tensor,\n"
        "                        anchor_query_from: int | None = None,\n"
        "                        modulation: torch.Tensor | None = None) -> torch.Tensor:\n",
        "    def _forward_hidden(self, x: torch.Tensor,\n"
        "                        anchor_query_from: int | None = None,\n"
        "                        modulation: torch.Tensor | None = None,\n"
        "                        group_ids: torch.Tensor | None = None) -> torch.Tensor:\n")
    code = replace_once(code,
        "                    h = checkpoint(block.forward_anchor, h, memory, positions,\n"
        "                                   use_reentrant=False)\n",
        "                    h = checkpoint(block.forward_anchor, h, memory, positions, group_ids,\n"
        "                                   use_reentrant=False)\n")
    code = replace_once(code,
        "                    h = block.forward_anchor(h, memory, positions)\n",
        "                    h = block.forward_anchor(h, memory, positions, group_ids)\n")
    code = replace_once(code,
        "                    h = checkpoint(block, h, positions, modulation, use_reentrant=False)\n",
        "                    h = checkpoint(block, h, positions, modulation, group_ids, use_reentrant=False)\n")
    code = replace_once(code,
        "                    h = block(h, positions, modulation)\n",
        "                    h = block(h, positions, modulation, group_ids)\n")
    code = replace_once(code,
        "    def forward(self, x: torch.Tensor, normalize: bool = True,\n"
        "                return_sequence: bool = False,\n"
        "                anchor_query_from: int | None = None,\n"
        "                modulation: torch.Tensor | None = None) -> torch.Tensor:\n",
        "    def forward(self, x: torch.Tensor, normalize: bool = True,\n"
        "                return_sequence: bool = False,\n"
        "                anchor_query_from: int | None = None,\n"
        "                modulation: torch.Tensor | None = None,\n"
        "                group_ids: torch.Tensor | None = None) -> torch.Tensor:\n")
    code = replace_once(code,
        "        h = self._forward_hidden(x, anchor_query_from=anchor_query_from, modulation=modulation)\n",
        "        h = self._forward_hidden(x, anchor_query_from=anchor_query_from, modulation=modulation,\n"
        "                                 group_ids=group_ids)\n")
    path.write_text(code, encoding='utf-8')


def patch_financial(path):
    code = path.read_text(encoding='utf-8')
    code = replace_once(code,
        "        for key in ('s_ref', 'industry_ids'):\n",
        "        keys = ['s_ref', 'industry_ids']\n"
        "        if hasattr(self, 'temporal_group_ids'):\n"
        "            keys.append('temporal_group_ids')\n"
        "        for key in keys:\n")
    code = replace_once(code,
        "        encoded = torch.cat([self.encoder(chunk, normalize=False,\n"
        "                                          modulation=None if modulation is None else modulation[i])\n"
        "                             for i, chunk in enumerate(flat.split(self.chunk_size))])\n",
        "        route_chunks = (self.temporal_group_ids.repeat(b).split(self.chunk_size)\n"
        "                        if hasattr(self, 'temporal_group_ids') else None)\n"
        "        encoded = torch.cat([self.encoder(chunk, normalize=False,\n"
        "                                          modulation=None if modulation is None else modulation[i],\n"
        "                                          group_ids=None if route_chunks is None else route_chunks[i])\n"
        "                             for i, chunk in enumerate(flat.split(self.chunk_size))])\n")
    code = replace_once(code,
        "    if cfg.get('temporal_ffn_activation', 'gelu') != 'gelu':\n"
        "        from .overnight_variants import apply_activation\n"
        "        model = apply_activation(model, cfg)\n"
        "    return model\n",
        "    if cfg.get('temporal_ffn_activation', 'gelu') != 'gelu':\n"
        "        from .overnight_variants import apply_activation\n"
        "        model = apply_activation(model, cfg)\n"
        "    if cfg.get('temporal_grouped_ffn'):\n"
        "        from .grouped_ffn import configure\n"
        "        model = configure(model, cfg)\n"
        "    return model\n")
    path.write_text(code, encoding='utf-8')


def patch_muon(path):
    code = path.read_text(encoding='utf-8')
    code = replace_once(code,
        "    hidden = {'q_proj', 'k_proj', 'v_proj', 'gate_proj', 'o_proj', 'ffn.0', 'ffn.2'}\n"
        "    return [name + '.weight' for name, module in model.named_modules()\n"
        "            if isinstance(module, nn.Linear) and name.startswith(prefix)\n"
        "            and name[len(prefix):].partition('.')[2] in hidden\n"
        "            and module.weight.ndim == 2 and module.weight.requires_grad]\n",
        "    hidden = {'q_proj', 'k_proj', 'v_proj', 'gate_proj', 'o_proj', 'ffn.0', 'ffn.2',\n"
        "              'ffn.shared_in', 'ffn.shared_out'}\n"
        "    def selected(name):\n"
        "        tail = name[len(prefix):].partition('.')[2]\n"
        "        return tail in hidden or tail.startswith('ffn.group_in.') or tail.startswith('ffn.group_out.')\n"
        "    return [name + '.weight' for name, module in model.named_modules()\n"
        "            if isinstance(module, nn.Linear) and name.startswith(prefix) and selected(name)\n"
        "            and module.weight.ndim == 2 and module.weight.requires_grad]\n")
    path.write_text(code, encoding='utf-8')


def prepare():
    manifest_path = OUT / 'frozen_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['preparer_sha256'] != sha(Path(__file__)):
            raise ValueError('preparer changed after grouped source freeze')
        for relative, digest in manifest['frozen_files'].items():
            if sha(FROZEN / relative) != digest:
                raise ValueError(f'frozen grouped source changed: {relative}')
        return
    if not (BASE / 'src/quant_mvp/overnight_variants.py').is_file() or FROZEN.exists():
        raise ValueError('missing accepted base or partial grouped snapshot exists')
    shutil.copytree(BASE, FROZEN)
    runner = ROOT / 'scripts/run_grouped_ffn_single_seed.py'
    shutil.copy2(runner, FROZEN / 'scripts' / runner.name)
    (FROZEN / 'src/quant_mvp/grouped_ffn.py').write_text(GROUPED_MODULE, encoding='utf-8')
    patch_model(FROZEN / 'src/quant_mvp/model.py')
    patch_financial(FROZEN / 'src/quant_mvp/financial_return.py')
    patch_muon(FROZEN / 'src/quant_mvp/overnight_variants.py')
    base = {str(p.relative_to(BASE)): sha(p) for p in sorted(BASE.rglob('*.py'))}
    frozen = {str(p.relative_to(FROZEN)): sha(p) for p in sorted(FROZEN.rglob('*.py'))}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(dict(
        base=str(BASE), base_files=base, frozen_files=frozen,
        preparer_sha256=sha(Path(__file__)), runner_sha256=sha(runner)), indent=2), encoding='utf-8')


if __name__ == '__main__':
    prepare()
    print(f'Frozen grouped-FFN source ready: {FROZEN}; no GPU work started')
