"""Capacity interventions for an isolated copy of the frozen P6 Muon trainer."""
from pathlib import Path
import os
import shutil

import torch
from torch import nn
from torch.nn import functional as F


WIDTH_ARMS = ("E64", "E128", "Q32MATH", "Q40", "V40", "F416", "F421",
              "F432", "SERIAL", "SERIAL_ID", "PARALLEL")


class SerialFFN(nn.Module):
    def __init__(self, original, first_activation):
        super().__init__()
        first, self.activation, self.output = original
        half = first.out_features // 2
        self.first = nn.Linear(first.in_features, half)
        self.second = nn.Linear(half, half)
        with torch.no_grad():
            self.first.weight.copy_(first.weight[:half])
            self.first.bias.copy_(first.bias[:half])
        self.first_activation = first_activation

    def forward(self, x):
        z = self.first(x)
        if self.first_activation:
            z = self.activation(z)
        second = self.activation(self.second(z))
        return self.output(torch.cat((z, second), dim=-1))


class ParallelFFN(nn.Sequential):
    """Keep packed parameters so Muon sees exactly the parent matrices."""

    def forward(self, x):
        first, activation, output = self
        left, right = first(x).chunk(2, dim=-1)
        return output(torch.cat((activation(left), activation(right)), dim=-1))


def math_attention(query, key, value, **kwargs):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(query, key, value, **kwargs)


@torch.no_grad()
def widen_attention(block, arm):
    from .model import _RMSNorm, _rope_tables
    heads, old, new = block.n_heads, block.head_dim, 40
    d = block.q_proj.in_features
    if old != 32 or heads != 4 or d != 128:
        raise ValueError("width experiments require the frozen 4 x 32 P6 attention")
    if arm == "Q40":
        # RoPE pairs coordinates between the first and second halves of a head.
        indices = torch.cat([torch.arange(old // 2), new // 2 + torch.arange(old // 2)])
        indices = (torch.arange(heads)[:, None] * new + indices).flatten()
        for name in ("q_proj", "k_proj"):
            previous = getattr(block, name)
            layer = nn.Linear(d, heads * new)
            layer.weight[indices] = previous.weight
            layer.bias[indices] = previous.bias
            setattr(block, name, layer)
        block.q_norm, block.k_norm = _RMSNorm(new), _RMSNorm(new)
        block.head_dim = new
        block.rope_cos, block.rope_sin = _rope_tables(
            new, block.rope_cos.shape[0], block.rope_cos.device, block.rope_cos.dtype)
    else:
        indices = (torch.arange(heads)[:, None] * new + torch.arange(old)).flatten()
        for name in ("v_proj", "gate_proj"):
            previous = getattr(block, name)
            layer = nn.Linear(d, heads * new)
            layer.weight[indices] = previous.weight
            layer.bias[indices] = previous.bias
            setattr(block, name, layer)
        layer = nn.Linear(heads * new, d)
        layer.weight[:, indices] = block.o_proj.weight
        layer.bias.copy_(block.o_proj.bias)
        block.o_proj = layer


@torch.no_grad()
def widen_ffn(original, hidden):
    first, activation, output = original
    enlarged = nn.Sequential(nn.Linear(first.in_features, hidden), activation,
                             nn.Linear(hidden, output.out_features))
    shared = first.out_features
    enlarged[0].weight[:shared].copy_(first.weight)
    enlarged[0].bias[:shared].copy_(first.bias)
    enlarged[2].weight[:, :shared].copy_(output.weight)
    enlarged[2].bias.copy_(output.bias)
    return enlarged


def apply_width(model, cfg):
    env_arm = os.environ.get("P6_DEC_ARM")
    config_arm = cfg.get("p6_dec_arm")
    if env_arm and config_arm and env_arm != config_arm:
        raise ValueError(f"P6_DEC_ARM differs from p6_dec_arm: {env_arm} vs {config_arm}")
    arm = env_arm or config_arm
    if arm not in WIDTH_ARMS:
        return model
    if (cfg.get("model_type") != "financial_return_v1" or
            cfg.get("temporal_ffn_activation") != "squared_relu" or
            (cfg["n_features"], cfg["d_model"], cfg["embedding_dim"]) != (30, 128, 128)):
        raise ValueError("P6 width arms require the frozen Muon/SqReLU parent configuration")
    encoder = model.encoder
    with torch.random.fork_rng(devices=[]):
        if arm in ("E64", "E128"):
            hidden = int(arm[1:])
            encoder.weekly_residual = nn.Sequential(nn.Linear(30, hidden), nn.GELU(),
                                                    nn.Linear(hidden, 128))
            nn.init.zeros_(encoder.weekly_residual[-1].weight)
            nn.init.zeros_(encoder.weekly_residual[-1].bias)
        for block in encoder.blocks:
            if block.ffn[0].out_features != 384:
                raise ValueError("expected the 384-wide baseline FFN")
            if arm in ("Q32MATH", "Q40", "V40", "F416", "F421"):
                block.dec_attention = math_attention
            if arm in ("Q40", "V40"):
                widen_attention(block, arm)
            elif arm in ("F416", "F421", "F432"):
                block.ffn = widen_ffn(block.ffn, int(arm[1:]))
            elif arm in ("SERIAL", "SERIAL_ID"):
                block.ffn = SerialFFN(block.ffn, first_activation=(arm == "SERIAL"))
            elif arm == "PARALLEL":
                block.ffn = ParallelFFN(*block.ffn)
    return model


def patch_source(source: Path):
    """Patch copied snapshots only. Refuse ambiguous or unfamiliar parent text."""
    package = Path(source) / "src/quant_mvp"
    if Path(source).resolve().name == "frozen_source" or package.resolve() == (
            Path(__file__).resolve().parents[1] / "src/quant_mvp"):
        raise ValueError("pass a disposable experiment source directory")
    module = package / "p6_dec_width.py"
    substitutions = {
        "financial_return.py": [
            ("        model = apply_activation(model, cfg)\n    return model",
             "        model = apply_activation(model, cfg)\n    from .p6_dec_width import apply_width\n    return apply_width(model, cfg)")],
        "model.py": [
            ("self.v_proj(h).view(b, t, self.n_heads, self.head_dim)",
             "self.v_proj(h).view(b, t, self.n_heads, -1)"),
            ("self.v_proj(hm).view(b, t, self.n_heads, self.head_dim)",
             "self.v_proj(hm).view(b, t, self.n_heads, -1)"),
            ("            y = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=self.causal)",
             "            attention = getattr(self, 'dec_attention', F.scaled_dot_product_attention)\n"
             "            y = attention(q, k, v, dropout_p=p, is_causal=self.causal)"),
            ("        y = F.scaled_dot_product_attention(\n            q, k, v.transpose(1, 2),",
             "        attention = getattr(self, 'dec_attention', F.scaled_dot_product_attention)\n"
             "        y = attention(\n            q, k, v.transpose(1, 2),")],
        "overnight_variants.py": [
            ("'o_proj', 'ffn.0', 'ffn.2'}",
             "'o_proj', 'ffn.0', 'ffn.2', 'ffn.first', 'ffn.second', 'ffn.output'}")]
    }
    pending = {}
    for filename, edits in substitutions.items():
        path = package / filename
        original = code = path.read_text(encoding="utf8")
        for before, after in edits:
            if code.count(after) == 1:
                continue
            if code.count(before) != 1:
                raise ValueError(f"unexpected frozen source at {path}: {before[:72]}")
            code = code.replace(before, after, 1)
        if code != original:
            pending[path] = code
    if module.exists() and module.read_bytes() != Path(__file__).read_bytes():
        raise ValueError(f"existing width implementation differs at {module}")
    if not module.exists():
        shutil.copyfile(__file__, module)
    for path, code in pending.items():
        path.write_text(code, encoding="utf8")


def verify_width(source, parent_run, device="cpu"):
    """Verify the real model factory, dimensions, shared init, and one packed Muon step."""
    import json
    import sys
    from unittest.mock import patch
    import numpy as np
    import yaml
    sys.path.insert(0, str(Path(source).resolve() / "src"))
    from quant_mvp import financial_return, overnight_variants
    if not Path(financial_return.__file__).resolve().is_relative_to(Path(source).resolve()):
        raise RuntimeError("verify_width must run in a fresh process with the frozen source")
    cfg = yaml.safe_load((parent_run / "config.yaml").read_text(encoding="utf8"))
    prep = json.loads((parent_run / "preprocessing.json").read_text(encoding="utf8"))
    ids = np.asarray(prep["industry_ids"])
    torch.set_num_threads(2)

    def make(arm):
        with patch.dict(os.environ, P6_DEC_ARM=arm):
            torch.manual_seed(cfg["seed"])
            return financial_return.build_model(cfg, ids, prep).to(device).eval()

    parent = make("A")
    parent_parameters = dict(parent.named_parameters())
    count = lambda net: sum(p.numel() for p in net.parameters() if p.requires_grad)
    x = torch.randn(3, 40, 30, device=device)
    target = torch.randn(3, 128, device=device)
    parent_output = parent.encoder(x, normalize=False).detach()
    increments = dict(E64=10304, E128=20480, Q40=8272*4, V40=12352*4,
                      F416=8224*4, F421=9509*4, F432=12336*4, SERIAL=12288*4,
                      SERIAL_ID=12288*4, PARALLEL=0, Q32MATH=0)
    receipt = {}
    for arm in WIDTH_ARMS:
        candidate = make(arm)
        delta = count(candidate) - count(parent)
        if delta != increments[arm]:
            raise AssertionError(f"{arm} expected parameter delta {increments[arm]}, got {delta}")
        for name, p in candidate.named_parameters():
            shared = parent_parameters.get(name)
            if shared is not None and shared.shape == p.shape:
                torch.testing.assert_close(shared, p, rtol=0, atol=0)
        data = x.detach().requires_grad_()
        out = candidate.encoder(data, normalize=False)
        if arm in ("E64", "E128", "PARALLEL", "Q32MATH"):
            torch.testing.assert_close(parent_output, out, rtol=2e-5, atol=2e-6)
        (out * target).sum().backward()
        if not torch.isfinite(data.grad).all():
            raise AssertionError(f"invalid input gradient for {arm}")
        for name, p in candidate.encoder.named_parameters():
            if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all()):
                raise AssertionError(f"invalid gradient for {arm} encoder parameter {name}")
        routed = overnight_variants.muon_parameter_names(candidate)
        if arm in ("SERIAL", "SERIAL_ID"):
            for layer in range(len(candidate.encoder.blocks)):
                for projection in ("first", "second", "output"):
                    if f"encoder.blocks.{layer}.ffn.{projection}.weight" not in routed:
                        raise AssertionError("serial matrix bypassed Muon")
        receipt[arm] = dict(extra_parameters=delta, muon_matrices=len(routed),
                            encoder_difference=float((out.detach() - parent_output).abs().max()))
        if arm != "PARALLEL":
            continue
        base = make("A")
        base_input = x.detach().requires_grad_()
        base_out = base.encoder(base_input, normalize=False)
        (base_out * target).sum().backward()
        torch.testing.assert_close(base_input.grad, data.grad, rtol=1e-4, atol=1e-5)
        for (name, p), (other, q) in zip(base.named_parameters(), candidate.named_parameters(), strict=True):
            if name != other or (p.grad is None) != (q.grad is None):
                raise AssertionError("parallel bridge changed parameter identity or gradient presence")
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-5)
        for net in (base, candidate):
            selected = dict(net.named_parameters())
            muon = [selected[k] for k in overnight_variants.muon_parameter_names(net)]
            opt = overnight_variants.HybridMuon(net.parameters(), muon, lr=cfg["learning_rate"],
                                                 weight_decay=cfg["weight_decay"])
            opt.step()
        peak = 0.
        for p, q in zip(base.parameters(), candidate.parameters(), strict=True):
            torch.testing.assert_close(p, q, rtol=1e-4, atol=3e-5)
            peak = max(peak, float((p.detach() - q.detach()).abs().max()))
        receipt[arm]["step_max_absolute_difference"] = peak
    return receipt


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="disposable, already-patched source tree")
    parser.add_argument("parent_run", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    print(json.dumps(verify_width(args.source, args.parent_run, args.device), indent=2))
