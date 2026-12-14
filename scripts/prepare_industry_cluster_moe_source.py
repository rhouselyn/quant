"""Freeze the industry-cluster MoE experiment from the accepted grouped-FFN source."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/industry_cluster_moe_v1"
BASE = ROOT / "outputs/grouped_ffn_single_seed_v1/frozen_source"
FROZEN = OUT / "frozen_source"
RUNNER = ROOT / "scripts/run_industry_cluster_moe.py"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise AssertionError(f"expected one patch target, found {text.count(old)}: {old[:80]!r}")
    return text.replace(old, new, 1)


def patch_grouped_ffn(path: Path) -> None:
    code = path.read_text(encoding="utf-8")
    code = replace_once(
        code,
        "        if groups < 1 or not 0 < neurons < first.out_features:\n",
        "        if groups < 1 or not 0 < neurons <= first.out_features:\n",
    )
    code = replace_once(
        code,
        """        with torch.random.fork_rng(devices=[]):
            self.shared_in = nn.Linear(first.in_features, shared, bias=first.bias is not None)
            self.shared_out = nn.Linear(shared, second.out_features, bias=second.bias is not None)
            self.group_in = nn.ModuleList(
                nn.Linear(first.in_features, neurons, bias=first.bias is not None)
                for _ in range(groups))
            self.group_out = nn.ModuleList(
                nn.Linear(neurons, second.out_features, bias=False)
                for _ in range(groups))
        self.activation = copy.deepcopy(original[1])
""",
        """        with torch.random.fork_rng(devices=[]):
            self.shared_in = (nn.Linear(first.in_features, shared, bias=first.bias is not None)
                              if shared else None)
            self.shared_out = (nn.Linear(shared, second.out_features, bias=second.bias is not None)
                               if shared else None)
            self.group_in = nn.ModuleList(
                nn.Linear(first.in_features, neurons, bias=first.bias is not None)
                for _ in range(groups))
            self.group_out = nn.ModuleList(
                nn.Linear(neurons, second.out_features, bias=False)
                for _ in range(groups))
        if not shared and second.bias is not None:
            self.output_bias = nn.Parameter(second.bias.detach().clone())
        else:
            self.register_parameter('output_bias', None)
        self.activation = copy.deepcopy(original[1])
""",
    )
    code = replace_once(
        code,
        """        with torch.no_grad():
            self.shared_in.weight.copy_(first.weight[:-neurons])
            if first.bias is not None:
                self.shared_in.bias.copy_(first.bias[:-neurons])
            self.shared_out.weight.copy_(second.weight[:, :-neurons])
            if second.bias is not None:
                self.shared_out.bias.copy_(second.bias)
            for group in range(groups):
""",
        """        with torch.no_grad():
            if shared:
                self.shared_in.weight.copy_(first.weight[:-neurons])
                if first.bias is not None:
                    self.shared_in.bias.copy_(first.bias[:-neurons])
                self.shared_out.weight.copy_(second.weight[:, :-neurons])
                if second.bias is not None:
                    self.shared_out.bias.copy_(second.bias)
            for group in range(groups):
""",
    )
    code = replace_once(
        code,
        """        shared = self.shared_out(self.activation(self.shared_in(x)))
        specific = torch.zeros_like(shared)
        # Empty index tensors are legal, so this path has no host/device branch.
""",
        """        if self.shared_in is None:
            shared = None
            specific = x.new_zeros(*x.shape[:-1], self.out_features)
        else:
            shared = self.shared_out(self.activation(self.shared_in(x)))
            specific = torch.zeros_like(shared)
        # Empty index tensors are legal, so this path has no host/device branch.
""",
    )
    code = replace_once(
        code,
        """            specific = specific.index_copy(0, positions, branch)
        return shared + specific
""",
        """            specific = specific.index_copy(0, positions, branch)
        if shared is None:
            return specific if self.output_bias is None else specific + self.output_bias
        return shared + specific
""",
    )
    path.write_text(code, encoding="utf-8")


def prepare() -> dict:
    manifest_path = OUT / "frozen_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["preparer_sha256"] != sha(Path(__file__)) or manifest["runner_sha256"] != sha(RUNNER):
            raise ValueError("industry-cluster source preparer or runner changed after freeze")
        for relative, digest in manifest["frozen_files"].items():
            if sha(FROZEN / relative) != digest:
                raise ValueError(f"frozen industry-cluster source changed: {relative}")
        return manifest
    if not (BASE / "src/quant_mvp/grouped_ffn.py").is_file() or FROZEN.exists():
        raise ValueError("missing accepted grouped source or partial destination")
    shutil.copytree(BASE, FROZEN)
    shutil.copy2(RUNNER, FROZEN / "scripts" / RUNNER.name)
    patch_grouped_ffn(FROZEN / "src/quant_mvp/grouped_ffn.py")
    frozen = {str(path.relative_to(FROZEN)): sha(path) for path in sorted(FROZEN.rglob("*.py"))}
    manifest = {
        "base": str(BASE.resolve()),
        "base_grouped_ffn_sha256": sha(BASE / "src/quant_mvp/grouped_ffn.py"),
        "frozen_files": frozen,
        "preparer_sha256": sha(Path(__file__)),
        "runner_sha256": sha(RUNNER),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = prepare()
    print(json.dumps({"status": "frozen", "files": len(result["frozen_files"])}, ensure_ascii=False))

