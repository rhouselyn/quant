"""Prepare and run the frozen P6 BASE-vs-one-attention-sink experiment."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


SEEDS = (42, 43, 44)
ARM = "SINK1"
ATTEMPT_ID = "attention-sink-a004"
BOOKS = {"L20": (20, 0, 1.0, 0.0), "S10": (0, 10, 0.0, 1.0), "LS50": (20, 10, 0.5, 0.5)}
FEES = ((10, 0.0835), (30, 0.12))
EXTERNAL_GPU = Path(r"C:\Users\14815\Projects\quant-aris-lab\workspace\research-runs\bce-mechanism-20261202")


def project_root() -> Path:
    if value := os.environ.get("QUANT_PROJECT_ROOT"):
        return Path(value).resolve()
    candidate = Path(__file__).resolve().parents[1]
    if (candidate / "docs/INDEX.md").is_file():
        return candidate
    raise RuntimeError("QUANT_PROJECT_ROOT is required from the frozen runner")


ROOT = project_root()
BATCH = ROOT / "outputs/attention_sink_v1"
ATTEMPT = BATCH / "attempts/a004"
SOURCE = ATTEMPT / "source"
BASE_SOURCE = ROOT / "outputs/optimizer_activation_v1/frozen_source"
MANIFEST = ATTEMPT / "input_manifest.json"
TRAIN = ROOT / "outputs/dataset_v2/snapshots/BQ_F0_r2"
STANDARD = ROOT / "outputs/dataset_v2/standard_v1/snapshots"
TAPE = ROOT / "outputs/dataset_v2/replay_inputs_full/raw_open.parquet"
PROTOCOL = ROOT / "docs/research_20261203_attention_sink_recovery_a004.md"
EVIDENCE = ROOT / "docs/research_20261202_attention_sink_register_evidence.md"
QUEUE = ROOT / "outputs/research_worker_v1/queue"
JOB_PYTHON = ROOT / "outputs/pretrained_longshort_v1/venv/Scripts/python.exe"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path | str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path: Path | str, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def immutable(path: Path | str, value) -> None:
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"immutable artifact changed: {path}")
    else:
        write(path, value)


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if new in text:
        return
    if text.count(old) != 1:
        raise ValueError(f"frozen patch anchor count differs in {path}: {text.count(old)}")
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def apply_sink_patch() -> None:
    model = SOURCE / "src/quant_mvp/model.py"
    financial = SOURCE / "src/quant_mvp/financial_return.py"
    replace_once(
        model,
        "                 differential_attention: bool = False, **_: object):\n        super().__init__()",
        "                 differential_attention: bool = False,\n"
        "                 attention_sink_token: bool = False, **_: object):\n"
        "        super().__init__()\n"
        "        if not isinstance(attention_sink_token, bool):\n"
        "            raise ValueError('attention_sink_token must be boolean')",
    )
    replace_once(
        model,
        "            _GatedSelfAttentionBlock(d_model, n_heads, ffn_mult, dropout,\n"
        "                                     causal=causal,",
        "            _GatedSelfAttentionBlock(d_model, n_heads, ffn_mult, dropout,\n"
        "                                     max_len=513 if attention_sink_token else 512,\n"
        "                                     causal=causal,",
    )
    replace_once(
        model,
        "        self.embedding = nn.Linear(d_model, embedding_dim)\n"
        "        if not isinstance(differential_attention, bool):",
        "        self.embedding = nn.Linear(d_model, embedding_dim)\n"
        "        self.sink_token = None\n"
        "        if attention_sink_token:\n"
        "            with torch.random.fork_rng(devices=[]):\n"
        "                self.sink_token = nn.Parameter(torch.randn(1, 1, d_model) * .02)\n"
        "        if not isinstance(differential_attention, bool):",
    )
    replace_once(
        model,
        "        anchor_from = None if anchor_query_from is None else int(anchor_query_from)",
        "        if self.sink_token is not None:\n"
        "            h = torch.cat((self.sink_token.expand(h.shape[0], -1, -1), h), dim=1)\n"
        "            if positions is not None:\n"
        "                positions = torch.cat((positions.new_zeros(1), positions + 1))\n"
        "        anchor_from = None if anchor_query_from is None else int(anchor_query_from)",
    )
    replace_once(
        model,
        "        h = self._forward_hidden(x, anchor_query_from=anchor_query_from, modulation=modulation)\n"
        "        if return_sequence:\n"
        "            z = self.embedding(h)\n",
        "        h = self._forward_hidden(x, anchor_query_from=anchor_query_from, modulation=modulation)\n"
        "        if return_sequence:\n"
        "            if self.sink_token is not None:\n"
        "                h = h[:, 1:]\n"
        "            z = self.embedding(h)\n",
    )
    replace_once(
        financial,
        "            causal=cfg.get('temporal_causal', True))",
        "            causal=cfg.get('temporal_causal', True),\n"
        "            attention_sink_token=cfg.get('attention_sink_token', False))",
    )


def baseline_spec(seed: int) -> dict:
    base = ROOT / f"outputs/p6_muon_seeds_v1/seed{seed}"
    run = base / "runs" / f"research_P6_MUON_SQRELU_F0_s{seed}_a1"
    return {
        "arm": "BASE",
        "seed": seed,
        "run": str(run),
        "validation_scores": str(base / "scores/P6_MUON_SQRELU/validation.parquet"),
        "test_scores": str(base / "scores/P6_MUON_SQRELU/test.parquet"),
        "lock": str(base / "selections/P6_MUON_SQRELU/lock.json"),
    }


def sink_spec(seed: int) -> dict:
    run = (BATCH / "attempts/a003/runs/SINK1_s42" if seed == 42
           else ATTEMPT / f"runs/{ARM}_s{seed}")
    return {
        "arm": ARM,
        "seed": seed,
        "run": str(run),
        "validation_scores": str(ATTEMPT / f"scores/{ARM}_s{seed}/validation.parquet"),
        "test_scores": str(ATTEMPT / f"scores/{ARM}_s{seed}/test.parquet"),
        "lock": str(ATTEMPT / f"selections/{ARM}_s{seed}/lock.json"),
    }


def all_manifest_files() -> list[Path]:
    paths = [PROTOCOL, EVIDENCE, ATTEMPT / "base_dev.yaml"]
    paths += list(SOURCE.rglob("*.py"))
    paths += list((ATTEMPT / "configs").glob("*.yaml"))
    for directory in (TRAIN, STANDARD / "validation", STANDARD / "history"):
        snapshot = read(directory / "manifest.json")
        paths.append(directory / "manifest.json")
        for name, expected in snapshot["files"].items():
            path = directory / name
            if sha(path) != expected:
                raise ValueError(f"snapshot file changed: {path}")
            paths.append(path)
    paths += [TAPE, TAPE.with_name("eligibility.parquet")]
    for spec in map(baseline_spec, SEEDS):
        run = Path(spec["run"])
        paths += [run / name for name in (
            "config.yaml", "preprocessing.json", "training_state.pt", "training_metrics.csv", "resources.json"
        )]
        paths += [run / f"epoch_{epoch}.pt" for epoch in range(1, 9)]
        for key in ("validation_scores", "test_scores"):
            score = Path(spec[key])
            paths += [score, score.with_suffix(".json")]
        paths.append(Path(spec["lock"]))
    reused = Path(sink_spec(42)["run"])
    paths += [reused / name for name in ("config.yaml", "preprocessing.json", "distribution.json",
              "training_state.pt", "training_metrics.csv", "resources.json", "metrics.json")]
    paths += [reused / f"epoch_{epoch}.pt" for epoch in range(1, 9)]
    return sorted(set(path.resolve() for path in paths))


def prepare() -> None:
    if not PROTOCOL.is_file() or not EVIDENCE.is_file():
        raise FileNotFoundError("protocol/evidence missing")
    ATTEMPT.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        shutil.copytree(BASE_SOURCE, SOURCE, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    apply_sink_patch()
    frozen_runner = SOURCE / "scripts" / Path(__file__).name
    current = Path(__file__).resolve()
    if current != frozen_runner.resolve():
        if frozen_runner.exists() and frozen_runner.read_bytes() != current.read_bytes():
            raise ValueError("frozen runner differs; create a new attempt")
        if not frozen_runner.exists():
            shutil.copy2(current, frozen_runner)

    configs = []
    import yaml
    base_config = Path(baseline_spec(42)["run"]) / "config.yaml"
    base_file = ATTEMPT / "base_dev.yaml"
    if base_file.exists() and yaml.safe_load(base_file.read_text(encoding="utf-8")) != yaml.safe_load(base_config.read_text(encoding="utf-8")):
        raise ValueError("batch baseline config changed")
    if not base_file.exists():
        shutil.copy2(base_config, base_file)
    for seed in SEEDS:
        base = baseline_spec(seed)
        cfg_path = Path(base["run"]) / "config.yaml"
        import yaml
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not (cfg["epochs"] == 8 and cfg["within_group_pair_weight"] == 0.1
                and cfg["optimizer"] == "muon" and cfg["temporal_ffn_activation"] == "squared_relu"):
            raise ValueError(f"unexpected P6 parent config for seed {seed}")
        candidate = dict(cfg, attention_sink_token=True)
        target = ATTEMPT / f"configs/{ARM}_s{seed}.yaml"
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = yaml.safe_dump(candidate, sort_keys=False)
        if target.exists() and target.read_text(encoding="utf-8") != payload:
            raise ValueError(f"frozen config changed: {target}")
        if not target.exists():
            target.write_text(payload, encoding="utf-8", newline="\n")
        configs.append({"seed": seed, "path": str(target.resolve()), "sha256": sha(target)})

    versions = {name: importlib.metadata.version(name) for name in ("torch", "numpy", "pandas", "pyarrow", "PyYAML")}
    files = all_manifest_files()
    created_at = read(MANIFEST)["created_at"] if MANIFEST.exists() else utcnow()
    manifest = {
        "attempt": ATTEMPT_ID,
        "supersedes": str(BATCH / "attempts/a003/input_manifest.json"),
        "supersedes_manifest_sha256": sha(BATCH / "attempts/a003/input_manifest.json"),
        "created_at": created_at,
        "python": sys.version,
        "versions": versions,
        "files": {str(path): sha(path) for path in files},
        "base_source": str(BASE_SOURCE.resolve()),
        "frozen_source": str(SOURCE.resolve()),
        "baselines": [baseline_spec(seed) for seed in SEEDS],
        "candidates": [sink_spec(seed) for seed in SEEDS],
        "configs": configs,
        "selection_before_history": True,
    }
    immutable(MANIFEST, manifest)
    immutable(ATTEMPT / "rule_lock.json", {
        "attempt": ATTEMPT_ID,
        "arms": ["BASE", ARM],
        "seeds": list(SEEDS),
        "epochs": 8,
        "token_count": 1,
        "selection": "2018-2020 full153; per-leg 10bp net Sharpe; earlier tie; best+/-1",
        "history": "only after all three candidate locks; 2021+ is exposed diagnostics",
        "fees": [[10, 0.0835], [30, 0.12]],
        "promotion": "validation decision gate AND fixed-epoch8 NLL/RankIC gate; never auto-replace baseline",
    })
    print(json.dumps({"prepared": str(ATTEMPT), "files": len(files)}, ensure_ascii=False), flush=True)


def verify_manifest() -> dict:
    manifest = read(MANIFEST)
    if manifest["attempt"] != ATTEMPT_ID or manifest["python"] != sys.version:
        raise ValueError("attempt/runtime identity differs")
    for package, version in manifest["versions"].items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f"package version differs: {package}")
    for name, expected in manifest["files"].items():
        if sha(name) != expected:
            raise ValueError(f"frozen input changed: {name}")
    return manifest


def command(script: str, *arguments: str) -> None:
    argv = [str(JOB_PYTHON), "-B", "-u", str(SOURCE / "scripts" / script), *map(str, arguments)]
    env = dict(os.environ)
    env["QUANT_PROJECT_ROOT"] = str(ROOT)
    env["PYTHONPATH"] = os.pathsep.join((str(SOURCE / "src"), str(SOURCE / "scripts")))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(argv, cwd=SOURCE, env=env, check=True)


def parity_probe(source: Path, sink: bool, output: Path) -> None:
    code = r'''
import json,sys,torch,yaml,numpy as np
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from quant_mvp.financial_return import build_model,date_mean_nll,within_group_pair_loss
from quant_mvp.overnight_variants import build_optimizer
torch.set_num_threads(4);torch.manual_seed(42)
run=Path(sys.argv[2]);cfg=yaml.safe_load((run/'config.yaml').read_text(encoding='utf8'))
cfg['attention_sink_token']=bool(int(sys.argv[4]))
pre=json.loads((run/'preprocessing.json').read_text(encoding='utf8'))
model=build_model(cfg,np.array(pre['industry_ids']),pre).train()
initial={k:v.detach().clone() for k,v in model.state_dict().items()}
g=torch.Generator().manual_seed(20261202)
x=torch.randn(1,580,8,30,generator=g);m=torch.randn(1,6,generator=g)
mask=torch.ones(1,580,dtype=torch.bool);y=torch.randn(1,580,generator=g)*.03
out=model(x,None,m,mask)
loss=date_mean_nll(out,y,mask,cfg['distribution_family'],mean_s_ref=model.s_ref)
loss=loss+.1*within_group_pair_loss(out,y,mask,model.s_ref)
opt=build_optimizer(model,[dict(params=list(model.parameters()))],cfg)
loss.backward();grads={k:None if p.grad is None else p.grad.detach().clone() for k,p in model.named_parameters()}
opt.step()
second_grads=None
if bool(int(sys.argv[4])):
    opt.zero_grad(set_to_none=True)
    out2=model(x,None,m,mask)
    loss2=date_mean_nll(out2,y,mask,cfg['distribution_family'],mean_s_ref=model.s_ref)
    loss2=loss2+.1*within_group_pair_loss(out2,y,mask,model.s_ref)
    loss2.backward()
    second_grads={k:None if p.grad is None else p.grad.detach().clone() for k,p in model.named_parameters()}
torch.save(dict(initial=initial,output={k:v.detach() if torch.is_tensor(v) else v for k,v in out.items()},
    loss=loss.detach(),grads=grads,updated=model.state_dict(),second_grads=second_grads),sys.argv[3])
'''
    run = Path(baseline_spec(42)["run"])
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([str(JOB_PYTHON), "-B", "-c", code, str(source / "src"), str(run), str(output), str(int(sink))],
                   cwd=SOURCE, env=env, check=True)


def compare_exact(left, right, path: str = "root") -> None:
    import torch
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise AssertionError(f"key mismatch at {path}")
        for key in left:
            compare_exact(left[key], right[key], f"{path}.{key}")
    elif left is None:
        if right is not None:
            raise AssertionError(f"None mismatch at {path}")
    elif torch.is_tensor(left):
        torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True, msg=path)
    elif left != right:
        raise AssertionError(f"value mismatch at {path}: {left!r} != {right!r}")


def preflight_cpu() -> None:
    verify_manifest()
    import torch
    old = ATTEMPT / "preflight/old_base.pt"
    new = ATTEMPT / "preflight/new_base.pt"
    sink = ATTEMPT / "preflight/new_sink.pt"
    old.parent.mkdir(parents=True, exist_ok=True)
    parity_probe(BASE_SOURCE, False, old)
    parity_probe(SOURCE, False, new)
    parity_probe(SOURCE, True, sink)
    old_state = torch.load(old, map_location="cpu", weights_only=True)
    new_state = torch.load(new, map_location="cpu", weights_only=True)
    sink_state = torch.load(sink, map_location="cpu", weights_only=True)
    compare_exact(old_state, new_state)
    extra = set(sink_state["initial"]) - set(new_state["initial"])
    if extra != {"encoder.sink_token"}:
        raise AssertionError(f"unexpected sink parameters: {extra}")
    for key, value in new_state["initial"].items():
        compare_exact(value, sink_state["initial"][key], f"shared_initial.{key}")
    gradient = sink_state["second_grads"]["encoder.sink_token"]
    if gradient is None or not torch.isfinite(gradient).all() or gradient.abs().sum() == 0:
        raise AssertionError("sink token did not receive a finite nonzero gradient after the zero-init heads updated")
    pipeline = check_pipeline_interfaces()
    write(ATTEMPT / "preflight_cpu.json", {
        "status": "complete",
        "pass": True,
        "old_vs_patched_disabled": "bitwise parameters/output/loss/gradients/one optimizer update",
        "sink_extra_parameters": int(sink_state["initial"]["encoder.sink_token"].numel()),
        "shared_initial_parameters": "bitwise identical",
        "sink_gradient_nonzero_after_head_update": True,
        "pipeline_interfaces": pipeline,
        "completed_at": utcnow(),
    })


def gpu_stats() -> tuple[float, float]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15, check=True,
    )
    memory, utilization = result.stdout.strip().split(",")
    return float(memory), float(utilization)


def external_gpu_ready(external_exists: bool, stage: str | None, memory: float, utilization: float) -> bool:
    terminal = {"backbones_finished", "resource_cap", "needs_attention", "complete", "completed",
                "done", "failed", "BLOCKED", "superseded", "cancelled"}
    return (not external_exists or stage in terminal) and memory < 500 and utilization < 5


def wait_for_external_gpu(timeout_hours: float = 24.0) -> None:
    start = time.monotonic()
    while True:
        external_state = None
        state_path = EXTERNAL_GPU / "GPU_STATE.json"
        if state_path.exists():
            external_state = read(state_path).get("stage")
        memory, utilization = gpu_stats()
        if external_gpu_ready(EXTERNAL_GPU.exists(), external_state, memory, utilization):
            return
        write(ATTEMPT / "gpu_wait.json", {
            "status": "waiting_external_gpu",
            "external_stage": external_state,
            "memory_mib": memory,
            "utilization_percent": utilization,
            "checked_at": utcnow(),
        })
        if time.monotonic() - start > timeout_hours * 3600:
            raise TimeoutError("external GPU owner did not reach a terminal idle state")
        time.sleep(20)


def preflight_cuda() -> None:
    verify_manifest()
    wait_for_external_gpu()
    import numpy as np
    import torch
    import yaml
    sys.path[:0] = [str(SOURCE / "src"), str(SOURCE / "scripts")]
    from quant_mvp.financial_return import build_model, date_mean_nll, within_group_pair_loss
    from quant_mvp.overnight_variants import build_optimizer
    cfg = yaml.safe_load((ATTEMPT / f"configs/{ARM}_s42.yaml").read_text(encoding="utf-8"))
    preprocessing = read(Path(baseline_spec(42)["run"]) / "preprocessing.json")
    torch.manual_seed(42)
    model = build_model(cfg, np.array(preprocessing["industry_ids"]), preprocessing).cuda().train()
    x = torch.randn(2, 580, 40, 30, device="cuda")
    market = torch.randn(2, 6, device="cuda")
    available = torch.ones(2, 580, dtype=torch.bool, device="cuda")
    target = torch.randn(2, 580, device="cuda") * 0.03
    output = model(x, None, market, available)
    loss = date_mean_nll(output, target, available, "normal_log", mean_s_ref=model.s_ref)
    loss = loss + 0.1 * within_group_pair_loss(output, target, available, model.s_ref)
    optimizer = build_optimizer(model, [dict(params=list(model.parameters()))], cfg)
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    if not torch.isfinite(loss) or not all(torch.isfinite(value).all() for value in gradients):
        raise AssertionError("non-finite CUDA forward/backward")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    output = model(x, None, market, available)
    second_loss = date_mean_nll(output, target, available, "normal_log", mean_s_ref=model.s_ref)
    second_loss = second_loss + 0.1 * within_group_pair_loss(output, target, available, model.s_ref)
    second_loss.backward()
    if model.encoder.sink_token.grad is None or model.encoder.sink_token.grad.abs().sum() == 0:
        raise AssertionError("CUDA sink gradient is zero after the zero-init heads updated")
    write(ATTEMPT / "preflight_cuda.json", {
        "status": "complete", "pass": True, "device": torch.cuda.get_device_name(),
        "first_loss": float(loss.detach()), "second_loss": float(second_loss.detach()),
        "parameters": sum(p.numel() for p in model.parameters()),
        "sink_parameters": model.encoder.sink_token.numel(),
        "sink_gradient_nonzero_after_head_update": True, "completed_at": utcnow(),
    })


def verify_scores(spec: dict, phase: str) -> None:
    run = Path(spec["run"])
    scores = Path(spec["validation_scores"] if phase == "validation" else spec["test_scores"])
    metadata = read(scores.with_suffix(".json"))
    lock = read(spec["lock"])
    epochs = list(range(1, 9)) if phase == "validation" else lock["epochs"]
    if metadata["stage"] != phase or metadata["epochs"] != epochs or metadata["scores_sha256"] != sha(scores):
        raise AssertionError(f"invalid score metadata: {spec['arm']} {spec['seed']} {phase}")
    if (lock["seed"], lock["budget"], lock["validation_weeks"], lock["cost_bps"], lock["borrow_annual"]) != (
        spec["seed"], 8, 153, 10, 0.0835
    ):
        raise AssertionError("selection lock contract differs")
    if lock["validation_scores_sha256"] != sha(spec["validation_scores"]):
        raise AssertionError("validation lock score hash differs")
    for key, name in (("config_sha256", "config.yaml"), ("preprocessing_sha256", "preprocessing.json")):
        if metadata[key] != lock[key] or lock[key] != sha(run / name):
            raise AssertionError(f"{key} differs")
    expected = {str(epoch): sha(run / f"epoch_{epoch}.pt") for epoch in epochs}
    if metadata["checkpoint_sha256"] != expected:
        raise AssertionError("checkpoint hashes differ")
    if phase == "test" and metadata["lock_sha256"] != sha(spec["lock"]):
        raise AssertionError("history scores are not bound to the lock")
    snapshot_dir = STANDARD / ("validation" if phase == "validation" else "history")
    if metadata["snapshot_id"] != read(snapshot_dir / "manifest.json")["snapshot_id"]:
        raise AssertionError("snapshot identity differs")


def train(seed: int) -> None:
    verify_manifest()
    wait_for_external_gpu()
    import torch
    import yaml
    spec = sink_spec(seed)
    run = Path(spec["run"])
    config = ATTEMPT / f"configs/{ARM}_s{seed}.yaml"
    state_path = run / "training_state.pt"
    resume = state_path.exists()
    state = torch.load(state_path, map_location="cpu", weights_only=True) if resume else None
    if state is None or state["completed_epochs"] < 8 or not (run / "resources.json").is_file():
        command("run_weekly_architecture.py", "train", "--root", ATTEMPT, "--dev-data", TRAIN,
                "--cfg", config, "--run", run, "--device", "cuda", *(["--resume"] if resume else []))
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    if state["completed_epochs"] != 8:
        raise AssertionError("training did not complete eight epochs")
    expected_config = yaml.safe_load(config.read_text(encoding="utf-8"))
    if json.loads(state["config_json"]) != expected_config or "encoder.sink_token" not in state["model"]:
        raise AssertionError("training state is not the frozen sink arm")
    if seed == 42:
        write(ATTEMPT / "reused_seed42.json", {
            "status": "complete", "source_run": str(run), "completed_epochs": 8,
            "new_training_updates": 0, "training_state_sha256": sha(state_path),
            "original_failure": "post-training ledger missing base_dev.yaml; all eight epochs committed",
        })
    append_trial(seed, run, expected_config)
    validation = Path(spec["validation_scores"])
    if not validation.exists():
        command("score_dataset_standard.py", "validation", "--run", run, "--snapshot", STANDARD / "validation",
                "--out", validation, "--device", "cuda")
    lock = Path(spec["lock"])
    if not lock.exists():
        command("evaluate_dataset_three_year.py", "select", "--run", run, "--scores", validation,
                "--snapshot", STANDARD / "validation", "--out", lock.parent,
                "--tape", TAPE, "--eligibility", TAPE.with_name("eligibility.parquet"))
    verify_scores(spec, "validation")
    write(ATTEMPT / f"train_{seed}_complete.json", {
        "status": "complete", "seed": seed, "epochs": 8, "lock_sha256": sha(lock),
        "training_state_sha256": sha(state_path), "completed_at": utcnow(),
    })


def history() -> None:
    verify_manifest()
    wait_for_external_gpu()
    for seed in SEEDS:
        if read(ATTEMPT / f"train_{seed}_complete.json")["status"] != "complete":
            raise RuntimeError(f"seed {seed} validation lock is incomplete")
        verify_scores(sink_spec(seed), "validation")
    immutable(ATTEMPT / "validation_locks.json", {
        f"{ARM}/{seed}": sha(sink_spec(seed)["lock"]) for seed in SEEDS
    })
    for seed in SEEDS:
        spec = sink_spec(seed)
        test_scores = Path(spec["test_scores"])
        if not test_scores.exists():
            command("score_dataset_standard.py", "test", "--run", spec["run"], "--snapshot", STANDARD / "history",
                    "--lock", spec["lock"], "--out", test_scores, "--device", "cuda")
        verify_scores(spec, "test")
    specs = [baseline_spec(seed) for seed in SEEDS] + [sink_spec(seed) for seed in SEEDS]
    for spec in specs:
        verify_scores(spec, "validation")
        verify_scores(spec, "test")
    immutable(ATTEMPT / "specs.json", specs)
    write(ATTEMPT / "history_complete.json", {
        "status": "complete", "locks_sha256": sha(ATTEMPT / "validation_locks.json"),
        "members": len(specs), "completed_at": utcnow(),
    })


def paired_returns(candidate, control) -> dict:
    from replay_kit_risk import paired
    result = paired(candidate, control)
    return dict(result, mean_bps=result["mean_delta_bps"])


def append_trial(seed: int, run: Path, config: dict, state: str = "done") -> None:
    from types import SimpleNamespace
    sys.path[:0] = [str(SOURCE / "src"), str(SOURCE / "scripts")]
    from run_weekly_architecture import log_trial
    args = SimpleNamespace(run=run, cfg=ATTEMPT / f"configs/{ARM}_s{seed}.yaml", stage="train")
    resource = read(run / "resources.json") if (run / "resources.json").exists() else {}
    log_trial(ATTEMPT, TRAIN, args, config, state,
              reason="reused committed a003 seed42; no optimizer updates" if seed == 42 else "",
              wall_s=resource.get("wall_s", ""), peak=resource.get("peak_cuda_mib", ""))


def check_pipeline_interfaces() -> dict:
    import numpy as np
    import torch
    import yaml
    sys.path[:0] = [str(SOURCE / "src"), str(SOURCE / "scripts")]
    from run_weekly_architecture import validate_dev_paths
    from score_dataset_standard import financial_run_identity, members
    run = Path(sink_spec(42)["run"])
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    saved = torch.load(run / "training_state.pt", map_location="cpu", weights_only=True)
    if saved["completed_epochs"] != 8 or read(run / "metrics.json")["status"] != "validation_complete":
        raise AssertionError("reused seed42 has not committed eight complete epochs")
    if json.loads(saved["config_json"]) != cfg:
        raise AssertionError("reused seed42 config differs")
    source_hashes = {path.name: sha(path) for path in (SOURCE / "src/quant_mvp").glob("*.py")}
    if saved["identity"]["source"] != source_hashes:
        raise AssertionError("reused seed42 source differs from new attempt")
    for seed in SEEDS:
        candidate_cfg = yaml.safe_load((ATTEMPT / f"configs/{ARM}_s{seed}.yaml").read_text(encoding="utf-8"))
        validate_dev_paths(candidate_cfg, TRAIN)
    financial_run_identity(run, cfg, read(run / "preprocessing.json"))
    if members(run, cfg, None) != list(range(1, 9)):
        raise AssertionError("reused checkpoint commit set differs")
    append_trial(42, run, cfg, state="preflight_ledger")
    values = np.linspace(-.01, .015, 32)
    paired = paired_returns(values + .001, values)
    np.testing.assert_allclose(paired["mean_bps"], 10, rtol=0, atol=1e-10)
    return dict(batch_base_present=True, actual_log_trial_pass=True,
                reused_seed42_complete=True, reused_seed42_source_exact=True,
                committed_scoring_identity_pass=True, paired_result_schema_pass=True)


def report(report_directory=None, report_attempt=None) -> None:
    verify_manifest()
    if read(ATTEMPT / "history_complete.json")["status"] != "complete":
        raise RuntimeError("history scoring is incomplete")
    import numpy as np
    import pandas as pd
    sys.path[:0] = [str(SOURCE / "src"), str(SOURCE / "scripts")]
    from evaluate_dataset_three_year import phase_proxy, run_book, score_pair, snapshot
    from quant_mvp.financial_scoring import fuse_probability_epochs
    from eval_dataset_experiments import dated, metrics as book_metrics

    specs = read(ATTEMPT / "specs.json")
    report_dir = report_directory or ATTEMPT / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    weeks = []
    for phase in ("validation", "test"):
        directory = STANDARD / ("validation" if phase == "validation" else "history")
        base, schedule, _ = phase_proxy(directory, snapshot(directory), TAPE, TAPE.with_name("eligibility.parquet"), phase=phase)
        for spec in specs:
            verify_scores(spec, phase)
            score_path = spec["validation_scores"] if phase == "validation" else spec["test_scores"]
            scores = dated(pd.read_parquet(score_path))
            lock = read(spec["lock"])
            long_score = fuse_probability_epochs(scores, lock["long_epochs"])
            short_score = fuse_probability_epochs(scores, lock["short_epochs"])
            frame = score_pair(base, long_score, short_score, schedule)
            for book, budget in BOOKS.items():
                for fee, borrow in FEES:
                    weekly = run_book(frame, schedule, budget, fee, borrow)[0]
                    weeks.append(weekly.assign(phase=phase, arm=spec["arm"], seed=spec["seed"],
                                               book=book, trade_bps=fee, borrow_annual=borrow))
    weekly = pd.concat(weeks, ignore_index=True)
    if weekly.duplicated(["phase", "arm", "seed", "book", "trade_bps", "borrow_annual", "date"]).any():
        raise AssertionError("duplicate weekly ledger rows")
    np.testing.assert_allclose(weekly.net, weekly.gross_ret - weekly.trading_cost - weekly.borrow_cost,
                               rtol=0, atol=1e-12)
    weekly.to_parquet(report_dir / "weekly.parquet", index=False)

    metric_rows = []
    yearly_rows = []
    keys = ["phase", "arm", "seed", "book", "trade_bps", "borrow_annual"]
    for key, frame in weekly.groupby(keys, sort=True):
        case = dict(zip(keys, key))
        metric_rows.append(case | book_metrics(frame))
        for year, part in frame.groupby(pd.to_datetime(frame.date).dt.year):
            yearly_rows.append(case | {"year": int(year)} | book_metrics(part))
    pd.DataFrame(metric_rows).to_csv(report_dir / "metrics.csv", index=False)
    pd.DataFrame(yearly_rows).to_csv(report_dir / "yearly.csv", index=False)

    paired_rows = []
    shared_rows = []
    case_keys = ["phase", "book", "trade_bps", "borrow_annual"]
    for case, frame in weekly.groupby(case_keys, sort=True):
        common = dict(zip(case_keys, case))
        values = frame.pivot(index="date", columns=["arm", "seed"], values="net").sort_index()
        if values.isna().any().any():
            raise AssertionError("paired ledger dates differ")
        positives = 0
        for seed in SEEDS:
            result = paired_returns(values[ARM, seed].to_numpy(), values["BASE", seed].to_numpy())
            paired_rows.append(common | {"seed": seed, "arm": ARM, "control": "BASE"} | result)
            positives += int(result["mean_bps"] > 0)
        candidate = values[ARM].mean(axis=1).to_numpy()
        control = values["BASE"].mean(axis=1).to_numpy()
        shared_rows.append(common | {"arm": ARM, "control": "BASE", "positive_seeds": positives}
                           | paired_returns(candidate, control))
    paired_frame = pd.DataFrame(paired_rows)
    shared_frame = pd.DataFrame(shared_rows)
    paired_frame.to_csv(report_dir / "paired.csv", index=False)
    shared_frame.to_csv(report_dir / "paired_shared_dates.csv", index=False)

    predictive = []
    for spec in specs:
        row = pd.read_csv(Path(spec["run"]) / "training_metrics.csv").loc[lambda f: f.epoch.eq(8)].iloc[0]
        predictive.append({"arm": spec["arm"], "seed": spec["seed"], "epoch": 8,
                           "val_nll": float(row.val_nll), "val_rank_ic": float(row.val_rank_ic)})
    predictive_frame = pd.DataFrame(predictive)
    predictive_frame.to_csv(report_dir / "predictive_epoch8.csv", index=False)
    prediction_means = predictive_frame.groupby("arm")[["val_nll", "val_rank_ic"]].mean()
    primary = shared_frame.query('phase == "validation" and book == "LS50"')
    main = primary.loc[primary.trade_bps.eq(10)].iloc[0]
    stress = primary.loc[primary.trade_bps.eq(30)].iloc[0]
    gate = {
        "status": "complete",
        "validation_only": True,
        "main_mean_bps_positive": bool(main.mean_bps > 0),
        "main_positive_seeds_at_least_2": bool(main.positive_seeds >= 2),
        "stress_mean_bps_nonnegative": bool(stress.mean_bps >= 0),
        "epoch8_mean_val_nll_nonworse": bool(prediction_means.loc[ARM, "val_nll"] <= prediction_means.loc["BASE", "val_nll"]),
        "epoch8_mean_val_rank_ic_nonworse": bool(prediction_means.loc[ARM, "val_rank_ic"] >= prediction_means.loc["BASE", "val_rank_ic"]),
        "main_mean_bps": float(main.mean_bps),
        "main_positive_seeds": int(main.positive_seeds),
        "stress_mean_bps": float(stress.mean_bps),
        "base_epoch8_mean_val_nll": float(prediction_means.loc["BASE", "val_nll"]),
        "sink_epoch8_mean_val_nll": float(prediction_means.loc[ARM, "val_nll"]),
        "base_epoch8_mean_val_rank_ic": float(prediction_means.loc["BASE", "val_rank_ic"]),
        "sink_epoch8_mean_val_rank_ic": float(prediction_means.loc[ARM, "val_rank_ic"]),
        "baseline_automatically_changed": False,
    }
    gate["promotion_eligible_for_user_review"] = all(value for key, value in gate.items() if key in {
        "main_mean_bps_positive", "main_positive_seeds_at_least_2", "stress_mean_bps_nonnegative",
        "epoch8_mean_val_nll_nonworse", "epoch8_mean_val_rank_ic_nonworse",
    })
    write(report_dir / "gate.json", gate)
    artifacts = {path.name: sha(path) for path in report_dir.iterdir() if path.is_file() and path.name != "complete.json"}
    write(report_dir / "complete.json", {
        "status": "complete", "attempt": report_attempt or ATTEMPT_ID, "members": len(specs),
        "weekly_rows": len(weekly), "promotion_eligible_for_user_review": gate["promotion_eligible_for_user_review"],
        "baseline_unchanged": True, "artifacts": artifacts, "completed_at": utcnow(),
    })


def jobs() -> list[dict]:
    env = {
        "QUANT_PROJECT_ROOT": str(ROOT),
        "PYTHONPATH": os.pathsep.join((str(SOURCE / "src"), str(SOURCE / "scripts"))),
        "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "USE_TF": "0", "USE_FLAX": "0",
    }
    base = {
        "attempt": ATTEMPT_ID, "cwd": str(SOURCE.resolve()), "hash_manifest": str(MANIFEST.resolve()),
        "resume_safe": True, "max_command_restarts": 3, "env": env,
    }
    runner = str((SOURCE / "scripts" / Path(__file__).name).resolve())
    python = str(JOB_PYTHON.resolve())
    def job(identifier, priority, resource, command_name, outputs, needs=(), after=()):
        return dict(base, id=identifier, priority=priority, resource=resource,
                    commands=[[python, "-B", "-u", runner, command_name]],
                    outputs=[str(Path(path).resolve()) for path in outputs],
                    needs_states=list(needs), order_after=list(after), order_after_paths=[])
    result = [
        job("attention_sink_a004_preflight_cpu", 260, "cpu", "preflight-cpu", [ATTEMPT / "preflight_cpu.json"]),
        job("attention_sink_a004_preflight_cuda", 261, "gpu", "preflight-cuda", [ATTEMPT / "preflight_cuda.json"],
            needs=("attention_sink_a004_preflight_cpu",), after=("grouped_ffn_ap_a002_report",)),
    ]
    previous = "attention_sink_a004_preflight_cuda"
    for offset, seed in enumerate(SEEDS, start=2):
        identifier = f"attention_sink_a004_train_{seed}"
        result.append(job(identifier, 260 + offset, "gpu", f"train-{seed}",
                          [ATTEMPT / f"train_{seed}_complete.json"], needs=(previous,)))
        previous = identifier
    result += [
        job("attention_sink_a004_history", 266, "gpu", "history", [ATTEMPT / "history_complete.json"], needs=(previous,)),
        job("attention_sink_a004_report", 267, "cpu", "report", [ATTEMPT / "report/complete.json"],
            needs=("attention_sink_a004_history",)),
    ]
    return result


def publish() -> None:
    verify_manifest()
    existing = {path.stem: read(path) for path in (QUEUE / "inbox").glob("*.json")}
    planned = jobs()
    known = set(existing) | {job["id"] for job in planned}
    for job in planned:
        for dependency in [*job.get("needs_states", []), *job.get("order_after", [])]:
            if dependency not in known:
                raise ValueError(f"unknown queue dependency: {dependency}")
        path = QUEUE / "inbox" / f"{job['id']}.json"
        if path.exists() and read(path) != job:
            raise ValueError(f"queue job changed; new attempt required: {job['id']}")
        if not path.exists():
            write(path, job)
    immutable(ATTEMPT / "jobs.json", planned)
    print(json.dumps({"published": [job["id"] for job in planned]}, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "publish", "preflight-cpu", "preflight-cuda",
                                            "train-42", "train-43", "train-44", "history", "report"))
    args = parser.parse_args()
    actions = {
        "prepare": prepare, "publish": publish, "preflight-cpu": preflight_cpu,
        "preflight-cuda": preflight_cuda, "train-42": lambda: train(42),
        "train-43": lambda: train(43), "train-44": lambda: train(44),
        "history": history, "report": report,
    }
    actions[args.action]()


if __name__ == "__main__":
    main()
