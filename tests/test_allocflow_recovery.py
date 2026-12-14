"""Synthetic control-plane recovery only; no real checkpoints are opened."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import psutil
import pytest
import torch


SPEC = importlib.util.spec_from_file_location("allocflow_recovery_test", Path(__file__).parents[1] / "scripts/allocflow_recovery.py")
recovery = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(recovery)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf8")


def save_head(path, state):
    with path.open("wb") as stream:
        torch.save(state, stream)


@pytest.fixture
def batch(tmp_path, monkeypatch):
    # Preserve realistic source paths without Windows sandbox's MAX_PATH limit.
    root = Path("\\\\?\\" + str(tmp_path.resolve())) if os.name == "nt" else tmp_path
    source, dest = root / "a003", root / "accepted"
    parent = root / "outputs/allocflow_transfer_small_v1/a002"
    runner = source / "source/scripts/run_allocflow_transfer.py"
    runner.parent.mkdir(parents=True)
    runner.write_text("# frozen synthetic source", encoding="utf8")
    parent.mkdir(parents=True)
    dump(parent / "manifest.json", dict(files={str(runner): recovery._sha(runner)}))
    for part in ("2010", "2014", "validation"):
        path = source / f"embeddings_{part}.npz"
        path.write_bytes(b"synthetic embeddings " + part.encode())
        dump(path.with_suffix(".json"), dict(sha256=recovery._sha(path)))
        for ext in ("npz", "json"):
            name = f"embeddings_{part}.{ext}"
            (parent / name).write_bytes((source / name).read_bytes())
    report = dict(stage="complete", selected=dict(L=None, S=None), history=dict(status="not_entered"),
                  files={p.name: recovery._sha(p) for p in parent.glob("embeddings_*")})
    dump(parent / "complete.json", report)
    dump(root / "outputs/research_worker_v1/queue/state/allocflow_transfer_a002_report.json", dict(state="done"))
    dump(source / "condition.json", dict(failed_sides=["L", "S"], rule="only parent business-failed sides",
         parent_report_sha256=recovery._sha(parent / "complete.json"), parent_manifest_sha256=recovery._sha(parent / "manifest.json"),
         hypothesis_registered_before_parent_candidate_validation=True))
    for phase in ("train", "validation"):
        path = source / f"{phase}_panel.npz"
        path.write_bytes(b"synthetic panel " + phase.encode())
        dump(path.with_suffix(".json"), dict(status="complete", phase=phase, sha256=recovery._sha(path), inputs={str(runner): recovery._sha(runner)}))
    dump(source / "native_only_change.json", dict(passed=True, comparison=[dict(phase=phase, new_fields=["policy_score_L", "policy_score_S"])
                                                                          for phase in ("train", "validation")]))
    dump(source / "validation_baseline_bridge.json", dict(passed=True, tolerance=1e-10))
    manifest = dict(files={str(runner): recovery._sha(runner), str(parent / "manifest.json"): recovery._sha(parent / "manifest.json")}, python=sys.version)
    dump(source / "manifest.json", manifest)
    stages = ["preflight", "reuse", "panels", *("train_" + name for name in recovery.HEADS)]
    jobs = []
    for index, stage in enumerate(stages):
        job = dict(id=f"j{index}", attempt="allocflow-transfer-a003", cwd=str(source / "source"),
                   hash_manifest=str(source / "manifest.json"), commands=[[sys.executable, "-B", "-u", str(runner), stage]],
                   outputs=[], env={"QUANT_PROJECT_ROOT": str(root)})
        jobs.append(job)
        digest = recovery._digest(job)
        payload_path, running_path, result_path = recovery._command_paths(root, job, 0)
        log = root / (f"j{index}.log")
        log.write_text("step500 complete\n", encoding="utf8")
        identity = dict(pid=1000+index, create_time=100.+index)
        dump(payload_path, dict(command=job["commands"][0], cwd=job["cwd"], env=job["env"], log=str(log),
                               running=str(running_path), result=str(result_path), job_digest=digest))
        dump(running_path, dict(wrapper=identity, child=identity, job_digest=digest))
        dump(result_path, dict(exit_code=0, finished_at=200.+index, job_digest=digest))
        failed = stage == "train_L_FLOW_42"
        dump(root / "outputs/research_worker_v1/queue/state" / (job["id"] + ".json"), dict(
            id=job["id"], attempt=job["attempt"], job_digest=digest, state="failed" if failed else "done", child=identity,
            worker=dict(pid=123, create_time=123.), reason="PermissionError(13)" if failed else None))
    dump(source / "jobs.json", jobs)
    for head in recovery.HEADS:
        side, kind, seed = head.split("_")
        state = dict(net={"weight": torch.tensor([1.])}, il={"weight": torch.tensor([.5])},
                     opt={"state": {}, "param_groups": [{"lr": .0001}]}, torch_rng=torch.get_rng_state(),
                     numpy_rng={"bit_generator": "PCG64"}, sampler_seed=int(seed)*100000+499,
                     logs=[dict(step=i) for i in range(1, 501)], step=500, panel_sha256=recovery._sha(source / "train_panel.npz"))
        path = source / (head + ".pt")
        save_head(path, state)
        dump(path.with_suffix(".json"), dict(status="complete", trained=True, cash=False, side=side, kind=kind,
                                            seed=int(seed), steps=500, checkpoint_sha256=recovery._sha(path)))
    def absent(pid):
        raise psutil.NoSuchProcess(pid)
    monkeypatch.setattr(recovery.psutil, "Process", absent)
    return root, source, dest, jobs


def test_accepts_only_complete_heads_preserves_failed_state_and_is_idempotent(batch):
    root, source, dest, jobs = batch
    paths = recovery.recovery_inputs(root, source)
    originals = {str(path): recovery._sha(path) for path in paths}
    receipt = recovery.accept_recovery(root, source, dest)
    assert receipt["passed"] and receipt["accepted_heads"] == list(recovery.HEADS)
    assert len(receipt["files"]) == 23 and len(receipt["discrepancies"]) == 1
    assert receipt["discrepancies"][0]["state"] == "failed"
    assert receipt["discrepancies"][0]["commands"][0]["exit_code"] == 0
    for name, expected in receipt["files"].items():
        assert recovery._sha(dest / name) == expected == recovery._sha(source / name)
    assert originals == {str(path): recovery._sha(path) for path in paths}
    assert recovery.accept_recovery(root, source, dest) == receipt


@pytest.mark.parametrize("field", ["job_digest", "exit_code"])
def test_wrong_command_result_is_not_accepted(batch, field):
    root, source, dest, jobs = batch
    path = recovery._command_paths(root, jobs[-1], 0)[2]
    result = recovery._read(path)
    result[field] = "other job" if field == "job_digest" else 1
    dump(path, result)
    with pytest.raises(ValueError, match="result"):
        recovery.accept_recovery(root, source, dest)
    assert not dest.exists()


def test_checkpoint_sha_and_required_recovery_state_are_gates(batch):
    root, source, dest, _ = batch
    path = source / "L_FLOW_42.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    del state["numpy_rng"]
    save_head(path, state)
    with pytest.raises(ValueError, match="SHA"):
        recovery.accept_recovery(root, source, dest)
    receipt = recovery._read(path.with_suffix(".json"))
    receipt["checkpoint_sha256"] = recovery._sha(path)
    dump(path.with_suffix(".json"), receipt)
    with pytest.raises(ValueError, match="training-state"):
        recovery.accept_recovery(root, source, dest)
    assert not dest.exists()


def test_unknown_or_still_live_process_blocks_but_pid_reuse_does_not(batch, monkeypatch):
    root, source, dest, _ = batch
    def denied(pid):
        raise psutil.AccessDenied(pid)
    monkeypatch.setattr(recovery.psutil, "Process", denied)
    with pytest.raises(RuntimeError, match="unverifiable"):
        recovery.accept_recovery(root, source, dest)
    class Live:
        def __init__(self, pid): self.pid = pid
        def create_time(self): return 100. + self.pid - 1000
        def is_running(self): return True
        def status(self): return "running"
    monkeypatch.setattr(recovery.psutil, "Process", Live)
    with pytest.raises(RuntimeError, match="still running"):
        recovery.accept_recovery(root, source, dest)
    monkeypatch.setattr(Live, "create_time", lambda self: 999.)
    accepted = recovery.accept_recovery(root, source, dest)
    assert accepted["evidence"][0]["processes"][0]["status"] == "original_exited_pid_reused"


def test_existing_published_bytes_are_never_overwritten(batch):
    root, source, dest, _ = batch
    recovery.accept_recovery(root, source, dest)
    (dest / "L_FLOW_42.pt").write_bytes(b"different published bytes")
    with pytest.raises(ValueError, match="published recovery artifact SHA"):
        recovery.accept_recovery(root, source, dest)
    assert (dest / "L_FLOW_42.pt").read_bytes() == b"different published bytes"


def test_frozen_source_and_parent_condition_cannot_be_silently_changed(batch):
    root, source, dest, _ = batch
    condition_path = source / "condition.json"
    condition = recovery._read(condition_path)
    condition["failed_sides"] = ["L"]
    dump(condition_path, condition)
    with pytest.raises(ValueError, match="original a002 condition"):
        recovery.accept_recovery(root, source, dest)
    (source / "source/scripts/run_allocflow_transfer.py").write_text("changed", encoding="utf8")
    with pytest.raises(ValueError, match="input SHA"):
        recovery.accept_recovery(root, source, dest)
