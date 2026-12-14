"""Independent acceptance of completed a003 work after a control-plane failure.

No old queue state is changed. Call accept_recovery only from a frozen worker
job; importing this module does not load checkpoints or inspect processes.
"""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import psutil
import torch


HEADS = ("L_DET_42", "L_DET_43", "L_GAUSS_42", "L_GAUSS_43", "L_FLOW_42")
SHARED = tuple(f"embeddings_{part}.{ext}" for part in ("2010", "2014", "validation") for ext in ("npz", "json")) + (
    "train_panel.npz", "train_panel.json", "validation_panel.npz", "validation_panel.json",
    "validation_baseline_bridge.json", "native_only_change.json", "condition.json")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(job):
    return hashlib.sha256(json.dumps({k: v for k, v in job.items() if not k.startswith("_")},
                                    sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _source(root, source):
    if source is None:
        return root / "outputs/allocflow_transfer_small_v1/a003"
    source = Path(source)
    if len(source.parts) == 1 and source.name.startswith("a") and source.name[1:].isdigit():
        return root / "outputs/allocflow_transfer_small_v1" / source
    return source if source.is_absolute() else root / source


def _command_paths(root, job, index):
    stem = root / "outputs/research_worker_v1/queue/commands" / f"{job['id']}.{index}"
    return [Path(str(stem) + suffix) for suffix in (".payload.json", ".running.json", ".result.json")]


def _checked(path, expected, proofs):
    actual = _sha(path)
    if actual != expected:
        raise ValueError(f"recovery input SHA mismatch: {path}")
    proofs[str(Path(path).resolve())] = actual
    return actual


def _verify_manifest(path, proofs):
    manifest = _read(path)
    if not manifest.get("files"):
        raise ValueError("nonempty source manifest required")
    if manifest.get("python", sys.version) != sys.version or any(
            importlib.metadata.version(name) != version for name, version in manifest.get("versions", {}).items()):
        raise ValueError("recovery runtime differs from frozen source environment")
    for name, expected in manifest["files"].items():
        file = Path(name)
        if not file.is_absolute():
            raise ValueError("source manifest must use absolute paths")
        _checked(file, expected, proofs)
    proofs[str(Path(path).resolve())] = _sha(path)
    return manifest


def _exited(identity):
    """Unknown identities block acceptance; PID reuse proves only the old exit."""
    if not isinstance(identity, dict) or set(("pid", "create_time")) - identity.keys():
        raise RuntimeError("unknown original process identity")
    try:
        pid, created = int(identity["pid"]), float(identity["create_time"])
        if pid <= 0 or not 0 < created < float("inf"):
            raise ValueError("invalid PID/start time")
        process = psutil.Process(pid)
        actual_created = process.create_time()
        if abs(actual_created - created) >= .001:
            return dict(identity=identity, status="original_exited_pid_reused", current_create_time=actual_created)
        if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
            raise RuntimeError(f"original process still running: {identity}")
        return dict(identity=identity, status="exited")
    except psutil.NoSuchProcess:
        return dict(identity=identity, status="exited")
    except (psutil.AccessDenied, ValueError, TypeError, OverflowError) as error:
        raise RuntimeError(f"original process identity unverifiable: {identity}") from error


def _job_evidence(root, source, job, stage, proofs, allow_failed=False):
    digest = _digest(job)
    state_path = root / "outputs/research_worker_v1/queue/state" / (job["id"] + ".json")
    state = _read(state_path)
    if (state.get("id") != job["id"] or state.get("attempt") != job["attempt"] or state.get("job_digest") != digest
            or state.get("state") not in (("done", "failed") if allow_failed else ("done",))):
        raise ValueError(f"source job/state identity mismatch: {stage}")
    if (Path(job["cwd"]).resolve() != (source / "source").resolve()
            or Path(job["hash_manifest"]).resolve() != (source / "manifest.json").resolve()):
        raise ValueError("source job frozen paths differ")
    proofs[str(state_path.resolve())] = _sha(state_path)
    commands, processes = [], []
    if not job.get("commands"):
        raise ValueError("source job lacks commands")
    for index, command in enumerate(job["commands"]):
        if command[-1] != stage or len(command) != 5 or command[1:3] != ["-B", "-u"] or Path(command[3]).resolve() != (source / "source/scripts/run_allocflow_transfer.py").resolve():
            raise ValueError("source command differs from registered stage")
        payload_path, running_path, result_path = _command_paths(root, job, index)
        payload, running, result = [_read(p) for p in (payload_path, running_path, result_path)]
        if (any(record.get("job_digest") != digest for record in (payload, running, result))
                or payload.get("command") != command or payload.get("cwd") != job["cwd"]
                or payload.get("env", {}) != job.get("env", {})
                or Path(payload.get("running", "")).resolve() != running_path.resolve()
                or Path(payload.get("result", "")).resolve() != result_path.resolve()
                or type(result.get("exit_code")) is not int or result["exit_code"] != 0):
            raise ValueError("source command payload/result identity or exit-code mismatch")
        processes.extend(_exited(running.get(key)) for key in ("wrapper", "child"))
        for path in (payload_path, running_path, result_path):
            proofs[str(path.resolve())] = _sha(path)
        log = Path(payload["log"])
        if not log.is_file():
            raise ValueError("source command log missing")
        proofs[str(log.resolve())] = _sha(log)
        commands.append(dict(index=index, command=command, result=str(result_path.resolve()),
                             result_sha256=_sha(result_path), exit_code=0, finished_at=result.get("finished_at")))
    if state.get("child") is not None:
        processes.append(_exited(state["child"]))
    return dict(job_id=job["id"], job_digest=digest, state=state["state"], state_sha256=_sha(state_path),
                state_reason=state.get("reason"), commands=commands, processes=processes,
                control_plane_discrepancy=state["state"] == "failed")


def _parent_failed(parent):
    if parent.get("stage") != "complete" or set(parent.get("selected", {})) != {"L", "S"}:
        raise ValueError("parent report is not complete")
    selected, history = parent["selected"], parent["history"]
    if not any(selected.values()):
        if history.get("status") != "not_entered":
            raise ValueError("parent history state inconsistent")
        return ["L", "S"]
    if history.get("status") != "complete":
        raise ValueError("parent history incomplete")
    for side in ("L", "S"):
        if selected[side] is not None and type(history.get("accepted", {}).get(side)) is not bool:
            raise ValueError("parent acceptance missing")
    return [side for side in ("L", "S") if selected[side] is None or not history["accepted"][side]]


def _checkpoint(path, head, panel_sha, proofs):
    receipt_path = path.with_suffix(".json")
    receipt = _read(receipt_path)
    side, kind, seed = head.split("_")
    if (receipt.get("status") != "complete" or receipt.get("trained") is not True or receipt.get("cash") is not False
            or receipt.get("side") != side or receipt.get("kind") != kind or receipt.get("seed") != int(seed)
            or receipt.get("steps") != 500):
        raise ValueError(f"completed head receipt identity/budget mismatch: {head}")
    _checked(path, receipt["checkpoint_sha256"], proofs)
    proofs[str(receipt_path.resolve())] = _sha(receipt_path)
    state = torch.load(path, map_location="cpu", weights_only=False)
    required = {"net", "il", "opt", "torch_rng", "numpy_rng", "sampler_seed", "logs", "panel_sha256", "step"}
    if (not isinstance(state, dict) or required - state.keys() or state["step"] != 500
            or state["panel_sha256"] != panel_sha or state["sampler_seed"] != int(seed) * 100000 + 499):
        raise ValueError(f"head training-state identity/budget mismatch: {head}")
    if (not all(isinstance(state[k], dict) and state[k] for k in ("net", "il", "opt", "numpy_rng"))
            or not torch.is_tensor(state["torch_rng"]) or state["torch_rng"].numel() == 0
            or not {"state", "param_groups"}.issubset(state["opt"]) or not state["opt"]["param_groups"]
            or [row.get("step") for row in state["logs"]] != list(range(1, 501))):
        raise ValueError(f"head lacks complete optimizer/IL/RNG state: {head}")
    for key in ("net", "il"):
        if any(not torch.is_tensor(value) or not torch.isfinite(value).all() for value in state[key].values()):
            raise ValueError(f"nonfinite head tensor: {head}/{key}")
    return dict(head=head, steps=500, checkpoint_sha256=receipt["checkpoint_sha256"],
                receipt_sha256=_sha(receipt_path), panel_sha256=panel_sha)


def recovery_inputs(root, source=None):
    """Complete existing inputs for freezing this acceptance producer."""
    root = Path(root).resolve()
    source = _source(root, source).resolve()
    paths = {source / "manifest.json", source / "jobs.json"}
    manifest = _read(source / "manifest.json")
    paths.update(Path(name) for name in manifest["files"])
    paths.update(source / name for name in SHARED)
    paths.update(source / (head + ext) for head in HEADS for ext in (".pt", ".json"))
    parent = root / "outputs/allocflow_transfer_small_v1/a002"
    paths.update((parent / "manifest.json", parent / "complete.json"))
    paths.update(parent / name for name in _read(parent / "complete.json")["files"])
    paths.add(root / "outputs/research_worker_v1/queue/state/allocflow_transfer_a002_report.json")
    for phase in ("train", "validation"):
        paths.update(Path(name) for name in _read(source / f"{phase}_panel.json").get("inputs", {}))
    for job in _read(source / "jobs.json"):
        state = root / "outputs/research_worker_v1/queue/state" / (job["id"] + ".json")
        if state.exists():
            paths.add(state)
        for index in range(len(job["commands"])):
            command_paths = _command_paths(root, job, index)
            paths.update(path for path in command_paths if path.exists())
            if command_paths[0].exists():
                log = Path(_read(command_paths[0])["log"])
                if log.exists():
                    paths.add(log)
    return sorted(path.resolve() for path in paths)


def accept_recovery(root, source=None, dest=None):
    """Accept complete artifacts into a new immutable directory, without training."""
    root = Path(root).resolve()
    source = _source(root, source).resolve()
    dest = (root / "outputs/allocflow_transfer_recovery_v1/a001/accepted" if dest is None else Path(dest))
    dest = (dest if dest.is_absolute() else root / dest).resolve()
    if source == dest or source in dest.parents or dest in source.parents:
        raise ValueError("recovery destination overlaps original source")
    proofs = {}
    manifest = _verify_manifest(source / "manifest.json", proofs)
    jobs_path = source / "jobs.json"
    jobs = _read(jobs_path)
    if len({j["id"] for j in jobs}) != len(jobs):
        raise ValueError("duplicate source job IDs")
    proofs[str(jobs_path)] = _sha(jobs_path)
    by_stage = {}
    for job in jobs:
        if len(job.get("commands", [])) != 1:
            raise ValueError("source jobs must have one explicit stage")
        stage = job["commands"][0][-1]
        if stage in by_stage:
            raise ValueError("duplicate source stage")
        by_stage[stage] = job
        # No original command may be running while artifacts are accepted.
        for index in range(len(job["commands"])):
            running = _command_paths(root, job, index)[1]
            if running.exists():
                record = _read(running)
                if record.get("job_digest") != _digest(job):
                    raise ValueError("running command digest differs from source job")
                for key in ("wrapper", "child"):
                    _exited(record.get(key))
    parent_dir = root / "outputs/allocflow_transfer_small_v1/a002"
    condition = _read(source / "condition.json")
    _checked(parent_dir / "manifest.json", condition["parent_manifest_sha256"], proofs)
    parent = _read(parent_dir / "complete.json")
    _checked(parent_dir / "complete.json", condition["parent_report_sha256"], proofs)
    for name, expected in parent["files"].items():
        _checked(parent_dir / name, expected, proofs)
    parent_state_path = root / "outputs/research_worker_v1/queue/state/allocflow_transfer_a002_report.json"
    if (_read(parent_state_path).get("state") != "done" or condition.get("failed_sides") != _parent_failed(parent)
            or condition.get("rule") != "only parent business-failed sides"
            or condition.get("hypothesis_registered_before_parent_candidate_validation") is not True):
        raise ValueError("a003 activation differs from original a002 condition")
    proofs[str(parent_state_path)] = _sha(parent_state_path)
    for part in ("2010", "2014", "validation"):
        path = source / f"embeddings_{part}.npz"
        _checked(path, _read(path.with_suffix(".json"))["sha256"], proofs)
        for ext in ("npz", "json"):
            name = f"embeddings_{part}.{ext}"
            _checked(source / name, _sha(parent_dir / name), proofs)
    for phase in ("train", "validation"):
        meta = _read(source / f"{phase}_panel.json")
        if meta.get("status") != "complete" or meta.get("phase") != phase:
            raise ValueError("source panel incomplete")
        _checked(source / f"{phase}_panel.npz", meta["sha256"], proofs)
        for name, expected in meta.get("inputs", {}).items():
            _checked(name, expected, proofs)
    change = _read(source / "native_only_change.json")
    bridge = _read(source / "validation_baseline_bridge.json")
    if (change.get("passed") is not True or {r.get("phase") for r in change.get("comparison", [])} != {"train", "validation"}
            or any(r.get("new_fields") != ["policy_score_L", "policy_score_S"] for r in change["comparison"])
            or bridge.get("passed") is not True or bridge.get("tolerance", float("inf")) > 1e-10):
        raise ValueError("native-only change or original-baseline bridge gate failed")
    evidence = [_job_evidence(root, source, by_stage[stage], stage, proofs) for stage in ("preflight", "reuse", "panels")]
    completed = []
    panel_sha = _sha(source / "train_panel.npz")
    for head in HEADS:
        stage = "train_" + head
        completed.append(_checkpoint(source / (head + ".pt"), head, panel_sha, proofs))
        evidence.append(_job_evidence(root, source, by_stage[stage], stage, proofs, allow_failed=True))
    for receipt in source.glob("[LS]_*.json"):
        if receipt.stem not in HEADS and _read(receipt).get("status") == "complete":
            raise ValueError("additional completed head: freeze a new recovery scope")
    files = {name: _sha(source / name) for name in (*SHARED, *(head + ext for head in HEADS for ext in (".pt", ".json")))}
    proofs.update({str(source / name): expected for name, expected in files.items()})
    receipt = dict(status="accepted", passed=True, source=str(source), source_manifest_sha256=_sha(source / "manifest.json"),
                   source_jobs_sha256=_sha(jobs_path), accepted_heads=list(HEADS), heads=completed, files=files,
                   evidence=evidence, original_failed_states_preserved=True,
                   discrepancies=[e for e in evidence if e["control_plane_discrepancy"]], inputs=proofs)
    if dest.exists():
        old = _read(dest / "recovery.json")
        if any(old.get(k) != receipt[k] for k in ("status", "passed", "source", "source_manifest_sha256", "source_jobs_sha256", "accepted_heads", "files", "inputs")):
            raise ValueError("published recovery differs; refuse overwrite")
        for name, expected in old["files"].items():
            if _sha(dest / name) != expected:
                raise ValueError("published recovery artifact SHA mismatch")
        return old
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".accept-", dir=dest.parent))
    try:
        for name, expected in files.items():
            shutil.copy2(source / name, staging / name)
            if _sha(staging / name) != expected:
                raise ValueError("source artifact changed during acceptance")
        (staging / "recovery.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
        # Atomic directory publication; an existing destination is never replaced.
        os.rename(staging, dest)
    finally:
        if staging.exists():
            for file in staging.iterdir():
                file.unlink()
            staging.rmdir()
    return receipt
