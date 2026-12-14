"""Synthetic a005 activation/reuse gates; no candidate evaluation or training."""
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest


SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("allocflow_box_runner_test", SCRIPTS / "run_allocflow_transfer.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf8")


@pytest.fixture
def parent(tmp_path, monkeypatch):
    root = Path("\\\\?\\" + str(tmp_path.resolve())) if os.name == "nt" else tmp_path
    old, out = root / "a004", root / "a005"
    old.mkdir(); out.mkdir()
    dump(old / "manifest.json", {"parent": "a004"}); dump(old / "jobs.json", [])
    original_condition = {"failed_sides": ["L", "S"], "parent": "a002"}
    dump(old / "condition.json", original_condition)
    for name in runner.PARENT_SHARED:
        path = old / name
        if path.exists(): continue
        if path.suffix == ".npz":
            path.write_bytes(b"exact immutable parent array: " + name.encode())
            dump(path.with_suffix(".json"), {"sha256": runner.sha(path)})
        elif not path.exists():
            dump(path, {"passed": True})
    # Parent model artifacts must never be adopted for this scientific factor.
    (old / "S_DET_42.pt").write_bytes(b"old model must not be loaded/copied")
    dump(old / "S_DET_42.json", {"status": "complete", "steps": 500})
    report = dict(stage="complete", selected=dict(L=None, S=None), history=dict(status="not_entered"),
                  condition=original_condition, files={p.name: runner.sha(p) for p in old.glob("*.json")})
    dump(old / "complete.json", report)
    state = root / "outputs/research_worker_v1/queue/state/allocflow_transfer_a004_report.json"
    dump(state, {"state": "done"})
    monkeypatch.setattr(runner, "ROOT", root); monkeypatch.setattr(runner, "OUT", out); monkeypatch.setattr(runner, "PARENT", old)
    runner.condition_gate()
    return root, old, out, report, state


def test_parent_failure_is_filtered_to_short_only_and_done_is_required(parent):
    _, old, out, report, state = parent
    assert runner.active_sides() == ("S",)
    # A failed long side alone cannot trigger this trial.
    report.update(selected=dict(L=None, S="S_FLOW_RL_ens"), history=dict(status="complete", accepted=dict(S=True)))
    dump(old / "complete.json", report)
    assert runner.condition_gate()["failed_sides"] == []
    report.update(selected=dict(L="L_FLOW_RL_ens", S=None), history=dict(status="complete", accepted=dict(L=True)))
    dump(old / "complete.json", report)
    assert runner.condition_gate()["failed_sides"] == ["S"]
    dump(state, {"state": "failed"})
    with pytest.raises(AssertionError, match="parent report"):
        runner.condition_gate()


def test_exact_parent_panels_reused_no_head_adoption_or_regeneration(parent, monkeypatch):
    _, old, out, _, _ = parent
    condition = (out / "condition.json").read_bytes()
    runner.reuse_embeddings()
    def forbidden(*args, **kwargs): raise AssertionError("data regeneration forbidden")
    import allocflow_data
    monkeypatch.setattr(allocflow_data, "prepare_panel", forbidden)
    monkeypatch.setattr(allocflow_data, "baseline_bridge", forbidden)
    monkeypatch.setattr(runner, "load_panel", forbidden)
    runner.main("panels")
    for name in runner.PARENT_SHARED:
        if name != "condition.json": assert (out / name).read_bytes() == (old / name).read_bytes()
    assert (out / "condition.json").read_bytes() == condition
    assert not (out / "S_DET_42.pt").exists() and not (out / "S_DET_42.json").exists()
    assert runner.read(out / "reuse.json")["reused_heads"] == []
    def fresh_training(phase): raise RuntimeError("fresh training panel reached")
    monkeypatch.setattr(runner, "load_panel", fresh_training)
    with pytest.raises(RuntimeError, match="fresh training"):
        runner.train("S", "DET", 42)
    runner.train("L", "DET", 42)
    assert runner.read(out / "L_DET_42.json")["reason"] == "side outside the a005 short-only trigger"
    assert not runner.read(out / "L_DET_42.json")["trained"]


def test_cash_is_disabled_even_if_an_old_trigger_says_true(parent, monkeypatch):
    _, _, out, _, _ = parent
    dump(out / "fixed_validation.json", {"cash_trigger": True})
    def forbidden(*args, **kwargs): raise AssertionError("cash computation forbidden")
    monkeypatch.setattr(runner, "load_panel", forbidden)
    monkeypatch.setattr(runner.policy, "PolicyHead", forbidden)
    for kind in ("GAUSS", "FLOW"):
        runner.train("S", kind, 42, cash=True)
        assert runner.read(out / f"cash_{kind}_42.json")["status"] == "not_triggered"
    runner.main("cash_validation")
    assert runner.read(out / "cash_validation.json")["status"] == "not_triggered"


def test_missing_scalar_arms_remain_in_six_test_statistical_family(parent):
    empty = pd.DataFrame(columns=["arm", "fee", "date", "net"])
    rows = runner.statistics(empty)
    assert len(rows) == 6 and all(row["p_one_sided"] == 1 and row["skipped"] for row in rows)


def test_parent_hash_or_copied_array_drift_fails_closed(parent):
    _, old, out, _, _ = parent
    runner.reuse_parent_data()
    (out / "train_panel.npz").write_bytes(b"changed local panel")
    with pytest.raises(AssertionError, match="existing parent-data"):
        runner.reuse_parent_data()
    (old / "train_panel.npz").write_bytes(b"changed parent panel")
    with pytest.raises(AssertionError, match="array SHA"):
        runner.parent_shared_receipt()


def test_publisher_uses_local_bundle_parent_only_dependencies_and_no_recovery(parent, monkeypatch):
    root, old, out, _, _ = parent
    bundle = root / "bundle"
    scripts = ("run_allocflow_transfer.py", "allocflow_policy.py", "allocflow_ledger.py", "allocflow_data.py")
    tests = ("test_allocflow_policy.py", "test_allocflow_ledger.py", "test_allocflow_native_scores.py", "test_allocflow_box_revision.py")
    paths = [*("scripts/"+s for s in scripts), *("tests/"+s for s in tests), runner.PROTOCOL, runner.REVISION,
             "docs/research_20261210_allocflow_transfer_a002_protocol.md", "docs/research_20261210_allocflow_transfer_a003_protocol.md",
             "docs/research_20261211_allocflow_transfer_recovery_a004.md",
             "docs/evidence/20261210_allocflow_transfer_execution/a005_action_space_geometry.json",
             "docs/evidence/20261210_allocflow_transfer_execution/short_roster_correction.json"]
    for relative in paths:
        file = bundle / relative; file.parent.mkdir(parents=True, exist_ok=True); file.write_text(relative, encoding="utf8")
    model, snapshot = root / "model", root / "snapshot"
    model.mkdir(); snapshot.mkdir()
    for name in ("config.yaml", "preprocessing.json", "epoch_8.pt"): (model/name).write_bytes(b"external asset")
    dump(snapshot / "manifest.json", {"files": {}})
    monkeypatch.setattr(runner, "__file__", str(bundle / "scripts/run_allocflow_transfer.py"))
    monkeypatch.setattr(runner, "model_spec", lambda part: ({"run": str(model)}, snapshot, root / "anchor.npy"))
    monkeypatch.setattr(runner, "LIB", root / "library")
    import allocflow_data
    monkeypatch.setattr(allocflow_data, "native_score_inputs", lambda root: [])
    published = []
    monkeypatch.setitem(sys.modules, "durable_research_worker", SimpleNamespace(validate_jobs=lambda jobs: None,
        original=SimpleNamespace(scan_jobs=lambda root: []), publish_job=lambda root, job: published.append(job)))
    runner.publish()
    assert published[0]["needs_states"] == ["allocflow_transfer_a005_publish", "allocflow_transfer_a004_report"]
    assert all(j["id"].startswith("allocflow_transfer_a005_") for j in published)
    manifest = runner.read(out / "manifest.json")["files"]
    for relative in paths: assert (out / "source" / relative).read_bytes() == (bundle / relative).read_bytes()
    for name in ("complete.json", "manifest.json", "jobs.json", *runner.PARENT_SHARED):
        assert manifest[str((old / name).resolve())] == runner.sha(old / name)
    assert not (out / "source/scripts/allocflow_recovery.py").exists()
