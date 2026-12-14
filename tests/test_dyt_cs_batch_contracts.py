from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_dyt_cs_followup as followup
import run_dyt_cs_industry as industry
import run_dyt_cs_recovery_chain_v2 as recovery_chain
import run_dyt_cs_soft_industry as soft_industry


@pytest.mark.parametrize("module", [followup, industry, soft_industry])
def test_freeze_base_dev_materializes_exact_parent_copy(tmp_path, monkeypatch, module):
    parent = tmp_path / "parent"
    out = tmp_path / "out"
    parent.mkdir()
    out.mkdir()
    expected = b"seed: 42\nepochs: 8\n"
    (parent / "base_dev.yaml").write_bytes(expected)
    monkeypatch.setattr(module, "PARENT", parent)
    monkeypatch.setattr(module, "OUT", out)

    target = module.freeze_base_dev()

    assert target == out / "base_dev.yaml"
    assert target.read_bytes() == expected
    assert module.freeze_base_dev() == target


@pytest.mark.parametrize("module", [followup, industry, soft_industry])
def test_freeze_base_dev_rejects_existing_mismatch(tmp_path, monkeypatch, module):
    parent = tmp_path / "parent"
    out = tmp_path / "out"
    parent.mkdir()
    out.mkdir()
    (parent / "base_dev.yaml").write_text("seed: 42\n", encoding="utf8")
    (out / "base_dev.yaml").write_text("seed: 43\n", encoding="utf8")
    monkeypatch.setattr(module, "PARENT", parent)
    monkeypatch.setattr(module, "OUT", out)

    with pytest.raises(AssertionError):
        module.freeze_base_dev()


@pytest.mark.parametrize("status", ["failed", "halted", "dependency_failed"])
def test_soft_industry_blocks_when_parent_failed(tmp_path, monkeypatch, status):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "state.json").write_text(
        '{"status": "' + status + '", "pid": 123}', encoding="utf8"
    )
    monkeypatch.setattr(soft_industry, "PREDECESSOR", parent)

    with pytest.raises(soft_industry.DependencyBlocked):
        soft_industry.wait_predecessor()


def test_soft_industry_blocks_when_parent_process_disappeared(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "state.json").write_text(
        '{"status": "training", "pid": 123}', encoding="utf8"
    )
    monkeypatch.setattr(soft_industry, "PREDECESSOR", parent)
    monkeypatch.setattr(soft_industry.process_helper, "process_alive", lambda _pid: False)

    with pytest.raises(soft_industry.DependencyBlocked):
        soft_industry.wait_predecessor()


def test_soft_industry_accepts_only_complete_parent(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "state.json").write_text(
        '{"status": "complete", "pid": 123}', encoding="utf8"
    )
    monkeypatch.setattr(soft_industry, "PREDECESSOR", parent)

    soft_industry.wait_predecessor()


def configure_chain(tmp_path, monkeypatch):
    out = tmp_path / "chain"
    monkeypatch.setattr(recovery_chain, "OUT", out)
    monkeypatch.setattr(recovery_chain, "STATE", out / "state.json")
    monkeypatch.setattr(recovery_chain, "LOCK", out / "worker.lock")
    monkeypatch.setattr(recovery_chain, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(recovery_chain, "READ_RETRY_SECONDS", 0)
    return out


def test_headless_recovery_batch_requires_complete_state_and_marker(tmp_path, monkeypatch):
    configure_chain(tmp_path, monkeypatch)
    batch = tmp_path / "batch"
    script = tmp_path / "complete.py"
    script.write_text(
        "from pathlib import Path\n"
        "import json\n"
        f"batch=Path({str(batch)!r})\n"
        "(batch/'report').mkdir(parents=True)\n"
        "(batch/'state.json').write_text(json.dumps({'status':'complete'}))\n"
        "(batch/'report/complete.json').write_text(json.dumps({'status':'complete'}))\n",
        encoding="utf8",
    )

    recovery_chain.run_batch("fake", script, batch)

    assert recovery_chain.batch_complete(batch)
    assert "finished fake exit=0" in (recovery_chain.OUT / "fake.log").read_text(encoding="utf8")


def test_headless_recovery_batch_stops_on_nonzero_exit(tmp_path, monkeypatch):
    configure_chain(tmp_path, monkeypatch)
    script = tmp_path / "fail.py"
    script.write_text("raise SystemExit(3)\n", encoding="utf8")

    with pytest.raises(RuntimeError, match="fake exited 3"):
        recovery_chain.run_batch("fake", script, tmp_path / "batch")


def test_recovery_archives_persistently_corrupt_chain_state(tmp_path, monkeypatch):
    configure_chain(tmp_path, monkeypatch)
    recovery_chain.STATE.parent.mkdir(parents=True)
    recovery_chain.STATE.write_text("", encoding="utf8")

    record = recovery_chain.load_recovery_state()

    assert record["status"] == "corrupt_state_archived"
    assert not recovery_chain.STATE.exists()
    assert Path(record["archive"]).is_file()


def test_recovery_archives_dead_batch_locks(tmp_path, monkeypatch):
    configure_chain(tmp_path, monkeypatch)
    monkeypatch.setattr(recovery_chain, "ROOT", tmp_path)
    batch = tmp_path / "outputs/fake_batch"
    shared = tmp_path / "outputs/dataset_v2"
    batch.mkdir(parents=True)
    shared.mkdir(parents=True)
    payload = '{"pid": 999999, "task": "fake_batch"}'
    (batch / "supervisor.lock").write_text(payload, encoding="utf8")
    (shared / "gpu.lock").write_text(payload, encoding="utf8")

    recovery_chain.archive_stale_batch_locks(batch)

    assert not (batch / "supervisor.lock").exists()
    assert not (shared / "gpu.lock").exists()
    assert len(list((recovery_chain.OUT / "recovery_archive").iterdir())) == 2
