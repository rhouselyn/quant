"""Transient Windows reader locks must not turn queue heartbeats into failures."""
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import threading
import time

import pytest


SPEC = importlib.util.spec_from_file_location(
    "atomic_queue_io_test", Path(__file__).parents[1] / "scripts/weekly_followup_queue.py")
queue = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(queue)


def _windows_api():
    from ctypes import wintypes
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                               ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    api.CreateFileW.restype = wintypes.HANDLE
    api.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                            ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    api.ReadFile.restype = wintypes.BOOL
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    api.CloseHandle.restype = wintypes.BOOL
    return api


def _open_windows_reader(api, path, share):
    handle = api.CreateFileW(str(path), 0x80000000, share, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    return handle


def _read_json(path):
    if os.name != "nt":
        return json.loads(path.read_text(encoding="utf8"))
    from ctypes import wintypes
    api = _windows_api()
    # Observations must permit deletion, so the test reader never creates a lock.
    handle = _open_windows_reader(api, path, 1 | 2 | 4)
    try:
        buffer = ctypes.create_string_buffer(65536)
        count = wintypes.DWORD()
        if not api.ReadFile(handle, buffer, len(buffer), ctypes.byref(count), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return json.loads(buffer.raw[:count.value].decode("utf8"))
    finally:
        api.CloseHandle(handle)


def test_atomic_replace_retries_two_transient_permission_errors(tmp_path, monkeypatch):
    target = tmp_path / "heartbeat.json"
    target.write_text('{"step": 450}', encoding="utf8")
    replace, calls = os.replace, []
    def transient(source, destination):
        calls.append((Path(source), Path(destination)))
        assert _read_json(target) == {"step": 450}
        assert _read_json(Path(source)) == {"step": 500}
        if len(calls) <= 2:
            raise PermissionError(13, "temporary sharing violation")
        replace(source, destination)
    delays = []
    monkeypatch.setattr(queue.os, "replace", transient)
    monkeypatch.setattr(queue.time, "sleep", delays.append)
    queue.atomic_write_json(target, {"step": 500})
    assert len(calls) == 3 and len(delays) == 2
    assert all(delay > 0 for delay in delays)
    assert _read_json(target) == {"step": 500}
    assert not target.with_name(target.name + ".tmp").exists()


def test_permanent_permission_error_has_bounded_retries_and_keeps_old_value(tmp_path, monkeypatch):
    target = tmp_path / "state.json"
    target.write_text('{"state": "running"}', encoding="utf8")
    error, calls, delays = PermissionError(13, "permanent denial"), [], []
    def denied(*args):
        calls.append(args)
        raise error
    monkeypatch.setattr(queue.os, "replace", denied)
    monkeypatch.setattr(queue.time, "sleep", delays.append)
    with pytest.raises(PermissionError) as caught:
        queue.atomic_write_json(target, {"state": "done"})
    assert caught.value is error
    assert 2 <= len(calls) <= 12 and len(delays) == len(calls) - 1
    assert 0 < sum(delays) < 5
    assert _read_json(target) == {"state": "running"}
    assert _read_json(target.with_name(target.name + ".tmp")) == {"state": "done"}


def test_non_permission_error_is_not_retried(tmp_path, monkeypatch):
    calls, delays = [], []
    def missing(*args):
        calls.append(args)
        raise FileNotFoundError("source disappeared")
    monkeypatch.setattr(queue.os, "replace", missing)
    monkeypatch.setattr(queue.time, "sleep", delays.append)
    with pytest.raises(FileNotFoundError):
        queue.atomic_write_json(tmp_path / "state.json", {"state": "done"})
    assert len(calls) == 1 and not delays


def test_durable_heartbeat_keeps_running_after_one_permission_error(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "atomic_queue_worker_test", Path(__file__).parents[1] / "scripts/durable_research_worker.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    monkeypatch.setattr(worker, "original", queue)
    monkeypatch.setattr(worker, "process_identity", lambda: dict(pid=123, create_time=1.))
    replace, denied, delays = os.replace, [], []
    def transient(source, destination):
        if Path(destination).name == "heartbeat.json" and not denied:
            denied.append(destination)
            raise PermissionError(13, "temporary heartbeat reader lock")
        replace(source, destination)
    monkeypatch.setattr(queue.os, "replace", transient)
    monkeypatch.setattr(queue.time, "sleep", delays.append)
    worker.heartbeat(tmp_path, dict(id="synthetic", attempt="atomic-io-test"))
    assert len(denied) == len(delays) == 1
    assert _read_json(tmp_path / "queue/state/heartbeat.json")["attempt"] == "atomic-io-test"
    assert _read_json(tmp_path / "queue/state/synthetic.json")["state"] == "running"


@pytest.mark.skipif(os.name != "nt", reason="native Windows sharing contract")
def test_windows_reader_without_delete_share_releases_before_retry_budget(tmp_path):
    target = tmp_path / "heartbeat.json"
    target.write_text('{"step": 450}', encoding="utf8")
    api = _windows_api()
    locked = _open_windows_reader(api, target, 1 | 2)
    observed, errors = [], []
    def release():
        try:
            time.sleep(.12)
            observed.append(_read_json(target))
        except BaseException as error:
            errors.append(error)
        finally:
            api.CloseHandle(locked)
    reader = threading.Thread(target=release)
    reader.start()
    started = time.monotonic()
    try:
        queue.atomic_write_json(target, {"step": 500})
    finally:
        reader.join(timeout=2)
    assert not reader.is_alive() and not errors
    assert observed == [{"step": 450}]
    assert .1 <= time.monotonic() - started < 5
    assert _read_json(target) == {"step": 500}
    assert not target.with_name(target.name + ".tmp").exists()
