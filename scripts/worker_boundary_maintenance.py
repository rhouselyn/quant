"""Hold a single central-worker boundary until its verified host upgrade.

This command never stops/starts a process or changes Task Scheduler. The root
operator may switch the host only while this harmless command owns the worker.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import time


def shared_json(path):
    """Observers must allow Windows atomic replacements of mutable state."""
    path = Path(path)
    if os.name != "nt":
        return json.loads(path.read_text(encoding="utf8"))
    import msvcrt
    from ctypes import wintypes
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                               wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    api.CreateFileW.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = api.CreateFileW(str(path), 0x80000000, 1 | 2 | 4, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except Exception:
        api.CloseHandle(handle)
        raise
    with os.fdopen(fd, "rb") as stream:
        return json.loads(stream.read().decode("utf-8-sig"))


def main(root, target_host, out):
    import hashlib
    import psutil
    import sys
    sys.path.insert(0, str(target_host))
    import weekly_followup_queue as queue
    out.mkdir(parents=True, exist_ok=True)
    expected = shared_json(target_host / "manifest.json")
    for name, value in expected["files"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == value
    started, announced = time.monotonic(), None
    while time.monotonic() - started < 1800:
        owner = shared_json(root / "queue/worker.lock")
        process = psutil.Process(owner["pid"])
        assert abs(process.create_time() - owner["create_time"]) < .001
        command = process.cmdline()
        upgraded = any(str(target_host / "durable_research_worker.py").lower() == x.strip('"').lower() for x in command)
        if owner["pid"] != announced:
            queue.atomic_write_json(out / "ready.json", dict(worker=owner, command=command, upgraded=upgraded,
                                                             target_host=str(target_host), ready_at=time.time()))
            print("maintenance boundary ready", owner["pid"], "upgraded", upgraded, flush=True)
            announced = owner["pid"]
        if upgraded:
            queue.atomic_write_json(out / "complete.json", dict(passed=True, worker=owner, command=command,
                                                                host_manifest_sha256=hashlib.sha256((target_host / "manifest.json").read_bytes()).hexdigest(),
                                                                research_interrupted=False, completed_at=time.time()))
            return
        time.sleep(.5)
    raise TimeoutError("host upgrade not observed within maintenance window; no process was stopped by this command")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--target-host", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.root, args.target_host, args.out)
