"""One resumable CPU/GPU worker; host this CLI with Task Scheduler/service."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

import psutil
import weekly_followup_queue as original

TERMINAL = {'done', 'failed', 'BLOCKED'}
EXTERNAL_TERMINAL = TERMINAL | {'complete', 'completed', 'superseded', 'cancelled'}
NO_CONSOLE = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def read(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf8'))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    original.atomic_write_json(path, value)


def digest(value):
    return hashlib.sha256(json.dumps({k: v for k, v in value.items() if not k.startswith('_')},
                                    sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def process_identity(pid=None):
    process = psutil.Process(os.getpid() if pid is None else pid)
    return dict(pid=process.pid, create_time=process.create_time())


def identity_alive(identity):
    if not identity or 'pid' not in identity or 'create_time' not in identity:
        return None
    try:
        p = psutil.Process(int(identity['pid']))
        return abs(p.create_time()-float(identity['create_time'])) < .001 and p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except (psutil.AccessDenied, ValueError, TypeError):
        return None


def children(identity):
    if identity_alive(identity) is not True:
        return []
    try:
        return [process_identity(p.pid) for p in psutil.Process(identity['pid']).children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return []


def lease_status(path):
    lease = read(path)
    if lease is None or not all(k in lease for k in ('pid', 'create_time', 'heartbeat', 'attempt')):
        return 'legacy_or_unknown', lease
    owner = identity_alive(lease)
    descendants = [identity_alive(p) for p in lease.get('children', [])]
    if owner is True:
        return 'live', lease
    if owner is None or any(p is None for p in descendants):
        return 'unknown', lease
    return ('live_children' if any(descendants) else 'dead'), lease


def gpu_processes():
    try:
        result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, timeout=10, check=True,
                                creationflags=NO_CONSOLE)
        return [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def archive_lock(path, root):
    target = Path(root)/'queue/lease_history'/f'{Path(path).name}.{time.time_ns()}.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    Path(path).replace(target)


def lease_value(attempt, child=None, root=None):
    return dict(**process_identity(), attempt=attempt, heartbeat=time.time(),
                children=([child, *children(child)] if child and identity_alive(child) is True else []),
                root=str(Path(root).resolve()) if root else None)


@contextmanager
def worker_lease(root):
    path = Path(root)/'queue/worker.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open('x', encoding='utf8') as stream:
            json.dump(lease_value('worker', root=root), stream)
    except FileExistsError:
        state, owner = lease_status(path)
        # Preserve active children: run_job adopts their command receipts below.
        if state not in {'dead', 'live_children'} or identity_alive(owner) is not False:
            raise RuntimeError(f'Worker lease busy or unverifiable: {path}')
        archive_lock(path, root)
        with path.open('x', encoding='utf8') as stream:
            json.dump(lease_value('worker', root=root), stream)
    try:
        yield path
    finally:
        if identity_alive(read(path)) is True and (read(path) or {}).get('pid') == os.getpid():
            path.unlink()


def validate_jobs(jobs):
    by_id = {j['id']: j for j in jobs}
    if len(by_id) != len(jobs):
        raise ValueError('duplicate job id')
    for j in jobs:
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', j['id']) or not j.get('attempt'):
            raise ValueError('job id/attempt required')
        if not Path(j.get('cwd', '')).is_absolute() or not Path(j.get('hash_manifest', '')).is_absolute():
            raise ValueError('frozen cwd and hash_manifest must be absolute')
        if j.get('resource') not in ('cpu', 'gpu') or not j.get('commands'):
            raise ValueError('resource and commands required')
        if not all(isinstance(c, list) and c and all(isinstance(s, str) for s in c) for c in j['commands']):
            raise ValueError('commands must be nonempty argv lists')
        for dep in [*j.get('needs_states', []), *j.get('order_after', [])]:
            if dep not in by_id:
                raise ValueError(f'unknown dependency {dep}')
    visiting, visited = set(), set()
    def visit(name):
        if name in visiting:
            raise ValueError('dependency cycle')
        if name in visited:
            return
        visiting.add(name)
        for dep in [*by_id[name].get('needs_states', []), *by_id[name].get('order_after', [])]:
            visit(dep)
        visiting.remove(name); visited.add(name)
    for name in by_id:
        visit(name)


def publish_job(root, job):
    root = Path(root)
    jobs = original.scan_jobs(root)
    existing = next((j for j in jobs if j['id'] == job['id']), None)
    if existing is not None and digest(existing) != digest(job):
        raise ValueError('job changed: publish a new attempt/id')
    validate_jobs([j for j in jobs if j['id'] != job['id']] + [job])
    if existing is None:
        write(root/'queue/inbox'/f"{job['id']}.json", job)


def set_state(root, job, state, **values):
    record = dict(original.read_state(root, job['id']) or {})
    record.update(id=job['id'], attempt=job['attempt'], job_digest=digest(job), state=state,
                  worker=process_identity(), heartbeat=time.time(), **values)
    write(Path(root)/'queue/state'/f"{job['id']}.json", record)


def verify_job(root, job, gpu_lock=None):
    if not Path(job['cwd']).is_dir():
        raise ValueError('frozen cwd missing')
    manifest = read(job['hash_manifest'])
    if not manifest or not manifest.get('files'):
        raise ValueError('nonempty input manifest required')
    if manifest.get('python', sys.version) != sys.version or any(
        importlib.metadata.version(package) != version for package, version in manifest.get('versions', {}).items()
    ):
        raise ValueError('job runtime differs from registered environment')
    last = 0.
    for name, expected in manifest['files'].items():
        path = Path(name)
        if not path.is_absolute():
            raise ValueError(f'relative input in manifest: {name}')
        hashed = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1 << 20), b''):
                hashed.update(block)
                if time.monotonic()-last >= 5:
                    state = original.read_state(root, job['id']) or {}
                    live = command_live(root, job, state.get('command_index', 0))
                    heartbeat(root, job, live, gpu_lock)
                    last = time.monotonic()
        if hashed.hexdigest() != expected:
            raise ValueError(f'input hash differs: {name}')
    for name, expected in manifest.get('gates', {}).items():
        gate = read(Path(root)/name)
        if not gate or gate.get('pass') is not True or any(gate.get(k) != v for k, v in expected.items()):
            raise ValueError(f'gate rejected job: {name}')


def command_paths(root, job, index):
    stem = Path(root)/'queue/commands'/f"{job['id']}.{index}"
    return Path(str(stem)+'.payload.json'), Path(str(stem)+'.running.json'), Path(str(stem)+'.result.json')


def command_live(root, job, index):
    _, running, _ = command_paths(root, job, index)
    status = read(running) or {}
    for identity in (status.get('wrapper'), status.get('child')):
        alive = identity_alive(identity)
        if alive is True:
            return identity
        if alive is None and identity:
            raise RuntimeError('command process identity unverifiable')
    return None


def acquire_gpu(root, path, job):
    path = Path(path)
    if path.exists():
        status, lease = lease_status(path)
        own_root = lease and lease.get('root') == str(Path(root).resolve())
        if status == 'live' and lease.get('pid') == os.getpid() and lease.get('attempt') == job['attempt']:
            return True
        if status in {'dead', 'live_children'} and own_root and lease.get('attempt') == job['attempt']:
            state = original.read_state(root, job['id']) or {}
            live = command_live(root, job, state.get('command_index', 0))
            if state.get('job_digest') == digest(job) and live:
                write(path, lease_value(job['attempt'], live, root))
                return True
        if status != 'dead' or not own_root or gpu_processes() != []:
            return False
        archive_lock(path, root)
    try:
        with path.open('x', encoding='utf8') as stream:
            json.dump(lease_value(job['attempt'], root=root), stream)
        return True
    except FileExistsError:
        return False


def heartbeat(root, job=None, child=None, gpu_lock=None):
    value = lease_value(job['attempt'] if job else 'worker', child, root)
    write(Path(root)/'queue/state/heartbeat.json', value)
    worker = Path(root)/'queue/worker.lock'
    if worker.exists() and (read(worker) or {}).get('pid') == os.getpid():
        write(worker, lease_value('worker', child, root))
    if job:
        set_state(root, job, 'running', child=child)
    if gpu_lock:
        write(gpu_lock, value)


def execute_payload(payload_path):
    payload = read(payload_path)
    running, result = Path(payload['running']), Path(payload['result'])
    if result.exists():
        return
    identity = process_identity()
    running.parent.mkdir(parents=True, exist_ok=True)
    try:
        with running.open('x', encoding='utf8') as stream:
            json.dump(dict(wrapper=identity, child=None, job_digest=payload['job_digest']), stream)
    except FileExistsError:
        # A previous worker may have died in the launch-to-state window.
        # Its wrapper owns this command; the new worker will adopt it.
        return
    try:
        env = dict(os.environ, **payload.get('env', {}))
        with Path(payload['log']).open('a', encoding='utf8') as log:
            process = subprocess.Popen(payload['command'], cwd=payload['cwd'], env=env,
                                       stdout=log, stderr=subprocess.STDOUT, creationflags=NO_CONSOLE)
            write(running, dict(wrapper=identity, child=process_identity(process.pid), job_digest=payload['job_digest']))
            code = process.wait()
        write(result, dict(exit_code=code, finished_at=time.time(), job_digest=payload['job_digest']))
    except Exception as exc:
        write(result, dict(exit_code=-1, error=repr(exc), finished_at=time.time(), job_digest=payload['job_digest']))


def run_job(root, job, gpu_lock=None, poll=.2):
    log = Path(root)/'logs'/f"{job['id']}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    codes = []
    for index, command in enumerate(job['commands']):
        payload, running, result = command_paths(root, job, index)
        receipt = read(result)
        if receipt:
            if receipt['job_digest'] != digest(job):
                raise ValueError('receipt belongs to another job')
            while command_live(root, job, index) is not None:
                heartbeat(root, job, command_live(root, job, index), gpu_lock)
                time.sleep(poll)
            codes.append(receipt['exit_code'])
            if codes[-1] != 0:
                break
            continue
        live = command_live(root, job, index)
        if live is None:
            if running.exists() and not job.get('resume_safe'):
                raise RuntimeError('lost command requires a new attempt or resume_safe')
            # Keep prior crash identities as evidence, never overwrite a receipt.
            if running.exists():
                running.replace(Path(str(running)+f'.{time.time_ns()}.history'))
            value = dict(command=command, cwd=job['cwd'], env=job.get('env', {}), log=str(log.resolve()),
                         running=str(running.resolve()), result=str(result.resolve()), job_digest=digest(job))
            write(payload, value)
            set_state(root, job, 'running', command_index=index, exit_codes=codes)
            with log.open('a', encoding='utf8') as launcher_log:
                process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--execute', str(payload.resolve())],
                                           cwd=job['cwd'], stdout=launcher_log, stderr=subprocess.STDOUT,
                                           creationflags=NO_CONSOLE)
            live = process_identity(process.pid)
        last = 0.
        while not result.exists():
            if time.monotonic()-last >= 1:
                heartbeat(root, job, live, gpu_lock)
                last = time.monotonic()
            if identity_alive(live) is not True:
                live = command_live(root, job, index)
                if live is None:
                    # The normal wrapper commits before exit; allow file visibility.
                    time.sleep(poll)
                    if result.exists():
                        break
                    if job.get('resume_safe'):
                        state = original.read_state(root, job['id']) or {}
                        retries = state.get('command_restart_count', 0)+1
                        if retries > int(job.get('max_command_restarts', 3)):
                            raise RuntimeError('command repeatedly exited without a receipt; see job log')
                        set_state(root, job, 'running', command_restart_count=retries)
                        return run_job(root, job, gpu_lock, poll)
                    raise RuntimeError('command exited without an exit-code receipt')
            time.sleep(poll)
        receipt = read(result)
        if receipt['job_digest'] != digest(job):
            raise ValueError('command receipt identity changed')
        # A receipt is committed just before its wrapper exits. Completion
        # and GPU release require that wrapper and actual command to be gone.
        while command_live(root, job, index) is not None:
            heartbeat(root, job, command_live(root, job, index), gpu_lock)
            time.sleep(poll)
        codes.append(receipt['exit_code'])
        if codes[-1] != 0:
            break
    return codes


def run_once(root, gpu_lock, poll=.2):
    root = Path(root)
    for directory in ('queue/inbox', 'queue/state', 'logs'):
        (root/directory).mkdir(parents=True, exist_ok=True)
    jobs = original.scan_jobs(root)
    validate_jobs(jobs)
    heartbeat(root)
    for job in jobs:
        state = original.read_state(root, job['id']) or {}
        if state and state.get('job_digest') != digest(job):
            raise ValueError(f"job mutation: {job['id']}; use a new attempt")
        if state.get('state') in TERMINAL:
            continue
        dependencies = [original.read_state(root, dep) or {} for dep in job.get('needs_states', [])]
        if any(d.get('state') in {'failed', 'BLOCKED'} for d in dependencies):
            set_state(root, job, 'BLOCKED', reason='dependency failed')
            continue
        if any(d.get('state') != 'done' for d in dependencies):
            continue
        if any((original.read_state(root, dep) or {}).get('state') not in TERMINAL for dep in job.get('order_after', [])):
            continue
        if any((read(path) or {}).get('status', (read(path) or {}).get('state')) not in EXTERNAL_TERMINAL
               for path in job.get('order_after_paths', [])):
            continue
        if not all((root/name).is_file() for name in job.get('needs', [])):
            continue
        gpu = job['resource'] == 'gpu'
        if gpu and not acquire_gpu(root, gpu_lock, job):
            set_state(root, job, 'waiting_gpu', owner=read(gpu_lock))
            continue
        try:
            verify_job(root, job, gpu_lock if gpu else None)
            set_state(root, job, 'running')
            codes = run_job(root, job, gpu_lock if gpu else None, poll)
            missing = original.validate_outputs(root, job)
            missing += [name for name in job.get('outputs', []) if Path(name).suffix == '.json'
                        and (root/name).exists() and read(root/name) is None]
            ok = len(codes) == len(job['commands']) and all(c == 0 for c in codes) and not missing
            set_state(root, job, 'done' if ok else 'failed', exit_codes=codes, missing_outputs=missing, finished_at=time.time())
        except Exception as exc:
            set_state(root, job, 'failed', reason=repr(exc), finished_at=time.time(),
                      error_type=type(exc).__name__, error_errno=getattr(exc, 'errno', None),
                      error_winerror=getattr(exc, 'winerror', None),
                      error_filename=getattr(exc, 'filename', None), error_filename2=getattr(exc, 'filename2', None),
                      error_traceback=traceback.format_exc())
        finally:
            lease = read(gpu_lock)
            if gpu and lease and lease.get('pid') == os.getpid() and lease.get('attempt') == job['attempt']:
                if command_live(root, job, (original.read_state(root, job['id']) or {}).get('command_index', 0)) is None:
                    Path(gpu_lock).unlink()
        return True
    return False


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path)
    parser.add_argument('--gpu-lock', type=Path)
    parser.add_argument('--poll', type=float, default=2.)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--execute', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.execute:
        execute_payload(args.execute)
        return
    if args.root is None or args.gpu_lock is None:
        parser.error('--root and --gpu-lock required')
    args.root = args.root.resolve()
    if Path(sys.executable).stem.lower() == 'pythonw':
        log = args.root / 'logs' / 'worker_host.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = log.open('a', buffering=1, encoding='utf8')
        print(f'Worker start: {time.time():.3f} PID {os.getpid()} from {Path(__file__).resolve()}')
    with worker_lease(args.root):
        while True:
            ran = run_once(args.root, args.gpu_lock.resolve())
            if args.once:
                return
            if not ran:
                time.sleep(args.poll)


if __name__ == '__main__':
    main()
