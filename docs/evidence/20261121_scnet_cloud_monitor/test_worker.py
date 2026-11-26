"""No-GPU acceptance fixture; no project training or paid-resource launch."""
import hashlib
import json
import os
from pathlib import Path
import time

root = Path(__file__).resolve().parent
job_id = root.name.removeprefix('scnet-monitor-')
try:
    lock = os.open(root / 'started.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
except FileExistsError:
    raise SystemExit('Worker already launched; inspect existing state')
with os.fdopen(lock, 'w') as f:
    f.write(str(os.getpid()))


def publish(value):
    with (root / 'completion.tmp').open('w') as f:
        json.dump(value, f)
        f.flush()
        os.fsync(f.fileno())
    (root / 'completion.tmp').replace(root / 'completion.json')


tasks = [{'id': 'prepare', 'state': 'running'}, {'id': 'evaluate', 'state': 'waiting'}]
publish({'job_id': job_id, 'tasks': tasks, 'writers_done': False})
time.sleep(15)
(root / 'payload.bin').write_bytes(bytes(range(256)) * 2048)
tasks[0].update(state='complete', exit_code=0)
tasks[1]['state'] = 'running'
publish({'job_id': job_id, 'tasks': tasks, 'writers_done': False})
time.sleep(20)
(root / 'metrics.json').write_text(json.dumps({'status': 'PASS', 'fixture': 'no_gpu', 'job_id': job_id}), encoding='utf-8')
tasks[1].update(state='complete', exit_code=0)
artifacts = []
for name in ('payload.bin', 'metrics.json'):
    with (root / name).open('rb') as f:
        os.fsync(f.fileno())
        data = f.read()
    artifacts.append({'name': name, 'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
publish({'job_id': job_id, 'tasks': tasks, 'writers_done': True, 'artifacts': artifacts})
