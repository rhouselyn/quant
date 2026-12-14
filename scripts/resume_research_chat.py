"""One terminal-event callback, executed by the existing durable worker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import uuid


TERMINAL = {'done', 'failed', 'BLOCKED'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf8')
    temp.replace(path)


def run(config_path, invoke=subprocess.run):
    config_path = Path(config_path).resolve()
    config = read(config_path)
    uuid.UUID(config['thread_id'])
    identity = hashlib.sha256(config_path.read_bytes()).hexdigest()
    folder = Path(config['output_dir'])
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / 'result.json'
    if receipt.exists():
        previous = read(receipt)
        if previous['config_sha256'] != identity:
            raise ValueError('callback configuration changed; use a new attempt')
        return 0 if previous['status'] == 'complete' else 1
    states = {name: read(Path(config['worker_root']) / 'queue/state' / (name + '.json'))['state']
              for name in config['job_ids']}
    if not states or any(state not in TERMINAL for state in states.values()):
        raise ValueError('batch is not terminal')
    # An ambiguous crash after dispatch needs inspection, never a duplicate turn.
    with (folder / 'dispatch.json').open('x', encoding='utf8') as stream:
        json.dump(dict(thread_id=config['thread_id'], config_sha256=identity,
                       dispatched_at=time.time(), states=states), stream, indent=2)
    prompt = (Path(config['prompt_file']).read_text(encoding='utf8') +
              '\n\nOriginal batch terminal states:\n' + json.dumps(states, indent=2))
    command = [config['codex'], 'exec', '-C', config['workspace'], 'resume',
               config['thread_id'], '--json', '-o', str(folder / 'followup.md'), '-']
    result = dict(thread_id=config['thread_id'], config_sha256=identity, status='failed')
    try:
        with (folder / 'stdout.jsonl').open('w', encoding='utf8') as out, \
                (folder / 'stderr.log').open('w', encoding='utf8') as err:
            process = invoke(command, input=prompt, text=True, encoding='utf8',
                             cwd=config['workspace'], stdout=out, stderr=err,
                             creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        events = []
        for line in (folder / 'stdout.jsonl').read_text(encoding='utf8').splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        resumed = [e.get('thread_id') for e in events if e.get('type') == 'thread.started']
        completed = any(e.get('type') == 'turn.completed' for e in events)
        failed = any(e.get('type') == 'turn.failed' for e in events)
        reply = folder / 'followup.md'
        ok = (process.returncode == 0 and resumed == [config['thread_id']] and
              completed and not failed and reply.is_file() and bool(reply.read_text(encoding='utf8').strip()))
        result.update(exit_code=process.returncode, resumed_threads=resumed,
                      turn_completed=completed, status='complete' if ok else 'failed')
    except Exception as exc:
        result['error'] = repr(exc)
    result['finished_at'] = time.time()
    write(receipt, result)
    print(json.dumps(result), flush=True)
    return 0 if result['status'] == 'complete' else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    raise SystemExit(run(parser.parse_args().config))
