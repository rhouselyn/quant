import importlib.util
import json
from pathlib import Path
import subprocess

import pytest


spec = importlib.util.spec_from_file_location('resume_chat', Path(__file__).parents[1] / 'scripts/resume_research_chat.py')
callback = importlib.util.module_from_spec(spec)
spec.loader.exec_module(callback)
THREAD = '00000000-0000-4000-8000-000000000001'


def make_config(tmp_path, state='done'):
    states = tmp_path / 'worker/queue/state'
    states.mkdir(parents=True)
    (states / 'job.json').write_text(json.dumps({'state': state}))
    prompt = tmp_path / 'prompt.txt'
    prompt.write_text('Review the completed experiment; do not train.')
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(dict(thread_id=THREAD, output_dir=str(tmp_path / 'out'),
        worker_root=str(tmp_path / 'worker'), job_ids=['job'], prompt_file=str(prompt),
        codex=str(tmp_path / 'codex.exe'), workspace=str(tmp_path))))
    return config


def fake(reply_thread=THREAD, code=0, completed=True):
    def invoke(command, **kwargs):
        assert '--last' not in command and command[5] == THREAD
        assert 'Original batch terminal states' in kwargs['input']
        kwargs['stdout'].write(json.dumps(dict(type='thread.started', thread_id=reply_thread)) + '\n')
        kwargs['stdout'].write(json.dumps(dict(type='turn.completed' if completed else 'turn.failed')) + '\n')
        Path(command[command.index('-o')+1]).write_text('review result')
        return subprocess.CompletedProcess(command, code)
    return invoke


def test_success_is_one_shot(tmp_path):
    config = make_config(tmp_path)
    assert callback.run(config, fake()) == 0
    assert callback.run(config, lambda *a, **k: pytest.fail('duplicate dispatch')) == 0


@pytest.mark.parametrize('state', ['failed', 'BLOCKED'])
def test_failure_terminal_also_wakes(tmp_path, state):
    assert callback.run(make_config(tmp_path, state), fake()) == 0


def test_running_batch_does_not_dispatch(tmp_path):
    config = make_config(tmp_path, 'running')
    with pytest.raises(ValueError, match='not terminal'):
        callback.run(config, fake())
    assert not (tmp_path / 'out/dispatch.json').exists()


@pytest.mark.parametrize('invoke', [fake(code=1), fake(completed=False), fake(reply_thread='wrong-thread')])
def test_false_success_rejected(tmp_path, invoke):
    config = make_config(tmp_path)
    assert callback.run(config, invoke) == 1
    assert callback.run(config, lambda *a, **k: pytest.fail('failed dispatch retried')) == 1


def test_ambiguous_dispatch_is_not_repeated(tmp_path):
    config = make_config(tmp_path)
    (tmp_path / 'out').mkdir()
    (tmp_path / 'out/dispatch.json').write_text('{}')
    with pytest.raises(FileExistsError):
        callback.run(config, fake())
