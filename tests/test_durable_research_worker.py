import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import psutil
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import durable_research_worker as worker


def fixture_root(tmp_path):
    root = tmp_path/'queue_root'
    cwd = tmp_path/'frozen'
    cwd.mkdir()
    source = cwd/'input.txt'
    source.write_text('immutable')
    manifest = cwd/'manifest.json'
    manifest.write_text(json.dumps(dict(files={str(source):hashlib.sha256(source.read_bytes()).hexdigest()})))
    return root, cwd, manifest


def job(root, cwd, manifest, name, command=None, **values):
    output = root/f'{name}.txt'
    code = "from pathlib import Path; Path(%r).parent.mkdir(parents=True,exist_ok=True); Path(%r).write_text('ok')" % (str(output), str(output))
    return dict(id=name, attempt=name, cwd=str(cwd), hash_manifest=str(manifest), resource='cpu',
                commands=[command or [sys.executable,'-c',code]], outputs=[] if command else [str(output)],
                resume_safe=True, **values)


def drain(root, lock):
    for _ in range(12):
        if not worker.run_once(root, lock, poll=.01):
            break


def test_failed_dependency_blocks_but_order_and_unrelated_continue(tmp_path):
    root, cwd, manifest = fixture_root(tmp_path)
    fail = job(root,cwd,manifest,'fail',command=[sys.executable,'-c','raise SystemExit(3)'],priority=1)
    consumer = job(root,cwd,manifest,'consumer',needs_states=['fail'],priority=2)
    ordered = job(root,cwd,manifest,'ordered',order_after=['fail'],priority=3)
    for item in (fail,consumer,ordered):
        worker.publish_job(root,item)
    drain(root,tmp_path/'unused_gpu.lock')
    assert [worker.original.read_state(root,n)['state'] for n in ('fail','consumer','ordered')] == ['failed','BLOCKED','done']
    assert worker.original.read_state(root,'fail')['exit_codes'] == [3]


def test_done_never_repeats_and_changed_id_is_rejected(tmp_path):
    root, cwd, manifest = fixture_root(tmp_path)
    item=job(root,cwd,manifest,'ok')
    worker.publish_job(root,item)
    drain(root,tmp_path/'unused.lock')
    Path(item['outputs'][0]).unlink()
    worker.publish_job(root,item)
    drain(root,tmp_path/'unused.lock')
    assert not Path(item['outputs'][0]).exists()
    changed=dict(item,priority=77)
    with pytest.raises(ValueError,match='new attempt'):
        worker.publish_job(root,changed)
    worker.write(root/'queue/inbox/ok.json',changed)
    with pytest.raises(ValueError,match='mutation'):
        worker.run_once(root,tmp_path/'unused.lock')


def test_new_attempt_and_graph_validation(tmp_path):
    root,cwd,manifest=fixture_root(tmp_path)
    first=job(root,cwd,manifest,'a1',command=[sys.executable,'-c','raise SystemExit(1)'])
    second=job(root,cwd,manifest,'a2')
    worker.publish_job(root,first);drain(root,tmp_path/'unused.lock')
    worker.publish_job(root,second);drain(root,tmp_path/'unused.lock')
    assert worker.original.read_state(root,'a1')['state']=='failed'
    assert worker.original.read_state(root,'a2')['state']=='done'
    with pytest.raises(ValueError,match='cycle'):
        worker.validate_jobs([dict(first,needs_states=['a2']),dict(second,needs_states=['a1'])])
    with pytest.raises(ValueError,match='unknown'):
        worker.validate_jobs([dict(first,needs_states=['unknown'])])


def test_lease_pid_reuse_children_and_unknown_gpu_are_preserved(tmp_path,monkeypatch):
    root,cwd,manifest=fixture_root(tmp_path)
    lock=tmp_path/'gpu.lock'
    current=worker.process_identity()
    reused=dict(current,create_time=current['create_time']+60,attempt='test',heartbeat=time.time(),children=[current],root=str(root))
    worker.write(lock,reused)
    assert worker.identity_alive(reused) is False
    assert worker.lease_status(lock)[0]=='live_children'
    monkeypatch.setattr(worker,'gpu_processes',lambda:None)
    item=dict(job(root,cwd,manifest,'test'),resource='gpu')
    assert not worker.acquire_gpu(root,lock,item)
    assert lock.exists()
    reused['children']=[]
    worker.write(lock,reused)
    assert worker.lease_status(lock)[0]=='dead'
    assert not worker.acquire_gpu(root,lock,item)
    monkeypatch.setattr(worker,'gpu_processes',lambda:[])
    assert worker.acquire_gpu(root,lock,item)
    assert worker.read(lock)['create_time']==current['create_time']


def test_legacy_gpu_busy_does_not_block_cpu(tmp_path):
    root,cwd,manifest=fixture_root(tmp_path)
    lock=tmp_path/'gpu.lock';lock.write_text(json.dumps({'pid':123,'task':'legacy'}))
    gpu=dict(job(root,cwd,manifest,'gpu',priority=1),resource='gpu')
    cpu=job(root,cwd,manifest,'cpu',priority=2)
    worker.publish_job(root,gpu);worker.publish_job(root,cpu)
    drain(root,lock)
    assert worker.original.read_state(root,'gpu')['state']=='waiting_gpu'
    assert worker.original.read_state(root,'cpu')['state']=='done'
    assert worker.read(lock)=={'pid':123,'task':'legacy'}


def test_fresh_gpu_lease_uses_exclusive_lock_not_persistent_system_contexts(tmp_path,monkeypatch):
    root,cwd,manifest=fixture_root(tmp_path)
    lock=tmp_path/'gpu.lock'
    monkeypatch.setattr(worker,'gpu_processes',lambda:[26544,28140])
    item=dict(job(root,cwd,manifest,'fresh'),resource='gpu')
    assert worker.acquire_gpu(root,lock,item)
    assert worker.read(lock)['attempt']=='fresh'


def test_external_order_only_and_manifest_failure(tmp_path):
    root,cwd,manifest=fixture_root(tmp_path)
    status=tmp_path/'legacy_state.json';worker.write(status,dict(status='training'))
    item=job(root,cwd,manifest,'ordered',order_after_paths=[str(status)])
    worker.publish_job(root,item)
    assert not worker.run_once(root,tmp_path/'unused.lock')
    worker.write(status,dict(status='failed'))
    drain(root,tmp_path/'unused.lock')
    assert worker.original.read_state(root,'ordered')['state']=='done'
    (cwd/'input.txt').write_text('mutated')
    worker.publish_job(root,job(root,cwd,manifest,'changed'))
    drain(root,tmp_path/'unused.lock')
    assert worker.original.read_state(root,'changed')['state']=='failed'
    assert 'hash differs' in worker.original.read_state(root,'changed')['reason']


def test_worker_crash_adopts_existing_command_and_committed_receipt(tmp_path):
    root,cwd,manifest=fixture_root(tmp_path)
    started=tmp_path/'started.txt';finished=tmp_path/'finished.txt'
    code="from pathlib import Path; import time; p=Path(%r); p.write_text(p.read_text()+'x' if p.exists() else 'x'); time.sleep(2); Path(%r).write_text('done')"%(str(started),str(finished))
    item=job(root,cwd,manifest,'recover',command=[sys.executable,'-c',code])
    item['outputs']=[str(finished)]
    worker.publish_job(root,item)
    args=[sys.executable,str(Path(worker.__file__).resolve()),'--root',str(root),'--gpu-lock',str(tmp_path/'unused.lock'),'--once']
    process=subprocess.Popen(args,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        deadline=time.time()+15
        while not started.exists() and time.time()<deadline:
            time.sleep(.05)
        assert started.exists()
        psutil.Process(process.pid).kill();process.wait(timeout=5)
        restarted=subprocess.run(args,capture_output=True,text=True,timeout=20)
        assert restarted.returncode==0,restarted.stderr
        assert worker.original.read_state(root,'recover')['state']=='done'
        assert started.read_text()=='x'
        assert finished.read_text()=='done'
        assert worker.read(worker.command_paths(root,item,0)[2])['exit_code']==0
        assert not (root/'queue/worker.lock').exists()
    finally:
        if process.poll() is None:
            process.kill();process.wait(timeout=5)
