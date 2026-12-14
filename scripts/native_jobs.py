"""Frozen local attempts for the endogenous stock/decision transformer."""
import importlib.metadata
from pathlib import Path
import re
import shutil
import sys

import hybrid_persistent as h

ROOT, O, OUT = h.ROOT,h.O,h.OUT
read,save,sha = h.read,h.save,h.sha


def stage_root(batch,attempt='a001'):
    return O/(batch+'_v1')/attempt


def upstream(batch,fields,attempt='a001'):
    d = stage_root(batch,attempt)
    evidence = ROOT/'docs/evidence'/('20261214_'+batch)
    archive = read(evidence/'archive.json')
    files = [d/'summary.json',d/'manifest.json',d/'jobs.json',evidence/'archive.json',evidence/'receipts.json']
    for f in files:
        if f.name!='archive.json':
            assert sha(f)==archive[f.name],f
    summary = read(d/'summary.json')
    for name in fields:
        f = d/name
        assert sha(f)==summary['files'][name],f
        files.append(f)
    return files,read(d/'jobs.json')[-1]['id']


def launch(entry,attempt,protocol,files,modules,stages,needs,gpu,priority=65):
    import durable_research_worker as worker
    h.recovery_test()
    assert re.fullmatch(r'a[0-9]{3}',attempt) and set(gpu)<=set(stages) and len(needs)>0
    name = entry.stem.removeprefix('run_')
    root = stage_root(name,attempt)
    src,manifest,plan = root/'source',root/'manifest.json',root/'jobs.json'
    central = O/'research_worker_v1'
    if not plan.exists():
        hashes = {str(p.resolve()):sha(p) for p in files}
        src.mkdir(parents=True,exist_ok=False)
        for p in dict.fromkeys((entry,Path(__file__),Path(h.__file__),protocol,*modules)):
            assert not (src/p.name).exists()
            shutil.copy2(p,src)
        hashes.update({str(p):sha(p) for p in src.iterdir()})
        worker.write(manifest,dict(files=hashes,attempt=attempt,python=sys.version,
                     versions={k:importlib.metadata.version(k) for k in ('numpy','torch','pandas','pyarrow','PyYAML')}))
        jobs = []
        for k,outputs in stages.items():
            assert outputs and all(not (root/f).exists() for f in outputs)
            cuda = k in gpu
            jobs.append(dict(id=f'{name}_{attempt}_{k}',attempt=f'{name}-{attempt}',
                resource='gpu' if cuda else 'cpu',cwd=str(src),hash_manifest=str(manifest),
                priority=priority,resume_safe=True,commands=[[sys.executable,'-B','-u',str(src/entry.name),k]],
                outputs=[str(root/f) for f in outputs],needs_states=[jobs[-1]['id']] if jobs else list(dict.fromkeys(needs)),
                env=dict(QUANT_PROJECT_ROOT=str(ROOT),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                         OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
                         CUBLAS_WORKSPACE_CONFIG=':4096:8',CUDA_VISIBLE_DEVICES='0' if cuda else '')))
        worker.validate_jobs(worker.original.scan_jobs(central)+jobs)
        worker.write(plan,jobs)
    for job in read(plan):
        worker.publish_job(central,job)
    print(plan,flush=True)


def hashes(root):
    files = {}
    for job in read(root/'jobs.json'):
        for item in job['outputs']:
            f = Path(item)
            if f.name!='summary.json':
                assert f.is_relative_to(root) and f.stat().st_size>0
                files[f.relative_to(root).as_posix()] = sha(f)
    return files
