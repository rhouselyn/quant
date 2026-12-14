"""Freeze CPU jobs for the hybrid direction audit and publish to the central worker."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import pandas as pd

ROOT = Path(os.environ.get('QUANT_PROJECT_ROOT', Path(__file__).resolve().parents[1]))
OUT = Path(__file__).resolve().parents[1]
O = ROOT/'outputs'
P6 = O/'p6_muon_linear_seeds_v1'
BASE = O/'tail_rerank_v1/oof_source.parquet'
PROTOCOL = ROOT/'docs/research_20261213_hybrid_oof_protocol.md'
SEEDS = range(42, 47)


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def save(p, obj):
    tmp = p.with_suffix(p.suffix+'.tmp')
    if isinstance(obj, pd.DataFrame):
        obj.to_parquet(tmp, index=False)
    else:
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(p)


def cached(path, compute):
    stamp = path.with_suffix('.sha256')
    if stamp.exists():
        assert sha(path) == read(stamp), path
    else:
        save(path, compute())
        save(stamp, sha(path))
    return pd.read_parquet(path)


def recovery_test():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)/'batch.parquet'
        f = pd.DataFrame({'a':[0.5, 1.]})
        save(p, f.iloc[:1])
        pd.testing.assert_frame_equal(cached(p, lambda:f), f)
        pd.testing.assert_frame_equal(cached(p, lambda:1/0), f)
        save(p, f.iloc[:1])
        try:
            cached(p, lambda:f)
        except AssertionError:
            return
        raise RuntimeError('corrupt checkpoint accepted')


def publish(entry, attempt, inputs, products, prerequisites, deps=(), package=False, requirements=None,
            protocol=PROTOCOL, packages=()):
    import durable_research_worker as worker
    recovery_test()
    assert re.fullmatch(r'a[0-9]{3}', attempt)
    name = entry.stem.removeprefix('run_')
    root = O/(name+'_v1')/attempt
    source, manifest, plan = root/'source', root/'manifest.json', root/'jobs.json'
    central = O/'research_worker_v1'
    if not plan.exists():
        files = {str(p.resolve()):sha(p) for p in inputs()}
        source.mkdir(parents=True, exist_ok=False)
        for p in (entry, Path(__file__), protocol, *deps):
            shutil.copy2(p, source)
        if package:
            for p in (ROOT/'src/quant_mvp').rglob('*.py'):
                dest = source/p.relative_to(ROOT/'src')
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dest)
        files.update({str(p):sha(p) for p in source.rglob('*') if p.is_file()})
        worker.write(manifest, dict(files=files, attempt=attempt, python=sys.version,
            versions={k:importlib.metadata.version(k) for k in ('numpy','torch','pandas','pyarrow','PyYAML',*packages)}))
        jobs = []
        for stage, output in products.items():
            jobs.append(dict(id=f'{name}_{attempt}_{stage}',attempt=f'{name}-{attempt}',
                resource='cpu',cwd=str(source),hash_manifest=str(manifest),priority=66,resume_safe=True,
                commands=[[sys.executable,'-B','-u',str(source/entry.name),stage]],
                outputs=[str(root/f) for f in output],needs_states=([jobs[-1]['id']] if jobs else prerequisites) + (requirements or {}).get(stage,[]),
                env=dict(QUANT_PROJECT_ROOT=str(ROOT),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                         OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='')))
        worker.validate_jobs(worker.original.scan_jobs(central)+jobs)
        worker.write(plan, jobs)
    for job in worker.read(plan):
        worker.publish_job(central, job)
    print(plan, flush=True)
