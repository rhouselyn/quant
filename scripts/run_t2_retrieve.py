"""Read only the 5 signed T2 scoring inputs from their registered BW archives."""
from pathlib import Path
import hashlib
import io
import re
import subprocess
import sys
import tarfile

import pandas as pd

from hybrid_persistent import O, OUT, ROOT, SEEDS, publish, read, save, sha

ORIG = O/'p6_dec_history_v1/bw/a001'
P = O/'p6_transfer_v1/a001'
REMOTE = 'quant-p6-transfer-20261212-a001'
FIRST = 'quant-p6-dec-20261211-a002'
PROTOCOL = ROOT/'docs/research_20261213_tail_t2_extension_protocol.md'


def inputs():
    files = [ORIG/'acceptance.json',ORIG/'receipts/T2-history.json',ORIG/'scores/T2/history.json',
             P/'delivery.json',P/'returned/accepted.json',O/'p6_bw_followup_v1/a004/receipts/T2-train.json']
    assert sha(files[2])==read(files[1])['meta_sha256']
    assert sha(files[4])==read(files[3])['source_receipt']
    files_by_name = read(files[4])['files']
    for seed in SEEDS[1:]:
        for name in ['selection/lock.json','history.json','complete.json']:
            k = f'members/T2-{seed}/'+name
            assert sha(P/'returned'/k)==files_by_name[k]
            files.append(P/'returned'/k)
    return files


def expected():
    files = {}
    for seed in SEEDS:
        run = f'runs/research_DEC_T2_F0_s{seed}_a1'
        member = f'{REMOTE}/members/T2-{seed}'
        home = FIRST if seed==42 else member
        if seed==42:
            meta = read(ORIG/'scores/T2/history.json')
            lock = read(ORIG/'receipts/T2-history.json')
            train = read(O/'p6_bw_followup_v1/a004/receipts/T2-train.json')['files']
            assert meta['scores_sha256']==lock['raw_scores_sha256'] and meta['lock_sha256']==lock['lock_sha256']
        else:
            d = P/f'returned/members/T2-{seed}'
            meta = read(d/'history.json')
            lock = read(d/'selection/lock.json')
            train = read(d/'complete.json')['files']
            assert meta['lock_sha256']==sha(d/'selection/lock.json')
            assert meta['scores_sha256']==train['history.parquet']
        assert meta['stage']=='test' and len(set(lock['short_epochs']))==3
        items = {member+'/selection/lock.json':meta['lock_sha256'],
                 member+'/history.parquet':meta['scores_sha256'],
                 home+'/'+run+'/config.yaml':meta['config_sha256'],
                 home+'/'+run+'/preprocessing.json':meta['preprocessing_sha256']}
        for epoch in lock['short_epochs']:
            key = run+f'/epoch_{epoch}.pt'
            assert meta['checkpoint_sha256'][str(epoch)]==train[key]
            items[home+'/'+key] = train[key]
        for remote,digest in items.items():
            assert re.fullmatch(r'[A-Za-z0-9_.\-/]+',remote) and '..' not in remote
            files[remote] = dict(path=f's{seed}/'+remote.split('/')[-1],sha256=digest)
    assert len(files)==35 and len({v['path'] for v in files.values()})==35
    return files


def run_ssh(args):
    command = ['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
               '-o','ConnectTimeout=20','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3',
               'scnet-bw',args]
    proc = subprocess.run(command,stdin=subprocess.DEVNULL,capture_output=True,timeout=750,
                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if proc.returncode:
        raise RuntimeError((proc.returncode,proc.stderr.decode(errors='replace')[-700:]))
    return proc.stdout


def preflight():
    spec = expected()
    manifest = run_ssh('sha256sum -- '+' '.join(spec)).decode().splitlines()
    for name,v in spec.items():
        assert v['sha256']+'  '+name in manifest,name
    save(OUT/'ready.json',spec)
    print('matched all',len(spec),'remote hashes',flush=True)


def ingest(data,request):
    # Never extract paths supplied by the archive. Only publish a verified byte stream to its predetermined name.
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:') as tar:
        seen = set()
        for m in tar:
            assert m.name in request and m.name not in seen and m.isfile()
            seen.add(m.name)
            v = request[m.name]
            assert 0<m.size<=100_000_000
            payload = tar.extractfile(m).read()
            assert hashlib.sha256(payload).hexdigest()==v['sha256'],m.name
            path = OUT/v['path']
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():
                assert sha(path)==v['sha256']
            else:
                tmp = path.with_suffix(path.suffix+'.part')
                tmp.write_bytes(payload)
                tmp.replace(path)
        assert len(seen)==len(request)


def transfer():
    spec = expected()
    assert read(OUT/'ready.json')==spec
    for seed in SEEDS:
        todo = {name:v for name,v in spec.items() if v['path'].startswith(f's{seed}/') and not (OUT/v['path']).exists()}
        print('fetching signed files',seed,len(todo),flush=True)
        if todo:
            for retry in range(2):
                try:
                    data = run_ssh('tar -chf - -- '+' '.join(todo))
                    ingest(data,todo)
                    break
                except (RuntimeError,tarfile.ReadError,subprocess.TimeoutExpired) as exc:
                    print('transport exception',str(exc)[-240:],flush=True)
                    if retry:
                        raise
        digest = {v['path']:sha(OUT/v['path']) for v in spec.values() if v['path'].startswith(f's{seed}/')}
        assert digest=={v['path']:v['sha256'] for v in spec.values() if v['path'] in digest}
        print('accepted',seed,len(digest),flush=True)
    save(OUT/'retrieved.json',{v['path']:v['sha256'] for v in spec.values()})


def verify():
    files = read(OUT/'retrieved.json')
    assert files=={v['path']:v['sha256'] for v in expected().values()}
    assert all(sha(OUT/name)==h for name,h in files.items())
    details = []
    for seed in SEEDS:
        root = OUT/f's{seed}'
        lock = read(root/'lock.json')
        assert lock['seed']==seed and lock['validation_weeks']==153
        assert sha(root/'config.yaml')==lock['config_sha256']
        assert sha(root/'preprocessing.json')==lock['preprocessing_sha256']
        for e in lock['short_epochs']:
            assert sha(root/f'epoch_{e}.pt')==lock['checkpoint_sha256'][str(e)]
        x = pd.read_parquet(root/'history.parquet',columns=['date','symbol','epoch','available','score','mu_log','scale_log'])
        assert x.date.nunique()==297 and not x.duplicated(['date','symbol','epoch']).any()
        assert set(lock['short_epochs']).issubset(x.epoch.unique())
        details.append(dict(seed=seed,epochs=lock['short_epochs'],weeks=x.date.nunique(),rows=len(x)))
    save(OUT/'complete.json',dict(files=files,members=details))
    print('verified',details,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='publish':
        publish(Path(__file__),sys.argv[2],inputs,
            dict(preflight=['ready.json'],transfer=['retrieved.json']+[v['path'] for v in expected().values()],
                 verify=['complete.json']),['sleeve_factorial_a001_report'],protocol=PROTOCOL)
    else:
        {'preflight':preflight,'transfer':transfer,'verify':verify}[sys.argv[1]]()
