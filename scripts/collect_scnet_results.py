"""Download verified staging files, then acknowledge their removal on Tencent Cloud."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deploy.scnet_monitor.monitor import atomic_json, digest, safe_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='tencent-qqbot')
    parser.add_argument('--job', required=True)
    parser.add_argument('--dest', type=Path, required=True)
    args = parser.parse_args()
    safe_name(args.job)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.host):
        raise ValueError('Use an SSH config host alias')
    remote = '/opt/scnet-monitor/spool/' + args.job
    r = subprocess.run(['ssh', '-o', 'BatchMode=yes', args.host,
                        'cat ' + remote + '/return_manifest.json'], capture_output=True,
                       text=True, encoding='utf-8', timeout=30, check=True)
    manifest = json.loads(r.stdout)
    if manifest['job_id'] != args.job or not manifest.get('artifacts'):
        raise ValueError('Wrong or empty return manifest')
    files = manifest['artifacts']
    if len({f['name'] for f in files}) != len(files):
        raise ValueError('Duplicate returned filenames')
    for entry in files:
        safe_name(entry['name'])
        if entry['name'] in ('return_manifest.json', 'return_receipt.json'):
            raise ValueError('Reserved return filename')
        if not re.fullmatch('[a-f0-9]{64}', entry['sha256']) or entry['size'] < 0:
            raise ValueError('Invalid return metadata')
    if args.dest.is_symlink():
        raise ValueError('Destination must not be a symlink')
    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    receipt = {'job_id': args.job, 'files': {}}
    for entry in files:
        path = dest / entry['name']
        if path.is_symlink():
            raise ValueError('Refusing symlink destination')
        if not path.exists():
            with tempfile.NamedTemporaryFile(prefix='scnet-', suffix='.partial', dir=dest, delete=False) as f:
                partial = Path(f.name)
            try:
                subprocess.run(['scp', '-q', '-o', 'BatchMode=yes',
                                args.host + ':' + remote + '/' + entry['name'], str(partial)],
                               timeout=300, check=True)
                data = partial.read_bytes()
                if len(data) != entry['size'] or digest(data) != entry['sha256']:
                    raise ValueError('Downloaded artifact failed verification')
                partial.replace(path)
            finally:
                partial.unlink(missing_ok=True)
        data = path.read_bytes()
        if len(data) != entry['size'] or digest(data) != entry['sha256']:
            raise ValueError('Existing local artifact differs; no server cleanup')
        receipt['files'][entry['name']] = digest(data)
    for name, value in [('return_manifest.json', manifest), ('return_receipt.json', receipt)]:
        meta = dest / name
        if meta.is_symlink() or (meta.exists() and json.loads(meta.read_text(encoding='utf-8')) != value):
            raise ValueError('Existing local metadata differs; no server cleanup')
        atomic_json(meta, value)
    command = 'runuser -u scnet-monitor -- /usr/bin/python3 /opt/scnet-monitor/monitor.py acknowledge ' + args.job
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', args.host, command],
                            input=json.dumps(receipt), capture_output=True, text=True,
                            encoding='utf-8', timeout=30, check=True)
    confirmation = json.loads(result.stdout)
    if confirmation.get('phase') != 'cleaned' or confirmation.get('staged_files_remaining') != 0:
        raise RuntimeError('Server cleanup was not confirmed')
    print(json.dumps({'local_dir': str(dest), 'verified_files': len(files), 'server_cleanup': confirmation}, indent=2))


if __name__ == '__main__':
    main()
