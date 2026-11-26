"""SCNet controller: deterministic browser operations, task manifest, two-phase return."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe_name(name):
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+', name) or name in ('.', '..'):
        raise ValueError('Unsafe filename or job ID')
    return name


def validate_completion(job, value):
    if value.get('job_id') != job['id']:
        raise ValueError('Wrong remote job identity')
    tasks = value.get('tasks', [])
    if len(tasks) != len(job['tasks']) or {t['id'] for t in tasks} != set(job['tasks']):
        return False
    if not all(t.get('state') == 'complete' and t.get('exit_code') == 0 for t in tasks):
        return False
    if value.get('writers_done') is not True:
        return False
    files = value.get('artifacts', [])
    if not files or len({f['name'] for f in files}) != len(files):
        raise ValueError('Empty or duplicate artifacts')
    for f in files:
        safe_name(f['name'])
        if f['name'] in ('return_manifest.json', 'return_receipt.json') or f['name'].endswith('.part'):
            raise ValueError('Reserved staging filename')
        if not isinstance(f['size'], int) or f['size'] < 0 or not re.fullmatch('[a-f0-9]{64}', f['sha256']):
            raise ValueError('Invalid artifact metadata')
    return True


class Controller:
    def __init__(self, home):
        self.home = home
        self.cfg = json.loads((home / 'config.json').read_text())
        self.url = None
        self.auth_attempted = False
        self.env = dict(os.environ, HOME=str(home), XDG_RUNTIME_DIR=str(home / 'run'),
                        XDG_CACHE_HOME=str(home / 'cache'), AGENT_BROWSER_SOCKET_DIR=str(home / 'run'))

    def browser(self, *args):
        cmd = [self.cfg['agent_browser'], '--session', 'controller', '--executable-path',
               self.cfg['chrome'], '--profile', str(self.home / 'profile'), *args]
        r = subprocess.run(cmd, env=self.env, capture_output=True, text=True, timeout=55)
        if r.returncode:
            # Never include browser state/cookies or untrusted server bodies in logs.
            raise RuntimeError('Browser operation failed: ' + args[0])
        return r.stdout.strip()

    def js(self, source):
        return json.loads(self.browser('eval', '-b', base64.b64encode(source.encode()).decode()))

    def open(self, url):
        if self.url != url:
            self.browser('open', url)
            self.browser('set', 'viewport', '1600', '1000')
            self.url = url

    def clear_tooltips(self):
        self.until(lambda: self.browser('hover', 'body'), 30)
        self.until(lambda: self.js("""!Array.from(document.querySelectorAll('.el-tooltip__popper')).some(e=>
        e.getClientRects().length&&getComputedStyle(e).visibility!=='hidden'&&getComputedStyle(e).opacity!=='0')"""), 20)

    def until(self, fn, timeout=180):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            try:
                value = fn()
                if value:
                    return value
            except (RuntimeError, ValueError, json.JSONDecodeError) as exc:
                last = type(exc).__name__
            time.sleep(2)
        raise TimeoutError('Expected state did not appear; last error=' + str(last))

    def status(self):
        self.open(self.cfg['console_url'])
        if self.browser('get', 'url').startswith('https://www.scnet.cn/sso/login'):
            if self.auth_attempted:
                raise RuntimeError('Login needs owner attention')
            self.auth_attempted = True
            self.browser('auth', 'login', 'scnet', '--no-navigate')
            self.url = None
            self.open(self.cfg['console_url'])
        state = self.js("""(()=>{const t=document.querySelector('#notebook-table');
        if(!t)throw Error('Console unavailable');
        const rows=t.querySelectorAll('.el-table__fixed-right tbody tr');
        if(rows.length!==1||!t.innerText.includes(INSTANCE))throw Error('Target ambiguous');
        const text=t.querySelector('.el-table__body-wrapper tbody tr').innerText;
        return {off:text.includes('已关机'),running:text.includes('运行中'),no_gpu:text.includes('无卡模式开机')};})()""".replace('INSTANCE', json.dumps(self.cfg['instance_id'])))
        self.auth_attempted = False
        return state

    def confirm(self, title):
        def click():
            return self.js("""(()=>{const visible=e=>e.getClientRects().length&&getComputedStyle(e).visibility!=='hidden';
            const d=Array.from(document.querySelectorAll('.el-dialog')).find(e=>visible(e)&&e.querySelector('.el-dialog__title')?.innerText.trim()===TITLE);
            if(!d)return false;
            if(TITLE==='无卡模式开机'&&!d.innerText.includes('无加速卡'))throw Error('No-GPU configuration not confirmed');
            if(TITLE==='关机'){const s=d.querySelector('.el-switch');if(!s)throw Error('Save switch missing');
            if(!s.classList.contains('is-checked')){s.click();return false;}}
            const b=Array.from(d.querySelectorAll('button')).find(e=>e.innerText.trim()==='确认'&&!e.disabled);
            if(!b)return false;b.click();return true;})()""".replace('TITLE', json.dumps(title)))
        self.until(click, 40)

    def stop(self):
        state = self.until(self.status)
        if state['off']:
            return
        if not state['running']:
            raise RuntimeError('Instance not in a stoppable state')
        self.clear_tooltips()
        self.browser('click', '#notebook-table .el-table__fixed-right .su-handle-item:first-child a')
        self.confirm('关机')
        self.until(lambda: self.status()['off'])

    def start_no_gpu(self):
        state = self.until(self.status)
        if state['running']:
            if not state['no_gpu']:
                raise RuntimeError('Refusing to adopt an unexpected GPU session')
            return
        if not state['off']:
            raise RuntimeError('Instance not ready for a no-GPU boot')
        self.clear_tooltips()
        self.until(lambda: self.browser('hover', '#notebook-table .el-table__fixed-right .el-dropdown-selfdefine svg'), 30)
        self.until(lambda: self.js("""(()=>{const e=Array.from(document.querySelectorAll('li')).find(e=>e.getClientRects().length&&e.innerText.trim()==='无卡模式开机');if(!e)return false;e.click();return true;})()"""), 30)
        self.confirm('无卡模式开机')
        self.until(lambda: (lambda s: s['running'] and s['no_gpu'])(self.status()))

    def jupyter(self):
        if self.url != self.cfg['jupyter_url']:
            state = self.until(self.status)
            if not state['running']:
                raise RuntimeError('Jupyter requires a running instance')
            self.js("""(()=>{const a=Array.from(document.querySelectorAll('#notebook-table .el-table__fixed-right *'))
            .filter(e=>e.children.length===0&&e.innerText?.trim()==='JupyterLab');
            if(a.length!==1)throw Error('Jupyter target ambiguous');a[0].setAttribute('data-scnet-monitor-jupyter','1');return true;})()""")
            self.clear_tooltips()
            self.until(lambda: self.js("""(()=>{const e=document.querySelector('[data-scnet-monitor-jupyter]');
            if(!e)return false;const r=e.getBoundingClientRect();const top=document.elementFromPoint(r.x+r.width/2,r.y+r.height/2);
            return top===e||e.contains(top);})()"""), 20)
            self.browser('click', '[data-scnet-monitor-jupyter="1"]')
            prefix = self.cfg['jupyter_url'].split('/lab')[0]
            self.until(lambda: self.browser('get', 'url').startswith(prefix))
            self.url = self.cfg['jupyter_url']
        return self.cfg['jupyter_base'] + 'api/contents/'

    def read_remote(self, path, optional=False):
        base = self.jupyter()
        response = self.js("""(async()=>{const r=await fetch(URL);if(r.status===404)return {missing:true};
        if(!r.ok)throw Error('Contents read failed');const j=await r.json();
        if(j.type!=='file'||j.format!=='base64')throw Error('Unexpected contents format');return {content:j.content};})()""".replace('URL', json.dumps(base + path + '?format=base64')))
        if response.get('missing'):
            if optional:
                return None
            raise FileNotFoundError(path)
        return base64.b64decode(response['content'].replace('\n', ''), validate=True)

    def put_remote(self, path, content=None, directory=False):
        base = self.jupyter()
        body = {'type': 'directory'} if directory else {'type': 'file', 'format': 'base64',
                                                        'content': base64.b64encode(content).decode()}
        return self.js("""(async()=>{const xsrf=decodeURIComponent((document.cookie.split('; ').find(x=>x.startsWith('_xsrf='))||'').slice(6));
        const check=await fetch(URL+'?content=0');
        if(check.ok){const j=await check.json();if(DIR&&j.type==='directory')return true;throw Error('Target exists');}
        if(check.status!==404)throw Error('Target cannot be checked');
        const r=await fetch(URL,{method:'PUT',headers:{'Content-Type':'application/json','X-XSRFToken':xsrf},body:JSON.stringify(BODY)});
        if(!r.ok)throw Error('Upload failed');return true;})()""".replace('URL', json.dumps(base + path)).replace('DIR', str(directory).lower()).replace('BODY', json.dumps(body)))

    def launch_test(self, job):
        self.start_no_gpu()
        self.put_remote(job['remote_dir'], directory=True)
        self.put_remote(job['remote_dir'] + '/worker.py', (self.home / 'test_worker.py').read_bytes())
        # The worker owns an exclusive launch lock, so an ambiguous terminal reply cannot duplicate tasks.
        command = 'nohup python /' + job['remote_dir'] + '/worker.py </dev/null >/' + job['remote_dir'] + '/worker.log 2>&1 &\r'
        self.js("""(async()=>{const base=BASE;const xsrf=decodeURIComponent((document.cookie.split('; ').find(x=>x.startsWith('_xsrf='))||'').slice(6));
        const r=await fetch(base+'api/terminals',{method:'POST',headers:{'X-XSRFToken':xsrf}});if(!r.ok)throw Error('Terminal creation failed');
        const t=await r.json();const w=new WebSocket(location.origin.replace(/^http/,'ws')+base+'terminals/websocket/'+t.name);
        await new Promise((resolve,reject)=>{w.onopen=resolve;w.onerror=reject;});w.send(JSON.stringify(['stdin',COMMAND]));
        let launched=false;for(let i=0;i<20;i++){const p=await fetch(base+'api/contents/'+REMOTE+'/completion.json?content=0');if(p.ok){launched=true;break;}await new Promise(resolve=>setTimeout(resolve,500));}
        if(!launched){w.close();throw Error('Launch outcome unknown; inspect worker lock before retry');}w.close();
        const d=await fetch(base+'api/terminals/'+t.name,{method:'DELETE',headers:{'X-XSRFToken':xsrf}});
        if(!d.ok)throw Error('Terminal cleanup failed');return true;})()""".replace('BASE', json.dumps(self.cfg['jupyter_base'])).replace('COMMAND', json.dumps(command)).replace('REMOTE', json.dumps(job['remote_dir'])))

    def process(self, job):
        safe_name(job['id'])
        expected = 'root/private_data/scnet-monitor-' + job['id']
        if job['remote_dir'] != expected or not job.get('tasks') or len(set(job['tasks'])) != len(job['tasks']):
            raise ValueError('Invalid job contract')
        state_path = self.home / 'states' / (job['id'] + '.json')
        state = json.loads(state_path.read_text()) if state_path.exists() else {'id': job['id'], 'phase': 'watching', 'events': []}

        def phase(name):
            state['phase'] = name
            state['events'].append({'phase': name, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
            atomic_json(state_path, state)

        if state['phase'] in ('awaiting_ack', 'cleaned'):
            return
        if state['phase'] == 'watching':
            raw = self.read_remote(job['remote_dir'] + '/completion.json', optional=True)
            if raw is None:
                return
            completion = json.loads(raw)
            if not validate_completion(job, completion):
                state['last_observed_tasks'] = completion.get('tasks', [])
                state['incomplete_observations'] = state.get('incomplete_observations', 0) + 1
                atomic_json(state_path, state)
                return
            state['completion'] = completion
            phase('completion_verified')
        if state['phase'] == 'completion_verified':
            self.stop()
            phase('compute_stopped')
        if state['phase'] == 'compute_stopped':
            self.start_no_gpu()
            phase('transfer_running')
        if state['phase'] == 'transfer_running':
            files = state['completion']['artifacts']
            total = sum(f['size'] for f in files)
            # shortcut: Contents API materializes a whole file; use chunked transfer before lifting this bound.
            if max(f['size'] for f in files) > 16 * 1024 * 1024 or total > 128 * 1024 * 1024 or shutil.disk_usage(self.home).free < total + 1024 * 1024 * 1024:
                self.stop()
                state['reason'] = 'Transfer exceeds tested memory/disk budget; remote originals retained'
                phase('needs_attention')
                self.browser('close')
                self.url = None
                return
            spool = self.home / 'spool' / job['id']
            spool.mkdir(parents=True, exist_ok=True)
            if spool.is_symlink() or spool.resolve().parent != (self.home / 'spool').resolve():
                raise ValueError('Unsafe staging directory')
            for entry in state['completion']['artifacts']:
                data = self.read_remote(job['remote_dir'] + '/' + entry['name'])
                if len(data) != entry['size'] or digest(data) != entry['sha256']:
                    raise ValueError('Remote artifact hash mismatch')
                target = spool / entry['name']
                temp = target.with_suffix(target.suffix + '.part')
                if target.is_symlink() or temp.is_symlink():
                    raise ValueError('Refusing staging symlink')
                with temp.open('wb') as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                temp.replace(target)
            atomic_json(spool / 'return_manifest.json', state['completion'])
            phase('download_verified')
        if state['phase'] == 'download_verified':
            self.stop()
            phase('awaiting_ack')
            self.browser('close')
            self.url = None


def acknowledge(home, job_id, receipt):
    safe_name(job_id)
    state_path = home / 'states' / (job_id + '.json')
    state = json.loads(state_path.read_text())
    if state['phase'] != 'awaiting_ack' or receipt.get('job_id') != job_id:
        raise ValueError('Job is not ready for acknowledgement')
    files = state['completion']['artifacts']
    expected = {f['name']: f['sha256'] for f in files}
    if receipt.get('files') != expected:
        raise ValueError('Local receipt does not match every expected artifact')
    spool = home / 'spool' / job_id
    if spool.is_symlink() or spool.resolve().parent != (home / 'spool').resolve():
        raise ValueError('Unsafe spool directory')
    allowed = set(expected) | {'return_manifest.json'}
    if {p.name for p in spool.iterdir()} != allowed:
        raise ValueError('Spool contains unexpected files; refusing cleanup')
    for name, sha in expected.items():
        path = spool / safe_name(name)
        if path.is_symlink() or not path.is_file() or digest(path.read_bytes()) != sha:
            raise ValueError('Staged artifact changed before cleanup')
    manifest = spool / 'return_manifest.json'
    if manifest.is_symlink() or json.loads(manifest.read_text()) != state['completion']:
        raise ValueError('Staged manifest changed')
    for name in allowed:
        (spool / name).unlink()
    spool.rmdir()
    state['phase'] = 'cleaned'
    state['local_receipt'] = receipt
    state['events'].append({'phase': 'cleaned', 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    atomic_json(state_path, state)
    print(json.dumps({'job_id': job_id, 'phase': 'cleaned', 'staged_files_remaining': 0}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--home', type=Path, default=Path('/opt/scnet-monitor'))
    parser.add_argument('action', choices=['serve', 'launch-test', 'acknowledge'])
    parser.add_argument('job', nargs='?')
    args = parser.parse_args()
    if args.action == 'acknowledge':
        acknowledge(args.home, args.job, json.load(sys.stdin))
        return
    controller = Controller(args.home)
    if args.action == 'launch-test':
        controller.launch_test(json.loads((args.home / 'jobs' / (safe_name(args.job) + '.json')).read_text()))
        return
    while True:
        for path in sorted((args.home / 'jobs').glob('*.json')):
            try:
                controller.process(json.loads(path.read_text()))
            except Exception as exc:
                # Errors never trigger shutdown or deletion; retain evidence for the owner.
                atomic_json(args.home / 'last_error.json', {'job': path.stem, 'error_type': type(exc).__name__, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
                print('monitor error', path.stem, type(exc).__name__, flush=True)
        time.sleep(controller.cfg.get('poll_seconds', 10))


if __name__ == '__main__':
    main()
