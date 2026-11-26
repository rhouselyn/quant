"""QQ broadcast list: owner + read-only subscribers.

The owner target receives everything (and can talk to the bot).  Read-only
subscribers only ever RECEIVE the pushed reports; nothing in this repo reads
or reacts to their messages (no input channel).

List file: outputs/qq_subscribers.json
  {"read_only": [{"target": "qqbot:group:XXXX", "note": "...", "added": "YYYY-MM-DD"}]}

Usage:
  python3 scripts/qq_broadcast.py list
  python3 scripts/qq_broadcast.py add --target qqbot:group:XXXX --note 备注
  python3 scripts/qq_broadcast.py remove --target qqbot:group:XXXX
  python3 scripts/qq_broadcast.py send --text "..."      # owner + subscribers
  python3 scripts/qq_broadcast.py send --text "..." --skip-owner
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER = 'qqbot:c2c:35C2C6F27D21E5DAD77BA679E9C2EA23'
LIST = ROOT / 'outputs' / 'qq_subscribers.json'


def load():
    if LIST.exists():
        try:
            return json.loads(LIST.read_text(encoding='utf-8'))
        except Exception:
            pass
    return {'read_only': []}


def save(d):
    LIST.parent.mkdir(parents=True, exist_ok=True)
    LIST.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding='utf-8')


def send_one(target, text, account='primary'):
    try:
        r = subprocess.run(['openclaw', 'message', 'send', '-t', target, '-m', text,
                            '--json'], capture_output=True, text=True, timeout=120)
        ok = any('"deliveryStatus": "sent"' in line for line in r.stdout.splitlines())
        return ok, (r.stdout[-200:] + r.stderr[-200:] if not ok else '')
    except Exception as e:
        return False, str(e)[:200]


def broadcast(text, skip_owner=False, dry=False):
    d = load()
    subs = d.get('read_only', [])
    targets = ([] if skip_owner else [OWNER]) + [s['target'] for s in subs]
    results = []
    for t in targets:
        if dry:
            results.append((t, True, 'dry'))
            continue
        ok, err = send_one(t, text)
        results.append((t, ok, err))
        time.sleep(1.0)
    return results


KNOWN = Path.home() / '.openclaw' / 'qqbot' / 'data' / 'known-users.json'


def scan_known(account='default', days=30):
    """Candidates to subscribe: users in known-users.json PLUS anyone the gateway
    blocked (blocked senders are never written to known-users)."""
    cur = {s['target'] for s in load().get('read_only', [])}
    found = {}
    if KNOWN.exists():
        for r in json.loads(KNOWN.read_text(encoding='utf-8')):
            if r.get('accountId') == account:
                found[f"qqbot:{r['type']}:{r['openid']}"] = f"聊过天({r['type']})"
    try:
        import subprocess, re
        log = subprocess.run(['journalctl', '--user', '-u', 'openclaw-gateway',
                              '--since', f'{days} days ago'],
                             capture_output=True, text=True, timeout=60).stdout
        for m in re.finditer(r'blocked (c2c|group) from ([0-9A-F]{32})', log):
            t = f'qqbot:{m.group(1)}:{m.group(2)}'
            found.setdefault(t, '被拦截(未订阅)')
    except Exception:
        pass
    return [dict(target=t, subscribed=t in cur, why=w) for t, w in sorted(found.items())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['list', 'add', 'remove', 'send', 'scan'])
    ap.add_argument('--target')
    ap.add_argument('--note', default='')
    ap.add_argument('--account', default=None,
                    help='outbound bot account for this subscriber (default primary)')
    ap.add_argument('--text')
    ap.add_argument('--file')
    ap.add_argument('--skip-owner', action='store_true')
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()

    if a.cmd == 'scan':
        rows = scan_known(a.account or 'default')
        if not rows:
            print('（没有和本机器人聊过天的用户）')
        for r in rows:
            print(('已订阅  ' if r['subscribed'] else '未订阅  ') + r['target'] + '  ' + r['why'])
        return
    if a.cmd == 'list':
        d = load()
        print('owner:', OWNER)
        for s in d.get('read_only', []):
            print('sub:', s['target'], '-', s.get('note', ''))
        if not d.get('read_only'):
            print('sub: (none)')
        return
    if a.cmd == 'add':
        assert a.target, '--target required'
        d = load()
        subs = [s for s in d.setdefault('read_only', []) if s['target'] != a.target]
        subs.append(dict(target=a.target, note=a.note,
                         account=a.account or 'primary',
                         added=time.strftime('%Y-%m-%d')))
        d['read_only'] = subs
        save(d)
        print('added', a.target, 'total subs:', len(subs))
        return
    if a.cmd == 'remove':
        d = load()
        before = len(d.get('read_only', []))
        d['read_only'] = [s for s in d.get('read_only', []) if s['target'] != a.target]
        save(d)
        print(f'removed ({before - len(d["read_only"])}), total:', len(d['read_only']))
        return
    # send
    if a.file:
        text = Path(a.file).read_text(encoding='utf-8')
    elif a.text:
        text = a.text
    else:
        raise SystemExit('send needs --text or --file')
    res = broadcast(text, skip_owner=a.skip_owner, dry=a.dry)
    bad = 0
    for t, ok, err in res:
        print(('OK  ' if ok else 'FAIL'), t, err)
        bad += (not ok)
    if bad and not a.dry:
        sys.exit(1)


if __name__ == '__main__':
    main()

def send_media(path, caption, skip_owner=False):
    """Send one image (+caption) to owner and every read-only subscriber.

    Primary path is the QQ official API (scripts/qq_media.py): openclaw's
    --media needs a running qqbot bot instance and fails with
    "Bot default not running" when only the API path is live.  openclaw
    is kept as a fallback for non-qqbot targets.
    """
    d = load()
    subs = d.get('read_only', [])
    targets = ([] if skip_owner else [OWNER]) + [s['target'] for s in subs]
    results = []
    for t in targets:
        ok, err = False, ''
        acc = next((s.get('account', 'primary') for s in d.get('read_only', [])
                    if s['target'] == t), 'primary')
        if t.startswith('qqbot:'):
            try:
                from qq_media import send_image
                ok, err = send_image(t, str(path), caption, account=acc)
            except Exception as e:
                ok, err = False, str(e)[:200]
        if not ok:
            try:
                r = subprocess.run(['openclaw', 'message', 'send', '-t', t,
                                    '--media', str(path), '-m', caption, '--json'],
                                   capture_output=True, text=True, timeout=180)
                ok2 = any('"deliveryStatus": "sent"' in line
                          for line in r.stdout.splitlines())
                if ok2:
                    ok, err = True, ''
                else:
                    err = err or (r.stdout[-200:] + r.stderr[-200:])
            except Exception as e:
                err = err or str(e)[:200]
        results.append((t, ok, '' if ok else err))
        time.sleep(1.0)
    return results