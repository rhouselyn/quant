"""Outbound-only QQ bot accounts (send-only channels).

Each entry is another QQ bot whose AppID/Secret we use to PUSH messages.  We
never connect to its event stream, so nothing is ever received — that is what
makes it "read-only" from the subscriber's point of view.

File: outputs/qq_channels.json  (chmod 600, never committed)
  {"accounts": {
     "primary":        {"appId": "...", "clientSecret": "...", "note": "老仙女"},
     "friend_bot":     {"appId": "1906312545", "clientSecret": "...",
                        "note": "朋友机器人", "read_only": true}
  }}

CLI:
  python3 scripts/qq_channels.py list
  python3 scripts/qq_channels.py add --name friend_bot --app-id 1906312545 \
      --secret <secret> --note 朋友机器人
  python3 scripts/qq_channels.py remove --name friend_bot
  python3 scripts/qq_channels.py token --name friend_bot     # verify credentials
"""
import argparse
import json
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / 'outputs' / 'qq_channels.json'
OPENCLAW = Path.home() / '.openclaw' / 'openclaw.json'
TOKEN_URL = 'https://bots.qq.com/app/getAppAccessToken'


def load():
    if FILE.exists():
        d = json.loads(FILE.read_text(encoding='utf-8'))
        if d.get('accounts'):
            return d
    # bootstrap from openclaw's primary qqbot channel
    cfg = json.loads(OPENCLAW.read_text(encoding='utf-8'))
    q = cfg['channels']['qqbot']
    return {'accounts': {'primary': {'appId': q['appId'],
                                     'clientSecret': q['clientSecret'],
                                     'note': '老仙女（默认）'}}}


def save(d):
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding='utf-8')
    try:
        os.chmod(FILE, 0o600)
    except Exception:
        pass


def creds(name='primary'):
    d = load()
    a = d['accounts'].get(name) or d['accounts'].get('primary')
    if not a:
        raise SystemExit(f'no qq account "{name}"')
    return a['appId'], a['clientSecret']


def token(name='primary'):
    app_id, secret = creds(name)
    r = requests.post(TOKEN_URL, json={'appId': app_id, 'clientSecret': secret}, timeout=20)
    r.raise_for_status()
    return r.json()['access_token']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['list', 'add', 'remove', 'token'])
    ap.add_argument('--name')
    ap.add_argument('--app-id')
    ap.add_argument('--secret')
    ap.add_argument('--note', default='')
    a = ap.parse_args()

    if a.cmd == 'list':
        d = load()
        for name, v in d['accounts'].items():
            sec = v.get('clientSecret', '')
            print(f"{name:14s} appId={v['appId']:<14s} secret=***{sec[-4:]:4s} "
                  f"{'read_only' if v.get('read_only') else 'primary   '} {v.get('note','')}")
        return
    if a.cmd == 'add':
        assert a.name and a.app_id and a.secret, 'need --name --app-id --secret'
        d = load()
        d['accounts'][a.name] = dict(appId=str(a.app_id), clientSecret=a.secret,
                                     note=a.note, read_only=(a.name != 'primary'))
        save(d)
        print('added', a.name, '-> accounts:', list(d['accounts']))
        return
    if a.cmd == 'remove':
        d = load()
        d['accounts'].pop(a.name, None)
        save(d)
        print('removed', a.name, '-> accounts:', list(d['accounts']))
        return
    if a.cmd == 'token':
        t = token(a.name or 'primary')
        print(f'token ok for {a.name or "primary"} ({t[:12]}...)')
        return


if __name__ == '__main__':
    main()
