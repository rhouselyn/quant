"""Send an image to a QQ user via the official bot API (fallback for openclaw --media).

openclaw's media path needs a running bot instance ("Bot default not running");
text goes through the API fine, so media is sent here directly:
  token  POST https://bots.qq.com/app/getAppAccessToken
  upload POST https://api.sgroup.qq.com/v2/users/{openid}/files  (file_type=1 image)
  send   POST https://api.sgroup.qq.com/v2/users/{openid}/messages (msg_type=7 media)

Credentials come from ~/.openclaw/openclaw.json (channels.qqbot.appId/clientSecret);
nothing is hard-coded.  Usage:
  python3 scripts/qq_media.py --target qqbot:c2c:<openid> --image path.png --text "caption"
"""
import argparse
import json
import sys
import time
from pathlib import Path

import requests

CONF = Path.home() / '.openclaw' / 'openclaw.json'
TOKEN_URL = 'https://bots.qq.com/app/getAppAccessToken'
API = 'https://api.sgroup.qq.com'


def credentials(account='primary'):
    try:
        from qq_channels import creds as _creds
        return _creds(account)
    except Exception:
        cfg = json.loads(CONF.read_text(encoding='utf-8'))
        q = cfg['channels']['qqbot']
        return q['appId'], q['clientSecret']


def access_token(app_id, secret):
    r = requests.post(TOKEN_URL, json={'appId': app_id, 'clientSecret': secret}, timeout=20)
    r.raise_for_status()
    d = r.json()
    return d['access_token'], int(d.get('expires_in', 7200))


def openid_of(target):
    # qqbot:c2c:<openid>  /  qqbot:group:<group_openid>
    return target.rsplit(':', 1)[-1]


def is_group(target):
    return ':group:' in target


def send_image(target, image, text='', account='primary'):
    app_id, secret = credentials(account)
    tok, _ = access_token(app_id, secret)
    oid = openid_of(target)
    kind = 'groups' if is_group(target) else 'users'
    base = f'{API}/v2/{kind}/{oid}'

    # QQ's rich-media endpoint wants base64 file_data + file_type=1 for images
    # (multipart file_image is rejected with 40093006).
    import base64
    raw = Path(image).read_bytes()
    up = requests.post(f'{base}/files', headers={'Authorization': f'QQBot {tok}'},
                       json={'file_type': 1, 'srv_send_msg': False,
                             'file_data': base64.b64encode(raw).decode()}, timeout=90)
    if up.status_code != 200:
        return False, f'upload {up.status_code}: {up.text[:200]}'
    info = up.json().get('file_info')
    if not info:
        return False, f'no file_info: {up.text[:200]}'

    payload = {'content': text or ' ', 'msg_type': 7, 'media': {'file_info': info},
               'msg_id': None}
    payload.pop('msg_id')
    s = requests.post(f'{base}/messages', headers={'Authorization': f'QQBot {tok}',
                                                   'Content-Type': 'application/json'},
                      json=payload, timeout=30)
    if s.status_code in (200, 201):
        return True, s.text[:120]
    return False, f'send {s.status_code}: {s.text[:200]}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True)
    ap.add_argument('--image', required=True)
    ap.add_argument('--text', default='')
    ap.add_argument('--account', default='primary',
                    help='outbound bot account name (see scripts/qq_channels.py)')
    a = ap.parse_args()
    ok, msg = send_image(a.target, a.image, a.text, account=a.account)
    print(('OK ' if ok else 'FAIL '), msg)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
