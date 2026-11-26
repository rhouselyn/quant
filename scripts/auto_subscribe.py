"""Auto-subscribe: anyone who messages the bot becomes a read-only subscriber.

Runs every few minutes from cron.  A newcomer is only discoverable after they
send the bot one message (QQ issues openids on first contact), and because the
inbound allowlist blocks everyone but the owner, those messages land in the
gateway log as `[access] blocked c2c from <openid>` — that is our signal.

For each new openid:
  1. append to outputs/qq_subscribers.json (read-only, account=primary)
  2. push the newest dashboard image + its caption as a welcome/test
  3. tell the owner who was added
Handled openids are remembered, so a manual removal is never re-added.

Usage:
  python3 scripts/auto_subscribe.py [--dry] [--days 3] [--max 3]
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from qq_broadcast import (OWNER, load as load_subs, save as save_subs,
                          send_one)  # noqa: E402

STATE = ROOT / 'outputs' / 'auto_subscribe_state.json'
OUT_DIR = ROOT / 'outputs' / 'live_base30'
PAYLOAD = OUT_DIR / 'dashboard_payload.json'


def state():
    if STATE.exists():
        return json.loads(STATE.read_text(encoding='utf-8'))
    return {'handled': [], 'log': []}


def save_state(s):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding='utf-8')


def candidates(days=3):
    """openids seen in the gateway log (blocked) or as known users."""
    out = {}
    try:
        log = subprocess.run(['journalctl', '--user', '-u', 'openclaw-gateway',
                              '--since', f'{days} days ago'],
                             capture_output=True, text=True, timeout=60).stdout
        for m in re.finditer(r'blocked (c2c|group) from ([0-9A-F]{32})', log):
            out.setdefault(f'qqbot:{m.group(1)}:{m.group(2)}', 'blocked')
    except Exception:
        pass
    known = Path.home() / '.openclaw' / 'qqbot' / 'data' / 'known-users.json'
    if known.exists():
        try:
            for r in json.loads(known.read_text(encoding='utf-8')):
                if r.get('accountId') == 'default':
                    out.setdefault(f"qqbot:{r['type']}:{r['openid']}", 'known')
        except Exception:
            pass
    return out


def latest_dashboard():
    imgs = sorted(OUT_DIR.glob('dashboard_*.png'))
    if not imgs:
        return None, ''
    img = imgs[-1]
    caption = ''
    if PAYLOAD.exists():
        try:
            p = json.loads(PAYLOAD.read_text(encoding='utf-8'))
            pf = p['portfolio']
            caption = (f"{p['date']}  今日 {pf['day']*100:+.2f}% "
                       f"({pf['day_cny']:+,.0f} 元)")
        except Exception:
            caption = img.stem.replace('dashboard_', '') + ' 日报'
    return img, caption


def subscribe_target(target, why='blocked', dry=False):
    """Add one openid as a read-only subscriber, push a test, notify the owner."""
    if target == OWNER:
        return False, False
    st = state()
    subs = load_subs()
    have = {x['target'] for x in subs.get('read_only', [])}
    if target in have or target in set(st.get('handled', [])):
        return False, False
    img, caption = latest_dashboard()
    if dry:
        print(f'[dry] would add {target} ({why})')
        return False, False
    subs.setdefault('read_only', []).append(
        dict(target=target, note=f'自动订阅({why}, {time.strftime("%m-%d")})',
             account='primary', added=time.strftime('%Y-%m-%d')))
    save_subs(subs)
    ok, err = (False, 'no dashboard image yet')
    if img:
        from qq_broadcast import send_media
        res = send_media(str(img), caption, skip_owner=True)
        ok = any(r[0] == target and r[1] for r in res)
        err = '' if ok else str(res)[:120]
    msg = ('新订阅者已自动加入：' + target + chr(10) +
           '测试推送：' + ('已送达' if ok else '失败 ' + err))
    send_one(OWNER, msg)
    st.setdefault('handled', []).append(target)
    st.setdefault('log', []).append(dict(target=target, why=why,
                                         at=time.strftime('%F %T'), sent=ok))
    save_state(st)
    print(f'added {target} ({why}) test={ok}', flush=True)
    return True, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--days', type=int, default=3)
    ap.add_argument('--max', type=int, default=3, help='max new subscribers per run')
    a = ap.parse_args()

    st = state()
    subs = load_subs()
    have = {s['target'] for s in subs.get('read_only', [])}
    handled = set(st.get('handled', []))
    todo = [(t, why) for t, why in candidates(a.days).items()
            if t not in have and t not in handled and t != OWNER]

    if not todo:
        print('no new candidates')
        return
    img, caption = latest_dashboard()
    for target, why in todo[:a.max]:
        note = f'自动订阅({why}, {time.strftime("%m-%d")})'
        if a.dry:
            print(f'[dry] would add {target} ({why})')
            continue
        subs.setdefault('read_only', []).append(
            dict(target=target, note=note, account='primary',
                 added=time.strftime('%Y-%m-%d')))
        save_subs(subs)
        ok, err = (False, 'no dashboard image yet')
        if img:
            from qq_broadcast import send_media
            res = send_media(str(img), caption, skip_owner=True)
            ok = any(r[0] == target and r[1] for r in res)
            err = '' if ok else str(res)[:120]
        # tell the owner
        send_one(OWNER, f'新订阅者已自动加入：{target}\n'
                        f'测试推送：{"已送达" if ok else "失败 " + err}')
        st.setdefault('handled', []).append(target)
        st.setdefault('log', []).append(dict(target=target, why=why,
                                             at=time.strftime('%F %T'), sent=ok))
        save_state(st)
        print(f'added {target} ({why}) test={ok}')
    if a.dry:
        print(f'[dry] {len(todo)} candidate(s)')


if __name__ == '__main__':
    main()
