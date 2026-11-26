"""Event-driven subscriber capture: follow the gateway log, react on block.

`journalctl -fu openclaw-gateway` streams lines like
    [qqbot] [default] [access] blocked c2c from <OPENID>: not in allowFrom
Each newly blocked sender is a person who just talked to the bot => add them as
a read-only subscriber, push the newest dashboard as a test, and notify the
owner.  No polling delay.

Run as a systemd user service (openclaw-subscribe-watch.service).
A 5-minute cron fallback (auto_subscribe.py) still exists for missed events.
"""
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from auto_subscribe import subscribe_target  # noqa: E402

PAT = re.compile(r'blocked (c2c|group) from ([0-9A-F]{32})')
COOLDOWN = 300          # same openid at most once per 5 min
_recent = {}


def main():
    print('watching gateway for blocked senders ...', flush=True)
    while True:
        try:
            proc = subprocess.Popen(
                ['journalctl', '--user', '-u', 'openclaw-gateway',
                 '-f', '-n', '0', '-o', 'cat'],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except Exception as e:
            print('cannot follow journal:', e, flush=True)
            time.sleep(20)
            continue
        for line in proc.stdout:
            m = PAT.search(line)
            if not m:
                continue
            target = f'qqbot:{m.group(1)}:{m.group(2)}'
            now = time.time()
            if now - _recent.get(target, 0) < COOLDOWN:
                continue
            _recent[target] = now
            try:
                subscribe_target(target, 'blocked')
            except Exception as e:
                print(f'handler error for {target}: {e}', flush=True)
        print('journal stream ended; reconnecting', flush=True)
        time.sleep(10)


if __name__ == '__main__':
    main()
