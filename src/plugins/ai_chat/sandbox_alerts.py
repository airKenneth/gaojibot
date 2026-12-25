"""gaoji-alerts URL: print Alertmanager alerts that are new, and nothing when there are none."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from urllib.request import urlopen
from zoneinfo import ZoneInfo

STATE = Path('/work/.gaoji/alerts.json')
# An alert that keeps coming back is one problem, so it is new again only after a full quiet day.
QUIET_SECONDS = 24 * 3600
# Together these stay under the 60 seconds a schedule's check may take.
_ATTEMPTS = 3
_REQUEST_TIMEOUT_SECONDS = 10
_RETRY_DELAY_SECONDS = 5


def fetch(url):
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            with urlopen(url.rstrip('/') + '/api/v2/alerts', timeout=_REQUEST_TIMEOUT_SECONDS) as response:
                return json.load(response)
        except OSError:
            if attempt == _ATTEMPTS:
                raise
            time.sleep(_RETRY_DELAY_SECONDS)


def unseen(alerts, skip, *, now, state):
    """The firing alerts nobody was told about; remembers every one that is firing."""
    seen = json.loads(state.read_text('utf-8')) if state.exists() else {}
    firing = [alert for alert in alerts if alert['status']['state'] == 'active'
              and alert['labels'].get('severity') != 'info' and alert['labels']['alertname'] not in skip]
    new = [alert for alert in firing if now - seen.get(alert['fingerprint'], 0) >= QUIET_SECONDS]
    seen = {key: at for key, at in seen.items() if now - at < QUIET_SECONDS}
    seen |= {alert['fingerprint']: now for alert in firing}
    state.parent.mkdir(parents=True, exist_ok=True)
    partial = state.with_suffix('.tmp')
    partial.write_text(json.dumps(seen), encoding='utf-8')
    partial.replace(state)
    return new


def describe(alert):
    labels, notes = dict(alert['labels']), alert['annotations']
    since = datetime.fromisoformat(alert['startsAt']).astimezone(ZoneInfo('Asia/Shanghai'))
    head = f"- [{labels.pop('severity', '?')}] {labels.pop('alertname')}（{since:%m-%d %H:%M} 起）{notes.get('summary', '')}"
    return head + '\n  ' + ' '.join(f'{key}={value}' for key, value in sorted(labels.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url')
    parser.add_argument('--skip', default='', help='alert names to leave out, comma separated')
    args = parser.parse_args()
    skip = {name.strip() for name in args.skip.split(',')}
    for alert in unseen(fetch(args.url), skip, now=int(time.time()), state=STATE):
        print(describe(alert))


if __name__ == '__main__':
    main()
