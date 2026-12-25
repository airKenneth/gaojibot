from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.plugins.ai_chat import sandbox_alerts

HOUR = 3600


def alert(alertname, /, state='active', severity='warning', **labels):
    return {'fingerprint': f'TEST_{alertname}_{labels}', 'status': {'state': state}, 'startsAt': '2026-01-01T02:00:00.123Z',
            'annotations': {'summary': f'{alertname} 出事了'}, 'labels': {'alertname': alertname, 'severity': severity, **labels}}


class AlertTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name) / 'new' / 'alerts.json'

    def names(self, alerts, now, skip=()):
        return [item['labels']['alertname'] for item in sandbox_alerts.unseen(alerts, set(skip), now=now, state=self.state)]

    def test_only_alerts_worth_waking_for(self):
        alerts = [alert('UnitFailed'), alert('Inhibited', state='suppressed'), alert('Rebooted', severity='info'), alert('Link')]
        self.assertEqual(self.names(alerts, 10**9, skip=['Link']), ['UnitFailed'])

    def test_an_alert_is_new_again_only_after_a_quiet_day(self):
        now, failed = 10**9, [alert('UnitFailed', instance='TEST_A')]
        self.assertEqual(self.names(failed, now), ['UnitFailed'])
        for hours in (1, 23, 40):  # Still firing two days on: never quiet for a day.
            self.assertEqual(self.names(failed, now + hours * HOUR), [])
        self.assertEqual(self.names([*failed, alert('UnitFailed', instance='TEST_B')], now + 41 * HOUR), ['UnitFailed'])
        self.assertEqual(self.names([], now + 50 * HOUR), [])
        self.assertEqual(self.names(failed, now + 64 * HOUR), [])
        self.assertEqual(self.names([], now + 89 * HOUR), [])
        self.assertEqual(json.loads(self.state.read_text()), {})
        self.assertEqual(self.names(failed, now + 90 * HOUR), ['UnitFailed'])

    def test_command_prints_news_once_then_nothing(self):
        answer = [alert('UnitFailed', instance='TEST_A', name='test.service')]
        output = []
        with patch.object(sandbox_alerts, 'STATE', self.state), \
                patch.object(sandbox_alerts, 'urlopen', side_effect=lambda url, timeout: io.StringIO(json.dumps(answer))) as opened, \
                patch('sys.argv', ['gaoji-alerts', 'http://TEST:9093/', '--skip', 'Link, Host']):
            for _ in range(2):
                with redirect_stdout(io.StringIO()) as text:
                    sandbox_alerts.main()
                output.append(text.getvalue())
        self.assertEqual(opened.call_args.args[0], 'http://TEST:9093/api/v2/alerts')
        self.assertEqual(output, ['- [warning] UnitFailed（01-01 10:00 起）UnitFailed 出事了\n  instance=TEST_A name=test.service\n', ''])

    def test_an_unreachable_alertmanager_is_retried_then_fails_loudly(self):
        with patch.object(sandbox_alerts, 'urlopen', side_effect=OSError('TEST_DOWN')) as opened, \
                patch.object(sandbox_alerts.time, 'sleep') as slept, self.assertRaisesRegex(OSError, 'TEST_DOWN'):
            sandbox_alerts.fetch('http://TEST:9093')
        self.assertEqual((opened.call_count, slept.call_count), (3, 2))


if __name__ == '__main__':
    unittest.main()
