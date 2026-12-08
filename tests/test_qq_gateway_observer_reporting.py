import unittest
from types import SimpleNamespace

from src.qq_official.gateway import GatewayConnection


class GatewayObserverReportingTests(unittest.TestCase):
    def test_observer_failure_is_reported_without_changing_gateway_state(self):
        class BrokenObserver:
            def observe(self, *_args, **_kwargs):
                raise RuntimeError('TEST_OBSERVER_FAILURE')

        connection = GatewayConnection(SimpleNamespace())
        connection.state = 'ready'
        connection.observer = BrokenObserver()
        with self.assertLogs('src.qq_official.gateway', level='WARNING') as captured:
            connection.state = 'closed'
        self.assertEqual(connection.state, 'closed')
        self.assertIn('QQ gateway state observer failed', captured.output[0])
