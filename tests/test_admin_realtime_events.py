import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.plugins.ai_chat.admin_api.realtime import AdminEventBroker, AdminRealtimeMonitor
from src.plugins.ai_chat.lifecycle import BackgroundTaskSupervisor


class AdminEventTests(unittest.IsolatedAsyncioTestCase):
    async def test_realtime_diagnostic_failures_are_reported_and_safe(self):
        class ConnectionFailure:
            def store_connection(self):
                raise RuntimeError('TEST_CONNECT_FAILURE')

        class BrokenConnection:
            closed = False

            def execute(self, *_args):
                raise RuntimeError('TEST_QUERY_FAILURE')

            def close(self):
                self.closed = True

        class QueryFailure:
            def __init__(self):
                self.connection = BrokenConnection()

            def store_connection(self):
                return self.connection

        broker = AdminEventBroker()
        services = SimpleNamespace(database=ConnectionFailure())
        monitor = AdminRealtimeMonitor(services, broker)
        with self.assertLogs('src.plugins.ai_chat.admin_api.realtime', level='WARNING') as captured:
            self.assertIsNone(monitor._database_counters())
        self.assertIn('Realtime database metrics connection failed', captured.output[0])

        services.database = QueryFailure()
        with self.assertLogs('src.plugins.ai_chat.admin_api.realtime', level='WARNING') as captured:
            self.assertIsNone(monitor._database_counters())
        self.assertTrue(services.database.connection.closed)
        self.assertIn('Realtime database metrics query failed', captured.output[0])

        services = SimpleNamespace(
            accounts=object(), database=None, model_preferences=None,
            reasoning_preferences=None, running_tasks=None,
        )
        broker = AdminEventBroker()
        broker.subscribe()
        monitor = AdminRealtimeMonitor(services, broker)
        with (
            patch('src.plugins.ai_chat.admin_api.official_observability.diagnostics',
                  side_effect=RuntimeError('TEST_DIAGNOSTICS_FAILURE')),
            patch('src.plugins.ai_chat.admin_api.realtime.asyncio.sleep',
                  side_effect=asyncio.CancelledError),
            self.assertLogs('src.plugins.ai_chat.admin_api.realtime', level='WARNING') as captured,
            self.assertRaises(asyncio.CancelledError),
        ):
            await monitor._run()
        self.assertIn('Realtime official diagnostics failed', captured.output[0])

    async def test_realtime_monitor_is_owned_by_application_supervisor(self):
        supervisor = BackgroundTaskSupervisor(Mock())
        monitor = AdminRealtimeMonitor(
            SimpleNamespace(background_tasks=supervisor), AdminEventBroker()
        )
        monitor.start()
        task = monitor._task
        self.assertIsNotNone(task)
        await task
        self.assertIsNone(monitor._task)
        self.assertEqual(await supervisor.stop_all(), 0)

    async def test_slow_subscriber_keeps_every_resource_and_only_one_wakeup(self):
        revisions = {'budgets': 5}
        broker = AdminEventBroker(revisions.copy)
        fast, slow = broker.subscribe(), broker.subscribe()
        slow.set = Mock(wraps=slow.set)
        await asyncio.to_thread(broker.publish, 'budgets')
        self.assertEqual((await broker.receive(fast))['versions'], {'budgets': 5})
        await asyncio.gather(*(asyncio.to_thread(broker.publish_runtime, 'media') for _ in range(64)))
        runtime = await broker.receive(fast)
        self.assertEqual(runtime['resources'], ['media'])
        self.assertNotIn('versions', runtime)
        revisions['budgets'] = 6
        await asyncio.to_thread(broker.publish, 'budgets')
        latest = await broker.receive(slow)
        self.assertEqual((latest['sequence'], latest['resources'], latest['versions']), (66, ['budgets', 'media'], revisions))
        slow.set.assert_called_once()
        broker.unsubscribe(slow)
        broker.publish_runtime('tasks')
        self.assertEqual((await broker.receive(fast))['resources'], ['budgets', 'tasks'])
        self.assertFalse(slow.is_set())
