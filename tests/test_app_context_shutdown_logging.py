import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from src.plugins.ai_chat.runtime import AppContext


class AppContextShutdownLoggingTests(unittest.IsolatedAsyncioTestCase):
    async def test_failing_injected_logger_uses_standard_logger_and_shutdown_continues(self):
        class BrokenResource:
            async def close(self):
                raise RuntimeError('TEST_RESOURCE_CLOSE_FAILURE')

        class BrokenLogger:
            def warning(self, *_args, **_kwargs):
                raise RuntimeError('TEST_LOGGER_FAILURE')

        context = object.__new__(AppContext)
        context.logger = BrokenLogger()
        adapter = SimpleNamespace(stop=AsyncMock())
        context.accounts = {
            'TEST_ACCOUNT': SimpleNamespace(
                services=SimpleNamespace(diagnostics=BrokenResource(), host=None),
                adapter=adapter,
            ),
        }
        context.background_tasks = SimpleNamespace(stop_all=AsyncMock(return_value=0))
        context.running_tasks = SimpleNamespace(cancel_all_and_wait=AsyncMock(return_value=0))
        context.job_gateway = SimpleNamespace(close=AsyncMock())
        context.gateway_router = SimpleNamespace(close=AsyncMock())
        context.db_call = SimpleNamespace(close=AsyncMock())
        context.llm_gateway = context.local_model = None
        context.media_library = context.cold_archive = None
        context.message_ledger = context.conversations = context.delivery_store = None
        context.job_store = context.usage_store = context.turn_journal = None
        context.console_store = context.database = None
        context._closed = context._closing = False

        with self.assertLogs('src.plugins.ai_chat.runtime', level='ERROR') as captured:
            await context.shutdown()

        self.assertTrue(any('Application shutdown logger failed' in line for line in captured.output))
        adapter.stop.assert_awaited_once()
        self.assertTrue(context._closed)
