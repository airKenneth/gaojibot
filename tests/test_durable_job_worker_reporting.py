import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from src.plugins.ai_chat.workers.durable_jobs import DurableJobWorker


class RecordingLogger:
    def __init__(self):
        self.warnings = []

    def warning(self, message, *args, **_kwargs):
        self.warnings.append(message % args if args else str(message))


class DurableJobWorkerReportingTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_settlement_lookup_is_reported_before_handler_cancel(self):
        logger = RecordingLogger()
        store = SimpleNamespace(
            lease_seconds=0.3,
            renew_lease=lambda *_args, **_kwargs: False,
            get=Mock(side_effect=RuntimeError('TEST_SETTLEMENT_LOOKUP_FAILURE')),
        )

        async def call(function, *args, **kwargs):
            return function(*args, **kwargs)

        worker = DurableJobWorker(store, logger=logger, database_calls=call)
        job = SimpleNamespace(job_id=1, handle='TEST_JOB', lease_generation=1)
        handler = asyncio.create_task(asyncio.Event().wait())
        with patch('src.plugins.ai_chat.workers.durable_jobs.asyncio.sleep', new=AsyncMock()):
            await worker._heartbeat(job, handler)
        with self.assertRaises(asyncio.CancelledError):
            await handler
        self.assertTrue(any('settlement lookup failed' in message for message in logger.warnings))
