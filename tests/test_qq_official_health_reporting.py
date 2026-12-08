import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from prometheus_client import CollectorRegistry

from src.plugins.ai_chat.adapters.qq_official.observability import OfficialObservability


class OfficialHealthFailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_download_and_sampling_failures_are_reported_as_degraded(self):
        class BrokenHost:
            def download_status(self):
                raise RuntimeError('TEST_DOWNLOAD_FAILURE')

        account = SimpleNamespace(adapter=None, services=SimpleNamespace(host=BrokenHost()))
        with self.assertLogs(
            'src.plugins.ai_chat.adapters.qq_official.observability', level='WARNING'
        ) as captured:
            downloaded = OfficialObservability._download(account)
        self.assertFalse(any(downloaded.values()))
        self.assertIn('Official host status download failed', captured.output[0])

        adapter = SimpleNamespace(
            config=SimpleNamespace(enabled=True), observer=None, _token=object(),
            _calls=AsyncMock(side_effect=RuntimeError('TEST_SAMPLE_FAILURE')),
        )
        account = SimpleNamespace(adapter=adapter, services=SimpleNamespace(host=None))
        monitor = OfficialObservability(account, registry=CollectorRegistry(), clock=lambda: 123)
        with self.assertLogs(
            'src.plugins.ai_chat.adapters.qq_official.observability', level='WARNING'
        ) as captured:
            result = await monitor.sample()
        self.assertEqual(result['reason'], 'diagnostics_unavailable')
        self.assertIn('Official health sample failed', captured.output[0])
        await monitor.close()
