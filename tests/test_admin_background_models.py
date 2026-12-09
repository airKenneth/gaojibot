import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import APIRouter

from src.plugins.ai_chat.admin_api import background_agents


class BackgroundModelPickerTests(unittest.IsolatedAsyncioTestCase):
    async def test_upstream_model_refresh_failure_is_reported_and_returns_empty_list(self):
        context = SimpleNamespace(
            new_router=APIRouter,
            services=SimpleNamespace(
                background_jobs=None, model_preferences=object(),
                settings=object(), model_catalog=object(),
            ),
        )
        model_settings = SimpleNamespace(get=Mock(return_value=('TEST_MODEL', 'TEST_EFFORT')),
                                         chain=Mock(return_value=['TEST_MODEL']))
        with patch.object(background_agents, 'BackgroundModelSettings', return_value=model_settings), \
                patch.object(background_agents, 'authorize'):
            router = background_agents.create_router(context)
        endpoint = next(route.endpoint for route in router.routes
                        if getattr(route, 'path', None) == '/api/background-agents')

        with (
            patch.object(background_agents, 'authorize'),
            patch.object(background_agents, 'upstream_profile',
                          side_effect=RuntimeError('TEST_UPSTREAM_FAILURE')),
            # Monotonic time shortly after boot must not count as a fresh cache.
            patch.object(background_agents.time, 'monotonic', return_value=1.0),
            self.assertLogs('src.plugins.ai_chat.admin_api.background_agents',
                            level='WARNING') as captured,
        ):
            result = await endpoint(authorization=None)

        self.assertEqual(result['settings']['models'], [])
        self.assertIn('Background model list refresh failed', captured.output[0])
