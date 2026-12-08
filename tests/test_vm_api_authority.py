import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from src.plugins.ai_chat.application.vm_api import VMAPIAuthority


class VMAPIMonitorTests(unittest.IsolatedAsyncioTestCase):
    async def test_authority_check_failure_is_reported_before_scope_revocation(self):
        authority = VMAPIAuthority(Mock())
        scope = SimpleNamespace(
            requests={object()}, revoked=False,
            current=AsyncMock(side_effect=RuntimeError('TEST_AUTHORITY_FAILURE')),
            close=Mock(),
        )
        authority.scopes['TEST_SCOPE'] = scope

        with (
            patch('src.plugins.ai_chat.application.vm_api.asyncio.sleep',
                  side_effect=asyncio.CancelledError),
            self.assertLogs('src.plugins.ai_chat.application.vm_api', level='WARNING') as captured,
            self.assertRaises(asyncio.CancelledError),
        ):
            await authority._monitor()

        self.assertIn('VM authority monitor failed', captured.output[0])
        scope.close.assert_called_once_with()
