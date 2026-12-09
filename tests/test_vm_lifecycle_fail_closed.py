import logging
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from src.plugins.ai_chat.application.vm_lifecycle import VMLifecycle


class VMStopSafetyTests(unittest.IsolatedAsyncioTestCase):
    async def test_unknown_guest_job_state_prevents_automatic_stop(self):
        instance = object.__new__(VMLifecycle)
        instance.manager = SimpleNamespace(_guest_exec=AsyncMock(), _running=AsyncMock(return_value=True))
        instance.app = SimpleNamespace(logger=logging.getLogger('tests.test_vm_lifecycle_fail_closed'))
        instance.resident_sandboxes = set()
        instance.store = SimpleNamespace(revoke_vm=AsyncMock(return_value=True))
        instance.api = SimpleNamespace(revoke=Mock())

        for outcome in (
            RuntimeError('TEST_GUEST_QUERY_FAILURE'),
            (1, '', 'TEST_GUEST_COMMAND_FAILURE'),
        ):
            with self.subTest(outcome=type(outcome).__name__):
                instance.manager._guest_exec.reset_mock()
                if isinstance(outcome, BaseException):
                    instance.manager._guest_exec.side_effect = outcome
                else:
                    instance.manager._guest_exec.side_effect = None
                    instance.manager._guest_exec.return_value = outcome
                with self.assertLogs('tests.test_vm_lifecycle_fail_closed', level='WARNING'):
                    self.assertFalse(await VMLifecycle.stopping(
                        instance, 'qqo:conversation:TEST_GROUP', 's123456', automatic=True,
                    ))
                instance.store.revoke_vm.assert_not_awaited()
                instance.api.revoke.assert_not_called()

    async def test_stopped_container_is_stopped_without_guest_query(self):
        instance = object.__new__(VMLifecycle)
        instance.manager = SimpleNamespace(
            _guest_exec=AsyncMock(side_effect=RuntimeError('TEST_NOT_RUNNING')),
            _running=AsyncMock(return_value=False),
        )
        instance.app = SimpleNamespace(logger=logging.getLogger(__name__))
        instance.resident_sandboxes = set()
        instance.store = SimpleNamespace(revoke_vm=AsyncMock(return_value=True))
        instance.api = SimpleNamespace(revoke=Mock())

        async def calls(function, *args, **kwargs):
            return await function(*args, **kwargs)
        instance.calls = calls

        self.assertTrue(await VMLifecycle.stopping(
            instance, 'qqo:conversation:TEST_GROUP', 's123456', automatic=True,
        ))
        instance.manager._guest_exec.assert_not_awaited()
        instance.store.revoke_vm.assert_awaited_once()
        instance.api.revoke.assert_called_once_with('s123456')
