"""A provider that is briefly down costs a wait, not the turn."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from types import SimpleNamespace as NS
import time
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from openai import RateLimitError

from src.plugins.ai_chat.agent_loop import FinalStreamState, TurnInterrupt, run_tool_loop
from src.plugins.ai_chat.llm_gateway import (
    LLMConfigError, LLMConnectionError, LLMOutcomeUnknownError, LLMProviderError, LLMRateLimitError,
    _completion_error, is_outage,
)
from tests import test_empty_answer_after_delivery as chat_fixture
from tests.tool_loop_fixture import batch, final, loop_inputs, tool

DOWN = LLMProviderError('TEST_PROVIDER', 503)


class ModelOutageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.now = 1000.0
        self.pauses: list[float] = []
        self.requests: list[list[dict]] = []
        self.notice = AsyncMock()

    @contextmanager
    def clock(self, during_pause=None):
        """Pauses pass at once on a clock of their own."""
        real_sleep = asyncio.sleep

        async def sleep(seconds):
            self.pauses.append(seconds)
            if during_pause is not None:
                await during_pause(seconds)
            self.now += seconds
            await real_sleep(0)

        with (patch('src.plugins.ai_chat.agent_loop.time', NS(monotonic=lambda: self.now, time=time.time)),
              patch('asyncio.sleep', sleep)):
            yield

    async def ask(self, *outcomes, during_pause=None, **values):
        """Run a turn whose model calls end in these ways; the last one repeats."""
        async def completion(**kwargs):
            self.requests.append(kwargs['messages'])
            outcome = outcomes[min(len(self.requests), len(outcomes)) - 1]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome() if callable(outcome) else outcome

        with patch('src.plugins.ai_chat.agent_loop._create_completion', new=completion), self.clock(during_pause):
            return await run_tool_loop(**loop_inputs(**{
                'user_text': 'TEST question', 'tools': [tool('schedule_list')], 'system_prompt': 'TEST',
                'execute_tool': AsyncMock(return_value='TEST result'), 'outage_notice': self.notice, **values}))

    async def test_a_short_outage_is_waited_out_without_a_word(self):
        self.assertEqual(await self.ask(DOWN, LLMConnectionError('TEST'), final('TEST answer')), 'TEST answer')
        self.assertEqual(self.pauses, [5, 10])
        self.assertEqual(self.requests[0], self.requests[2])
        self.notice.assert_not_awaited()

    async def test_finished_tool_work_is_kept_and_not_repeated(self):
        execute = AsyncMock(return_value='TEST result')
        answer = await self.ask(batch('schedule_list'), DOWN, DOWN, final('TEST answer'),
                                execute_tool=execute, max_tool_rounds=2)
        self.assertEqual(answer, 'TEST answer')
        execute.assert_awaited_once()
        self.assertIn('TEST result', str(self.requests[-1]))

    async def test_a_longer_outage_is_explained_once(self):
        self.assertEqual(await self.ask(*[DOWN] * 7, final('TEST answer')), 'TEST answer')
        self.assertEqual(self.pauses, [5, 10, 20, 30, 60, 60, 60])
        self.notice.assert_awaited_once_with()

    async def test_the_next_outage_of_a_turn_gets_its_own_wait(self):
        await self.ask(*[DOWN] * 7, batch('schedule_list'), *[DOWN] * 7, final('TEST answer'))
        self.assertEqual(self.pauses[:7], self.pauses[7:])
        self.notice.assert_awaited_once_with()

    async def test_it_gives_up_after_five_minutes(self):
        with self.assertRaises(LLMProviderError):
            await self.ask(DOWN)
        self.assertEqual(sum(self.pauses), 245)
        self.assertEqual(len(self.requests), len(self.pauses) + 1)

    async def test_it_gives_up_before_the_turn_itself_is_cut_off(self):
        with self.assertRaises(LLMProviderError):
            await self.ask(DOWN, deadline=self.now + 70)
        self.assertEqual(self.pauses, [5, 10, 20])

    async def test_a_rate_limit_is_waited_out_only_for_the_time_the_provider_named(self):
        self.assertEqual(await self.ask(LLMRateLimitError('TEST', retry_after=40), final('TEST answer')), 'TEST answer')
        self.assertEqual(self.pauses, [40])
        self.notice.assert_awaited_once_with()
        for retry_after in (None, 3600):
            with self.subTest(retry_after=retry_after):
                self.requests.clear()
                self.pauses.clear()
                with self.assertRaises(LLMRateLimitError):
                    await self.ask(LLMRateLimitError('TEST', retry_after=retry_after))
                self.assertEqual((len(self.requests), self.pauses), (1, []))

    async def test_a_failure_that_waiting_cannot_fix_is_reported_at_once(self):
        # A lost answer may have been worked on already, so it isn't sent twice either.
        for error in (LLMProviderError('TEST', 400), LLMProviderError('TEST', 401), LLMProviderError('TEST', 500),
                      LLMProviderError('TEST', 429), LLMConfigError('TEST'), LLMOutcomeUnknownError('TEST')):
            with self.subTest(error=repr(error)):
                self.requests.clear()
                with self.assertRaises(type(error)):
                    await self.ask(error)
                self.assertEqual((len(self.requests), self.pauses), (1, []))

    async def test_only_a_request_that_was_never_taken_is_an_outage(self):
        profile = NS(provider='TEST_PROVIDER')
        for raised, kind, outage in (
            (httpx.ConnectError('TEST'), LLMConnectionError, True),
            (httpx.ConnectTimeout('TEST'), LLMConnectionError, True),
            (httpx.RemoteProtocolError('TEST'), LLMOutcomeUnknownError, False),
            (httpx.ReadTimeout('TEST'), LLMOutcomeUnknownError, False),
            (TimeoutError(), LLMOutcomeUnknownError, False),
        ):
            with self.subTest(raised=repr(raised)):
                error = _completion_error(profile, raised)
                self.assertIs(type(error), kind)
                self.assertEqual(is_outage(error), outage)

    def test_the_named_time_is_read_from_the_answer(self):
        for value, expected in (('40', 40.0), (None, None), ('Fri, 25 Dec 2026 12:00:00 GMT', None), ('-1', None), ('nan', None)):
            with self.subTest(value=value):
                answer = httpx.Response(429, headers={'retry-after': value} if value else {},
                                        request=httpx.Request('POST', 'http://127.0.0.1'))
                error = _completion_error(NS(provider='TEST'), RateLimitError('TEST', response=answer, body=None))
                self.assertIsInstance(error, LLMRateLimitError)
                self.assertEqual(error.retry_after, expected)

    async def test_a_new_message_ends_the_pause_and_joins_the_next_try(self):
        interrupt, queued = TurnInterrupt(), []

        async def arrive(_seconds):
            if len(self.pauses) == 3:
                queued.append('[新消息]\nTEST second')
                interrupt.message_arrived()
                await asyncio.Event().wait()

        async def feedback():
            notes = queued[:]
            queued.clear()
            interrupt.pending = False
            return notes

        answer = await self.ask(*[DOWN] * 4, final('TEST both'), during_pause=arrive,
                                interrupt=interrupt, feedback_provider=feedback, max_tool_rounds=1)
        self.assertEqual(answer, 'TEST both')
        self.assertEqual(self.requests[2], self.requests[0])
        self.assertIn('TEST second', self.requests[3][-1]['content'])
        # The wait goes on where it was instead of starting over.
        self.assertEqual(self.pauses, [5, 10, 20, 30])

    async def test_nothing_is_asked_again_once_something_was_said(self):
        async def stream():
            yield NS(choices=[NS(delta=NS(content='TEST one。\n\n', tool_calls=None), finish_reason=None)], usage=None)
            raise LLMOutcomeUnknownError('TEST')

        spoken = AsyncMock()
        with self.assertRaises(LLMOutcomeUnknownError):
            await self.ask(stream, final_text_sink=spoken, final_stream_state=FinalStreamState())
        spoken.assert_awaited_once()
        self.assertEqual(len(self.requests), 1)


class OutageNoticeTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = chat_fixture.EmptyAnswerAfterDeliveryTests.asyncSetUp
    _service = chat_fixture.EmptyAnswerAfterDeliveryTests._service
    _platform = chat_fixture.EmptyAnswerAfterDeliveryTests._platform

    async def notice_for(self, **changes):
        from dataclasses import replace
        inbound = replace(self.inbound, **changes)
        progress = NS(say=AsyncMock())
        notices = []

        async def llm(*_args, **kwargs):
            notices.append(kwargs['callbacks'].outage_notice)
            return 'TEST answer'

        await self._service(llm=llm).ask(inbound, self._platform(progress=progress), 'TEST question',
                                         selected_profile_override=self.profile)
        if notices[0] is None:
            return None
        await notices[0]()
        return progress.say.await_args.args[0]

    async def test_only_someone_who_asked_directly_is_told(self):
        self.assertIn('不用重发', await self.notice_for(mentions_bot=True))
        self.assertIsNone(await self.notice_for(mentions_bot=False))


if __name__ == '__main__':
    unittest.main()
