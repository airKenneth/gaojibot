"""A new message stops a model call that is still silent, and only that."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, patch

from src.plugins.ai_chat.agent_loop import FinalStreamState, TurnInterrupt, run_tool_loop
from tests.tool_loop_fixture import batch, final, loop_inputs, tool


class TurnInterruptTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.interrupt = TurnInterrupt()
        self.queued: list[str] = []
        self.requests: list[list[dict]] = []
        self.stopped = 0

    def arrive(self, text):
        self.queued.append(f"[新消息]\n{text}")
        self.interrupt.message_arrived()

    async def feedback(self):
        notes = self.queued[:]
        self.queued.clear()
        self.interrupt.pending = False
        return notes

    async def think(self):
        """A model call that stays silent until it is stopped."""
        try:
            await asyncio.wait_for(asyncio.Event().wait(), 5)
        except asyncio.CancelledError:
            self.stopped += 1
            raise

    async def ask(self, completion, **values):
        async def recorded(**kwargs):
            self.requests.append(kwargs['messages'])
            return await completion(len(self.requests), kwargs)

        with patch('src.plugins.ai_chat.agent_loop._create_completion', new=recorded):
            return await asyncio.wait_for(run_tool_loop(**loop_inputs(**{
                'user_text': 'TEST first', 'tools': [tool('schedule_list')], 'system_prompt': 'TEST',
                'execute_tool': AsyncMock(return_value='TEST result'), 'feedback_provider': self.feedback,
                'interrupt': self.interrupt, **values})), 5)

    async def test_silent_call_stops_and_both_messages_are_answered_together(self):
        async def completion(count, _kwargs):
            if count == 1:
                asyncio.get_running_loop().call_later(0.01, self.arrive, 'TEST second')
                await self.think()
            return final('TEST both')

        # The stopped call does not use up the only round.
        self.assertEqual(await self.ask(completion, max_tool_rounds=1), 'TEST both')
        self.assertEqual((self.stopped, len(self.requests)), (1, 2))
        self.assertEqual(self.requests[1][:-1], self.requests[0])
        self.assertEqual(self.requests[1][-1], {'role': 'user', 'content': '[新消息]\nTEST second'})

    async def test_at_most_three_calls_in_a_row_are_stopped(self):
        async def completion(count, _kwargs):
            self.arrive(f'TEST more {count}')
            if count <= 3:
                await self.think()
            await asyncio.sleep(0.01)
            return batch('schedule_list') if count == 4 else final('TEST done')

        async def last_batch():
            notes = await self.feedback()
            return notes if len(self.requests) < 5 else []

        with self.assertLogs('src.plugins.ai_chat.agent_loop', 'INFO') as logs:
            self.assertEqual(await self.ask(completion, feedback_provider=last_batch), 'TEST done')
        self.assertEqual(self.stopped, 3)
        self.assertIn('(3 in a row)', '\n'.join(logs.output))
        for count in range(1, 5):
            self.assertIn(f'TEST more {count}', str(self.requests[4]))

    async def test_nothing_is_stopped_once_speech_has_started(self):
        spoken = []

        async def speak(text):
            spoken.append(text)
            self.arrive('TEST too late')
            await asyncio.sleep(0.01)

        def chunk(text):
            return NS(choices=[NS(delta=NS(content=text, tool_calls=None), finish_reason=None)], usage=None)

        async def stream():
            await asyncio.sleep(0)
            # Arrives in the same instant as the first paragraph: speech wins.
            self.arrive('TEST same instant')
            yield chunk('TEST one。\n\n')
            yield chunk('TEST two。')

        async def completion(_count, _kwargs):
            return stream()

        answer = await self.ask(completion, final_text_sink=speak, final_stream_state=FinalStreamState())
        self.assertEqual(answer, 'TEST one。\n\nTEST two。')
        self.assertEqual(spoken, ['TEST one。\n\n'])
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.queued, ['[新消息]\nTEST same instant', '[新消息]\nTEST too late'])

    async def test_the_sink_still_decides_what_may_be_streamed(self):
        class Sink:
            ready_prefix = staticmethod(lambda text: ('', text))
            spoken = AsyncMock()

            async def __call__(self, text):
                await self.spoken(text)

        async def stream():
            for text in ('TEST cited [1]。\n\n', 'TEST end'):
                yield NS(choices=[NS(delta=NS(content=text, tool_calls=None), finish_reason=None)], usage=None)

        async def completion(_count, _kwargs):
            return stream()

        sink = Sink()
        await self.ask(completion, final_text_sink=sink, final_stream_state=FinalStreamState())
        sink.spoken.assert_not_awaited()

    async def test_a_running_tool_finishes_and_the_message_joins_the_next_call(self):
        finished = []

        async def lookup(*_args, **_kwargs):
            self.arrive('TEST during tool')
            await asyncio.sleep(0.01)
            finished.append(True)
            return 'TEST result'

        async def completion(count, _kwargs):
            return batch('schedule_list') if count == 1 else final('TEST answer')

        self.assertEqual(await self.ask(completion, execute_tool=lookup), 'TEST answer')
        self.assertEqual((finished, len(self.requests)), ([True], 2))
        self.assertIn('TEST during tool', self.requests[1][-1]['content'])

    async def test_wrapping_up_is_not_stopped(self):
        async def completion(count, _kwargs):
            self.arrive('TEST while closing')
            await asyncio.sleep(0.01)
            return final('TEST wrapped up')

        answer = await self.ask(completion, tools=[tool('say')], max_tool_rounds=1, foreground_quiet_calls=1)
        self.assertEqual(answer, 'TEST wrapped up')
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(len(self.queued), 1)

    async def test_stopping_the_turn_itself_still_cancels_it(self):
        async def completion(_count, _kwargs):
            await self.think()

        task = asyncio.get_running_loop().create_task(self.ask(completion))
        await asyncio.sleep(0.02)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual((self.stopped, len(self.requests)), (1, 1))

    async def test_a_model_timeout_is_not_mistaken_for_a_new_message(self):
        async def completion(_count, _kwargs):
            raise TimeoutError('TEST provider timeout')

        with self.assertRaisesRegex(TimeoutError, 'TEST provider timeout'):
            await self.ask(completion)
        self.assertEqual(len(self.requests), 1)


if __name__ == '__main__':
    unittest.main()
