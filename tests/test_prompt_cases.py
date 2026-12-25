"""The made-up prompt cases can be built and marked without a model."""
from datetime import datetime
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, patch

from src.plugins.ai_chat import agent_loop
from src.plugins.ai_chat.agent_loop import ModelRun
from src.plugins.ai_chat.model_catalog import ModelCatalog
from tests.tool_loop_fixture import final
from tools.dev import prompt_cases as cases, prompt_eval

CATALOG = ModelCatalog.from_json(json.dumps({"default": "test", "profiles": {"test": {
    "provider": "TEST", "model": "TEST", "base_url": "http://127.0.0.1:1", "api_key": "TEST"}}}), default_profile="test")


def run(*calls, answer=""):
    return cases.Run([(name, arguments) for name, arguments in calls], answer)


class PromptCaseTests(unittest.IsolatedAsyncioTestCase):
    def test_every_case_can_be_asked(self):
        known = {tool["function"]["name"] for tool in prompt_eval.tools(private=True)}
        self.assertLessEqual(set(cases.RESULTS), known)
        self.assertEqual(len({case.name for case in cases.CASES}), len(cases.CASES))
        for case in cases.CASES:
            with self.subTest(case.name):
                self.assertLessEqual(set(case.results), known)
                self.assertNotIn(",", case.name)
                prompt_eval.CLOCK.set(datetime.now(prompt_eval.SHANGHAI_TZ))
                self.assertNotIn("#N", prompt_eval.prompt(case).user_text)

    async def test_an_answer_is_marked_by_the_checks_of_its_case(self):
        case = next(case for case in cases.CASES if case.name == "断了问别的")
        for answer, missed in (("1776", 0), ("1766", 1), ("[已读] 1776", 1), ("1776 [silence]", 1)):
            with self.subTest(answer):
                self.assertEqual(len(await prompt_eval.mistakes(case, run(answer=answer), ModelRun())), missed)
        redrawn = run(("generate_image", {"prompt": "TEST"}), answer="1776")
        self.assertEqual(len(await prompt_eval.mistakes(case, redrawn, ModelRun())), 1)

    async def test_a_case_goes_through_the_real_loop_with_canned_results(self):
        case = next(case for case in cases.CASES if case.name == "以前的事翻记录")
        call = final("")
        call.choices[0].message.tool_calls = [
            NS(id="TEST", function=NS(name="history", arguments='{"query": "爬山"}'))]
        requests = []

        async def answer(_profile, **request):
            requests.append(json.loads(json.dumps(request["messages"], default=str)))
            return call if len(requests) == 1 else final("大山说的")

        with patch.object(agent_loop, "_invoke_completion", AsyncMock(side_effect=answer)):
            done = await prompt_eval.play(case, ModelRun(profile=CATALOG.resolve("test")))
        self.assertEqual(done.calls, [("history", {"query": "爬山"})])
        self.assertIn("周末有人去爬山吗", json.dumps(requests[1], ensure_ascii=False))
        self.assertEqual(await prompt_eval.mistakes(case, done, ModelRun()), [])
