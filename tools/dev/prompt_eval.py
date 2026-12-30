"""Ask the real chat model made-up questions and check what it does.

A prompt change that fixes one habit can break another, and unit tests cannot see
that. Each case in prompt_cases.py is one made-up turn: the system prompt, the tool
list and the tool loop are the real ones, the tool results are canned, and nothing
is sent anywhere. Every answer costs model quota, so requests go out two at a time
and a refused request (after waiting out a short outage) ends the run.

Usage: tools/dev/prompt_eval.sh <ssh target> [-n 1] [--only name,name] [--profile name] [-v]
Exit status: 0 all passed, 1 some failed, 2 some could not be run.
"""

from __future__ import annotations

import argparse
import asyncio
from contextvars import ContextVar
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.plugins.ai_chat import agent_loop
from src.plugins.ai_chat.adapters.qq_official.media_tools import NAMES as MEDIA_TOOLS, definition as media_tool
from src.plugins.ai_chat.adapters.qq_official.notes import NOTES
from src.plugins.ai_chat.agent_loop import AgentPrompt, AgentTrace, ModelRun, ToolLoopCallbacks, ToolLoopLimits, ToolSet, run_tool_loop
from src.plugins.ai_chat.config import settings
from src.plugins.ai_chat.llm_gateway import LLMError, LLMGateway
from src.plugins.ai_chat.model_catalog import ModelCatalog
from src.plugins.ai_chat.prompt import system_prompt
from src.plugins.ai_chat.runtime_clock import SHANGHAI_TZ, runtime_clock_prompt
from src.plugins.ai_chat.skills import SkillRegistry
from src.plugins.ai_chat.tools import _base_registry
from tools.dev.prompt_cases import ALWAYS, CASES, RESULTS, Case, Run

FIRST_ID = 101
CLOCK: ContextVar[datetime] = ContextVar("CLOCK")


def prompt(case: Case) -> AgentPrompt:
    now = CLOCK.get()
    new_id = FIRST_ID + len(case.chat)

    def line(index: int, text: str) -> str:
        who, _, said = text.partition(": ")
        when = now - timedelta(minutes=len(case.chat) - index)
        return f"[{when:%m-%d %H:%M} {who} #{FIRST_ID + index}] {said}".replace("#N", f"#{new_id}")

    who, _, said = case.new.partition(": ")
    text = line(len(case.chat), case.new) if re.search(r"\[(file|image|video)#", said) else said
    return AgentPrompt(
        user_text=f"[判定：{case.aside}]\n{text}" if case.aside else text,
        system_prompt=system_prompt(settings.system_prompt, SkillRegistry(ROOT / "skills").prompt_index(),
                                    settings.style_examples, notes=NOTES),
        group_context=("\n".join(line(i, text) for i, text in enumerate(case.chat)),) if case.chat else (),
        memory_context=case.memory, current_user=who if case.private or case.aside else who + "（@你）",
        tool_context=case.context,
    )


def tools(private: bool) -> list:
    base = [handler.definition_for(None) for handler in _base_registry().handlers]
    return [*(t for t in base if private or t["function"]["name"] != "voice_call"),
            *(media_tool(name) for name in sorted(MEDIA_TOOLS))]


async def _nothing(name: str, arguments: dict) -> str:
    return ""


NO_TOOLS = ToolSet([], _nothing)


async def play(case: Case, model: ModelRun) -> Run:
    run = Run()

    async def execute(name: str, arguments: dict) -> str:
        run.calls.append((name, arguments))
        result = case.results.get(name, RESULTS.get(name, {"ok": True}))
        if callable(result):
            result = result(arguments)
        return json.dumps(result, ensure_ascii=False)

    CLOCK.set(datetime.fromisoformat(f"2026-12-23 {case.clock}").replace(tzinfo=SHANGHAI_TZ))
    run.final = await run_tool_loop(
        prompt(case), ToolSet(tools(case.private), execute), model=model,
        limits=ToolLoopLimits(max_rounds=10, max_calls_per_round=24, max_total_calls=40, foreground=True),
        callbacks=ToolLoopCallbacks(tool_batch_sink=run.rounds.append))
    return run


async def mistakes(case: Case, run: Run, model: ModelRun) -> list[str]:
    missed = [check.label for check in [*case.want, *ALWAYS] if check.test is not None and not check.test(run)]
    for check in case.want:
        if check.question:
            verdict = await run_tool_loop(AgentPrompt(
                system_prompt="你在检查群聊机器人 gaoji 的一次回复。先用一句话说理由，最后一行只写“是”或“否”。",
                user_text=f"{case.new}\n\ngaoji 的回复：{run.spoken}\n\n问题：{check.question}"), NO_TOOLS, model=model)
            if not verdict.strip().endswith(("是", "是。")):
                missed.append(check.label)
    return missed


def show(run: Run) -> str:
    calls = [f"    {name} {json.dumps(a, ensure_ascii=False)[:300]}" for name, a in run.calls]
    return "\n".join([*calls, "    → " + run.final.strip().replace("\n", " / ")[:500]])


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=1, help="times each case is asked")
    parser.add_argument("--only", default="", help="case names, separated by commas")
    parser.add_argument("--profile", default="", help="model profile; the default one if left out")
    parser.add_argument("-v", action="store_true", help="show every answer, not only the failed ones")
    options = parser.parse_args()
    names = [name for name in options.only.split(",") if name]
    if unknown := set(names) - {case.name for case in CASES}:
        parser.error(f"no such case: {', '.join(sorted(unknown))}")
    chosen = [case for case in CASES if not names or case.name in names]
    catalog, gateway = ModelCatalog.from_settings(settings), LLMGateway()
    agent_loop.configure_llm_runtime(catalog, gateway)
    agent_loop.runtime_clock_prompt = lambda: runtime_clock_prompt(CLOCK.get())
    profile = catalog.resolve_runtime(profile=options.profile or None)
    trace = AgentTrace()
    model, limit, stopped = ModelRun(profile=profile, trace=trace), asyncio.Semaphore(2), []

    async def attempt(case: Case) -> tuple[Run, list[str]] | None:
        async with limit:
            if stopped:
                return None
            try:
                run = await play(case, model)
                return run, await mistakes(case, run, model)
            except LLMError as error:
                stopped.append(f"{type(error).__name__}: {error}")
                return None

    async def ask(case: Case) -> bool | None:
        done = [r for r in await asyncio.gather(*(attempt(case) for _ in range(options.n))) if r is not None]
        if any(missed for _, missed in done):
            # One odd answer proves little: two more, and most of them have to be right.
            done += [r for r in await asyncio.gather(attempt(case), attempt(case)) if r is not None]
        good = sum(not missed for _, missed in done)
        passed = good * 2 > len(done) if done else None
        mark = "没跑" if passed is None else "通过" if passed else "没过"
        print(f"{mark} {good}/{len(done)} {case.name}", flush=True)
        for run, missed in done:
            if missed or options.v:
                print("\n".join([*(f"  ✗ {label}" for label in missed), show(run)]), flush=True)
        return passed

    results = await asyncio.gather(*(ask(case) for case in chosen))
    await gateway.close()
    print(f"\n{profile.name}: {results.count(True)}/{len(chosen)} 题通过，输入 {trace.input_tokens} token（缓存 {trace.cached_tokens}），"
          f"输出 {trace.output_tokens}")
    if stopped:
        print(f"模型请求失败，剩下的没跑：{stopped[0]}")
        return 2
    return int(not all(results))


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
