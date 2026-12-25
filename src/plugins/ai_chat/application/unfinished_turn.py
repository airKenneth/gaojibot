"""Give someone's next turn the steps of their last one when it broke off before an answer.

The last request of every turn is already kept for a while, with each finished step in it.
It is shown as text rather than replayed as messages: thinking signatures belong to one model,
and after an outage people often switch to another. It is read again from the database, so a
restart in between loses nothing.
"""
from __future__ import annotations

import re
import time

from ..platform_types import InboundMessage
from ..prompt_context import quote_evidence, truncate_head_tail, unquote_evidence

# Later than this the person has most likely moved on.
WINDOW_SECONDS = 86400
MAX_CHARS = 48_000
_STEP_CHARS = 6_000
_CITATION = re.compile(r"\[(\d{1,3})\]")
_INTRO = (
    "[上次没做完]\n"
    "对方上次找你（{asked}），你做到一半断了，没来得及回答。下面是断之前已经做完的步骤和结果。"
    "对方要你继续，就从这里接着做：做完的不用重做，已经发出去的不要再发。对方说的是别的事，就先办那件事。\n"
)


def _text(message: dict) -> str:
    content = message.get("content") or ""
    if isinstance(content, str):
        return content
    return "\n".join(str(part.get("text") or "") for part in content if part.get("type") == "text")


def finished_steps(messages) -> list[str]:
    """What this turn did after its question, without anything only one model can read back."""
    start = max((index for index, message in enumerate(messages)
                 if message.get("role") == "user" and _text(message).startswith("[现在]\n")), default=len(messages))
    steps, called = [], False
    for message in messages[start + 1:]:
        role, text = message.get("role"), _text(message).strip()
        if role == "assistant":
            if text:
                steps.append("你的说明：" + text)
            for call in message.get("tool_calls") or ():
                function = call["function"]
                steps.append(f"你调用 {function['name']}：{function['arguments']}")
        elif role == "tool":
            called = True
            # Old result numbers would point at this turn's own search results.
            steps.append("结果：" + _CITATION.sub(r"(\1)", unquote_evidence(text)))
        elif role == "user" and text and not isinstance(message["content"], str):
            steps.append("随结果来的图片（已看过，这里没有原图）：" + text)
    return [truncate_head_tail(step, _STEP_CHARS) for step in steps] if called else []


def unfinished_work(app, inbound: InboundMessage, turn_id: int) -> str:
    """The context block for a turn that follows broken-off ones of the same person, or nothing."""
    turns = app.turn_journal.broken_off_turns(
        inbound.scope, inbound.actor.key, before_turn_id=turn_id, since=int(time.time()) - WINDOW_SECONDS)
    asked, steps = [], []
    for broken_id, message_id in turns:
        request = app.conversations.requests(turn_id=broken_id, limit=1)
        done = finished_steps(request[0]["messages"]) if request else []
        if done:
            asked.append(f"#{message_id}")
            steps.extend(done)
    if not steps:
        return ""
    kept, room = [], MAX_CHARS
    for step in reversed(steps):
        room -= len(step)
        if room < 0:
            kept.append(f"（更早的 {len(steps) - len(kept)} 步略）")
            break
        kept.append(step)
    return _INTRO.format(asked="、".join(asked)) + quote_evidence("\n\n".join(reversed(kept)), "unfinished_turn")
