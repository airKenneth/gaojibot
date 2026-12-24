"""Let a quick follow-up continue the last turn instead of starting again from chat lines.

Every turn still ends, is journaled and is delivered on its own. What the model was shown
and did stays in this process for a few minutes, and a follow-up in the same conversation
appends to it, so tool results are still there and the cached prefix stays byte-identical.
A restart loses it, and the next turn starts fresh.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import json
import logging
import re
import time

from ..conversation_scope import ConversationScope
from ..model_budget import text_envelope
from ..platform_types import InboundMessage
from ..timeline import estimate_tokens, is_noise, render_line
from ..web_search import SearchResult

logger = logging.getLogger(__name__)

# How long after a turn ends a follow-up may continue it.
WINDOW_SECONDS = 300
# The most a chain of turns may add on top of the first one's chat context; smaller windows
# get an eighth, like the chat tail, so the follow-up still has room for its own tools.
MAX_TOKENS = 60_000
# Pictures cost few tokens but many bytes; this bounds what one conversation holds in memory.
MAX_BYTES = 16 * 1024 * 1024
# The source list a sent answer ends with, numbered for the reader rather than by tool result.
_SENT_SOURCES = re.compile(r"(?:^|\n)来源：\n(.+)", re.DOTALL)


@dataclass(frozen=True)
class CarriedTurn:
    turn_ids: tuple[int, ...]
    model: tuple[str, str, str]
    system_prompt: str
    # Leading messages that were the first turn's own context, not added since.
    base_count: int
    # Everything after the system prompt, ending with the answer.
    messages: tuple[dict, ...] = ()
    # Messages shown to the last turn beyond its chat snapshot: triggers and mid-turn arrivals.
    shown_ids: frozenset[int] = frozenset()
    # Search results so far; the ids the model has seen stay valid in the follow-up.
    sources: tuple[SearchResult, ...] = ()
    # The last turn's slow-changing context blocks by name.
    blocks: Mapping[str, str] = field(default_factory=dict)


def model_key(profile) -> tuple[str, str, str]:
    # Effort may differ between turns; replayed thinking signatures belong to the model.
    return profile.name, profile.provider_identity, profile.model


class TurnCarry:
    def __init__(self, app) -> None:
        self.app = app
        self._turns: dict[str, tuple[float, CarriedTurn]] = {}

    def begin(self, inbound: InboundMessage, fresh: CarriedTurn) -> tuple[CarriedTurn, tuple[str, ...] | None]:
        """This turn's record, and the chat lines since the last turn when it continues that one."""
        scope = inbound.scope
        current = self.app.message_ledger.canonical_id_for_native(
            scope, inbound.native_message_id, endpoint=inbound.endpoint)
        fresh = replace(fresh, shown_ids=frozenset(
            inbound.batch_message_ids or ((current,) if current is not None else ())))
        held = self._turns.get(scope.key)
        if held is None:
            return fresh, None
        last = held[1]
        lines = self._lines_since(scope, last, fresh)
        if isinstance(lines, str):
            logger.info("Turn %s starts fresh: %s", fresh.turn_ids[-1], lines)
            return fresh, None
        logger.info("Turn %s continues turn %s", fresh.turn_ids[-1], last.turn_ids[-1])
        return replace(fresh, turn_ids=last.turn_ids + fresh.turn_ids, base_count=last.base_count,
                       messages=last.messages, sources=last.sources), lines

    def changed(self, scope_key: str, blocks: Mapping[str, str]) -> dict[str, str]:
        """The blocks a follow-up still has to show: unchanged ones are empty, emptied ones say so."""
        shown = self._turns[scope_key][1].blocks
        return {name: "" if text == shown.get(name, "") else text or "（前面给出的这部分已经清空。）"
                for name, text in blocks.items()}

    def _lines_since(self, scope: ConversationScope, last: CarriedTurn, fresh: CarriedTurn) -> tuple[str, ...] | str:
        journal = self.app.turn_journal
        ended = journal.turn_boundary(scope, last.turn_ids[-1])
        started = journal.turn_boundary(scope, fresh.turn_ids[-1])
        if ended is None or started is None or ended.before_id is None or started.before_id is None:
            return "the last turn is no longer visible"
        if ended.status not in {"succeeded", "silence"} or ended.finished_at is None:
            return f"the last turn ended as {ended.status}"
        if time.time() - ended.finished_at > WINDOW_SECONDS:
            return "the last turn is too old"
        if last.model != fresh.model:
            return "the model changed"
        if last.system_prompt != fresh.system_prompt:
            return "the system prompt changed"
        if self.app.conversations.tail_after(scope.key) >= ended.before_id:
            return "the chat context was cleared or cut since"
        rows = [row for row in self.app.message_ledger.history(
                    scope, after_id=ended.before_id - 1, before_id=started.before_id, limit=None)
                if row.canonical_message_id not in last.shown_ids | fresh.shown_ids and not is_noise(row)]
        # The transcript already holds these answers; only their message numbers are new.
        own = journal.sent_by(last.turn_ids, [row.canonical_message_id for row in rows
                                              if row.direction == "outbound"])
        lines = [render_line(row, max_chars=2000) for row in rows if row.canonical_message_id not in own]
        if own:
            sent = [row for row in rows if row.canonical_message_id in own]
            lines.insert(0, "（你刚才的回复已发出：" + "、".join(
                f"#{row.canonical_message_id}「{row.prompt_text.strip()[:12]}」" for row in sent) + "）")
            lines[1:1] = ["对方看到的来源编号：\n" + found[1] for row in sent
                          if (found := _SENT_SOURCES.search(row.prompt_text))]
        return ("\n".join(lines),) if lines else ()

    def keep(self, scope_key: str, turn: CarriedTurn, transcript: Sequence[dict], profile, answered_by: str) -> None:
        """Hold a finished turn for its follow-up, or say why it can't be continued."""
        now = time.monotonic()
        self._turns = {key: held for key, held in self._turns.items() if now - held[0] <= WINDOW_SECONDS}
        reason = self._refusal(turn, transcript, profile, answered_by)
        if reason:
            self._turns.pop(scope_key, None)
            logger.info("Turn %s can't be continued: %s", turn.turn_ids[-1], reason)
            return
        self._turns[scope_key] = now, replace(turn, messages=tuple(transcript))

    @staticmethod
    def _refusal(turn: CarriedTurn, transcript: Sequence[dict], profile, answered_by: str) -> str:
        if not transcript or transcript[-1].get("role") != "assistant" or transcript[-1].get("tool_calls"):
            return "it has no complete transcript"
        if any(message.get("role") == "system" for message in transcript):
            return "the host had to stop its tool loop"
        if answered_by != profile.model:
            return f"another model answered ({answered_by})"
        if len(json.dumps(list(transcript), ensure_ascii=False)) > MAX_BYTES:
            return "its pictures are too large to hold"
        added = estimate_tokens(json.dumps(text_envelope(list(transcript[turn.base_count:])), ensure_ascii=False))
        limit = min(MAX_TOKENS, (profile.max_input_tokens or 128_000) // 8)
        return f"it added about {added} tokens, over {limit}" if added > limit else ""
