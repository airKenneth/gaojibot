from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from copy import deepcopy
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any, Literal
from collections.abc import Awaitable, Callable

from .ai_tools import SAY_TOOL_NAME, ToolChoice, ToolDefinition
from .config import settings
from .llm_gateway import (
    LLMConfigError,
    LLMEmptyResponseError,
    LLMError,
    LLMGateway,
    LLMRateLimitError,
    is_outage,
    thinking_extra_body,
)
from .model_catalog import ModelCatalog, ModelProfile
from .model_budget import ModelBudgetExceeded, text_envelope
from .timeline import estimate_tokens
from .observability import current_trace_id, telemetry
from .runtime_clock import runtime_clock_prompt
from .tool_invocation import active_tool_call_id, active_tool_step
from .turn_checkpoint import UNKNOWN_RESULT, durable_messages, safe_content
from .tool_images import ToolImage
from .prompt_context import quote_evidence, truncate_head_tail
from .tool_policy import (
    ToolCatalog,
    ToolPolicy,
    enabled_tool_definitions,
    policy_for_tool,
)

# Keep the single final-answer repair bounded independently of model response deadlines.
_FINAL_ANSWER_REPAIR_TIMEOUT_SECONDS = 60
# Keep durable handoff tool registration within its existing shorter bound.
_HANDOFF_TOOL_TIMEOUT_CAP_SECONDS = 30

ChatMessage = dict[str, Any]
ToolLoopReply = (
    tuple[Literal["continue"], None]
    | tuple[Literal["final"], str]
    | tuple[Literal["tools"], None]
)
ToolExecutor = Callable[[str, dict[str, Any]], Awaitable[str]]
FeedbackProvider = Callable[[], Awaitable[list[str]]]
FinalTextSink = Callable[[str], Awaitable[None]]
TranscriptSink = Callable[[list[ChatMessage]], None]
LoopEventKind = Literal[
    "model_note",
    "tool_started",
    "tool_finished",
    "tool_rejected",
    "tool_compensated",
]


@dataclass(frozen=True)
class AgentLoopEvent:
    kind: LoopEventKind
    sequence: int
    tool_name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    result: str = ""
    state: str = ""
    note: str = ""
    call_id: str = ""
    fingerprint: str = ""
    risk: str = ""
    idempotency: str = ""
    side_effects: tuple[str, ...] = ()
    execution_mode: str = ""
    duration_ms: int = 0


@dataclass
class AgentTrace:
    provider: str = "deepseek-openai-compatible"
    model: str = ""
    profile: str = "default"
    messages: list[ChatMessage] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    model_routes: list[dict[str, str]] = field(default_factory=list)
    model_routing: list[dict[str, Any]] = field(default_factory=list)
    execution_decisions: list[dict[str, Any]] = field(default_factory=list)
    response_models: list[str] = field(default_factory=list)
    trace_id: str = field(default_factory=current_trace_id)
    created_at: int = field(default_factory=lambda: int(time.time()))

    def add_usage(self, response: Any) -> None:
        response_model = str(getattr(response, "model", "") or "").strip()
        if response_model and response_model not in self.response_models:
            self.response_models.append(response_model)
        usage = _model_dump(getattr(response, "usage", None))
        input_tokens = _safe_usage_int(
            usage.get("prompt_tokens") or usage.get("input_tokens")
        )
        output_tokens = _safe_usage_int(
            usage.get("completion_tokens") or usage.get("output_tokens")
        )
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        cached = _safe_usage_int(
            details.get("cached_tokens") if isinstance(details, dict) and "cached_tokens" in details
            else usage.get("prompt_cache_hit_tokens") or usage.get("cache_read_input_tokens")
        )
        cached = min(cached, input_tokens)
        self.cached_tokens += cached
        self.total_tokens += _safe_usage_int(usage.get("total_tokens")) or input_tokens + output_tokens
        telemetry.observe_tokens(self.profile, input_tokens, output_tokens, cached_tokens=cached)

    def to_payload(self) -> dict[str, Any]:
        return {
            "v": 2,
            "execution_decisions": self.execution_decisions,
            "response_models": self.response_models,
            "provider": self.provider,
            "model": self.model,
            "profile": self.profile,
            "created_at": self.created_at,
            "trace_id": self.trace_id,
            "usage": {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "cached_tokens": self.cached_tokens,
                "total_tokens": self.total_tokens,
            },
            "model_routes": self.model_routes,
            "model_routing": self.model_routing,
            "messages": self.messages,
        }


@dataclass(frozen=True)
class AgentPrompt:
    user_text: str
    system_prompt: str
    group_context: tuple[str, ...] | str = ()
    memory_context: str = ""
    current_user: str = ""
    tool_context: str = ""
    input_images: tuple[ToolImage, ...] = ()
    # An earlier turn's messages this one continues; group_context then holds only newer lines.
    prior: tuple[ChatMessage, ...] = ()


@dataclass(frozen=True)
class ToolSet:
    definitions: list[ToolDefinition]
    execute: ToolExecutor
    catalog: ToolCatalog | None = None


@dataclass(frozen=True)
class ModelRun:
    model: str | None = None
    profile: ModelProfile | str | None = None
    trace: AgentTrace | None = None


@dataclass(frozen=True)
class ToolLoopLimits:
    max_rounds: int | None = 3
    max_calls_per_round: int | None = None
    max_total_calls: int | None = None
    # A turn that people in a chat are waiting for: it has to speak up and wrap up in time.
    foreground: bool = False
    # When the turn itself is cut off, on the monotonic clock.
    deadline: float | None = None


@dataclass
class FinalStreamState:
    sent_prefix: str = ""
    streamed_calls: int = 0


LoopEventSink = Callable[[AgentLoopEvent], Awaitable[None]]
ToolHandoff = Callable[
    [str, dict[str, Any], str], Awaitable[str | None]
]
ToolCompensator = Callable[
    [str, dict[str, Any], str], Awaitable[str | None]
]


# A silent model call may be stopped for new messages this many times in a row.
_MAX_RETRACTIONS = 3
# While the provider is down the same model is asked again after these pauses, the last one
# repeating: the person chose this model, so there is no other one to move to.
_OUTAGE_PAUSES = (5, 10, 20, 30, 60)
_OUTAGE_WAIT_SECONDS = 300
# Whoever is waiting is told once the wait gets this long.
_OUTAGE_NOTICE_SECONDS = 20
# What must be left of the turn's own time limit for another try to be worth it.
_OUTAGE_TURN_MARGIN_SECONDS = 30


class TurnInterrupt:
    """Lets a new message stop a model call that has said nothing yet."""

    def __init__(self) -> None:
        # Set while a message that should stop the call is still queued.
        self.pending = False
        self._call: asyncio.Timeout | None = None

    def message_arrived(self) -> None:
        self.pending = True
        if self._call is not None and not self._call.expired():
            self._call.reschedule(0)

    def open(self, call: asyncio.Timeout) -> None:
        self._call = call
        if self.pending:
            call.reschedule(0)

    def close(self) -> None:
        """Speech has started or the call has ended: it can no longer be stopped."""
        call, self._call = self._call, None
        if call is not None and not call.expired():
            call.reschedule(None)


@dataclass(frozen=True)
class ToolLoopCallbacks:
    event_sink: LoopEventSink | None = None
    feedback_provider: FeedbackProvider | None = None
    interrupt: TurnInterrupt | None = None
    final_text_sink: FinalTextSink | None = None
    final_stream_state: FinalStreamState | None = None
    handoff_tool: ToolHandoff | None = None
    compensate_tool: ToolCompensator | None = None
    transcript_sink: TranscriptSink | None = None
    after_tool_round: Callable[[], None] | None = None
    tool_batch_sink: Callable[[tuple[str, ...]], None] | None = None
    final_feedback: Callable[[str], str | None] | None = None
    outage_notice: Callable[[], Awaitable[Any]] | None = None


@dataclass(frozen=True)
class ToolLoopCheckpoint:
    state: dict[str, Any] | None = None
    sink: Callable[[dict[str, Any]], Awaitable[None]] | None = None
    idempotency_key_prefix: str = ""
    replay_safe_tools: frozenset[str] = frozenset()


ToolLoopPhase = Literal["between", "model", "batch", "inflight", "stop"]


@dataclass
class ToolLoopState:
    phase: ToolLoopPhase = "between"
    tool_round: int = 0
    loop_sequence: int = 0
    tool_context_chars: int = 0
    total_tool_calls: int = 0
    next_tool_choice: ToolChoice = "auto"
    stop_reason: str = "工具调用轮次已达到系统上限。"
    fingerprint_history: list[str] = field(default_factory=list)
    fingerprint_counts: dict[str, int] = field(default_factory=dict)
    next_index: int = 0
    batch_images: bool = False
    budget_exhausted: bool = False
    prompt_overhead: int = 0
    closing: bool = False


def _restore_tool_loop_state(
    saved: dict[str, Any] | None,
    tool_choice: ToolChoice,
) -> ToolLoopState:
    if saved is None:
        return ToolLoopState(next_tool_choice=tool_choice)
    total_tool_calls = saved["total_tool_calls"]
    return ToolLoopState(
        phase=saved["phase"],
        tool_round=saved["tool_round"],
        loop_sequence=saved["loop_sequence"],
        tool_context_chars=saved["tool_context_chars"],
        total_tool_calls=total_tool_calls,
        next_tool_choice=saved["next_tool_choice"],
        stop_reason=saved["stop_reason"],
        fingerprint_history=list(saved["fingerprint_history"]),
        fingerprint_counts=dict(saved["fingerprint_counts"]),
        next_index=saved["next_index"],
        batch_images=saved["batch_images"],
        budget_exhausted=saved["budget_exhausted"],
        prompt_overhead=saved.get("prompt_overhead", 0),
        closing=saved.get("closing", False),
    )


def _tool_loop_checkpoint_snapshot(
    state: ToolLoopState,
    messages: list[ChatMessage],
    base_message_count: int,
    phase: ToolLoopPhase,
    index: int,
) -> dict[str, Any]:
    suffix, resumable = durable_messages(messages[base_message_count:])
    return {
        "phase": phase,
        "resumable": resumable,
        "messages": suffix,
        "tool_round": state.tool_round,
        "loop_sequence": state.loop_sequence,
        "tool_context_chars": state.tool_context_chars,
        "total_tool_calls": state.total_tool_calls,
        "next_tool_choice": state.next_tool_choice,
        "stop_reason": state.stop_reason,
        "fingerprint_history": list(state.fingerprint_history),
        "fingerprint_counts": dict(state.fingerprint_counts),
        "next_index": index,
        "batch_images": state.batch_images,
        "budget_exhausted": state.budget_exhausted,
        "prompt_overhead": state.prompt_overhead,
        "closing": state.closing,
    }


def _final_tool_loop_checkpoint_snapshot(answer: str) -> dict[str, Any]:
    resumable = safe_content(answer)
    return {
        "phase": "final",
        "resumable": resumable,
        "answer": answer if resumable else "",
    }


_logger = logging.getLogger(__name__)
_model_catalog: ModelCatalog | None = None
_llm_gateway: LLMGateway | None = None
_active_profile: ContextVar[ModelProfile | None] = ContextVar(
    "ai_chat_active_model_profile",
    default=None,
)
_last_completion_profile: ContextVar[ModelProfile | None] = ContextVar(
    "ai_chat_last_completion_profile",
    default=None,
)


def configure_llm_runtime(
    catalog: ModelCatalog,
    gateway: LLMGateway,
) -> None:
    global _model_catalog, _llm_gateway
    _model_catalog = catalog
    _llm_gateway = gateway


def release_llm_runtime(gateway: LLMGateway) -> None:
    """Discard this runtime's closed client without clearing a newer owner."""
    global _model_catalog, _llm_gateway
    if _llm_gateway is gateway:
        _model_catalog = None
        _llm_gateway = None


def _runtime() -> tuple[ModelCatalog, LLMGateway]:
    global _model_catalog, _llm_gateway
    if _model_catalog is None:
        _model_catalog = ModelCatalog.from_settings(settings)
    if _llm_gateway is None:
        _llm_gateway = LLMGateway()
    return _model_catalog, _llm_gateway


def _resolve_profile(
    profile: ModelProfile | str | None = None,
    model: str | None = None,
) -> ModelProfile:
    catalog, _gateway = _runtime()
    return catalog.resolve_runtime(profile=profile, model=model)


TAIL_PIECE_MARK = "[已读]"


def _build_messages(
    user_text: str,
    *,
    system_prompt: str,
    group_context: tuple[str, ...] | str = (),
    memory_context: str = "",
    current_user: str = "",
    tool_context: str = "",
    input_images: tuple[ToolImage, ...] = (),
    prior: tuple[ChatMessage, ...] = (),
) -> list[ChatMessage]:
    # Stable system and chat tail first, everything that changes last. Gemini merges
    # consecutive user messages and reuses its cache only up to the last whole message,
    # so each tail piece is closed by a short assistant message to keep it separate.
    messages: list[ChatMessage] = [{"role": "system", "content": system_prompt}, *prior]
    pieces = (group_context,) if isinstance(group_context, str) and group_context else group_context
    for index, piece in enumerate(pieces):
        messages.append({"role": "user", "content": ("[聊天记录]\n" if index == 0 else "") + piece})
        messages.append({"role": "assistant", "content": TAIL_PIECE_MARK})
    current = ["[现在]\n" + runtime_clock_prompt()]
    if memory_context:
        current.append("[记忆]\n" + memory_context)
    if tool_context:
        current.append(tool_context)
    current.append("[新消息]\n" + (f"{current_user}：" if current_user else "") + user_text)
    content = '\n\n'.join(current)
    if input_images:
        content = [{'type': 'text', 'text': content},
                   *(part for image in input_images for part in image.parts())]
    messages.append({"role": "user", "content": content})
    return messages


# The chat service sets this to keep exactly what the model was last sent.
request_sink: ContextVar[Callable[[dict[str, Any]], None] | None] = ContextVar("request_sink", default=None)


async def _create_completion(_trace: AgentTrace | None = None, **kwargs: Any) -> Any:
    sink = request_sink.get()
    if sink is not None:
        sink(kwargs)
    profile = _active_profile.get() or _resolve_profile()
    _catalog, gateway = _runtime()
    options = {"route_sink": _trace.model_routing.append} if _trace is not None else {}
    result = await gateway.create_completion_with_profile(profile, **kwargs, **options)
    _last_completion_profile.set(result.profile)
    return result.response


async def _invoke_completion(
    profile: ModelProfile,
    *,
    trace: AgentTrace | None = None,
    **kwargs: Any,
) -> Any:
    # Import lazily: the public agent package exports AgentTrace from this module.
    from .execution_control import assert_job_owned
    assert_job_owned()
    token = _active_profile.set(profile)
    try:
        return await _create_completion(_trace=trace, **kwargs)
    finally:
        _active_profile.reset(token)


# The model cannot tell how long it has been at work, so the host does: until the chat has
# seen a first word, and then at a slower pace.
_FIRST_WORD_SECONDS = 20
_NEXT_WORD_SECONDS = 120
_QUIET_REMINDER = ("\n\n[进度提醒] 群里已经 %d 秒没看到你说话了。下一步就能答完就直接答；还要接着查、接着做，"
                   "就在下一批工具的同一轮先调 say，说一句弄到哪了、还要多久；剩下的活多就交给后台 agent。")

_WRAP_UP = ('[前台收尾] 请在群里说明已经做到哪、查到了什么、还剩什么。工具只能再调这一轮，要用的一起调：'
            '做好的文件和图现在就用 send_file、send_image 发出去；没做完的用一次 agent 交接，'
            '把已知结果、证据、剩余工作和验收条件写进任务。只有拿到回执才能说已启动。')
_CLOSING_TOOLS = {'agent', SAY_TOOL_NAME, 'send_file', 'send_image'}
_DRAWN_TOGETHER = 3  # pictures of one round that wait on the provider side by side
_SEEN_IN_CHAT = {SAY_TOOL_NAME, 'send_image', 'send_file', 'send_file_from_sandbox'}


def _context_limits(profile):
    window = profile.max_input_tokens or 128_000
    input_room = window * 95 // 100 - (profile.max_output_tokens or 4096)
    return min(window // 2, input_room), input_room


def _request_tokens(request, tools):
    # Binary transport bytes aren't model text. A prompt receipt calibrates the next estimate.
    text = json.dumps([text_envelope(request['messages']), tools], ensure_ascii=False, separators=(',', ':'))
    return estimate_tokens(text)


def _completion_kwargs(
    messages: list[ChatMessage],
    profile: ModelProfile,
    evidence_chars: int | None = None,
) -> dict[str, Any]:
    # Account for escaping and boundary overhead on the wire. If a restored
    # transcript exceeds today's budget, retain the newest tool evidence first.
    remaining = 4 * _context_limits(profile)[0] if evidence_chars is None else evidence_chars
    wire_messages = []
    for message in reversed(messages):
        item = dict(message)
        if item.get("role") == "tool":
            limit = min(settings.tool_max_result_chars, remaining)
            quiet = item.pop('quiet_notice', 0)
            note = _QUIET_REMINDER % quiet if quiet and limit > len(_QUIET_REMINDER) + 5 else ''
            item["content"] = quote_evidence(str(item.get("content") or ""), "tool_result",
                stable=True, max_chars=limit - len(note)) + note
            remaining -= len(item["content"])
        wire_messages.append(item)
    wire_messages.reverse()
    request: dict[str, Any] = {
        "model": profile.model,
        "messages": wire_messages,
        "extra_body": thinking_extra_body(profile),
    }
    if profile.temperature is not None:
        request["temperature"] = profile.temperature
    return request


def _model_dump(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        dumped = value.model_dump(exclude_none=True)
        if isinstance(dumped, dict):
            return dumped
    if isinstance(value, dict):
        return value
    if hasattr(value, "__dict__"):
        return {
            str(key): _jsonable(item)
            for key, item in vars(value).items()
            if item is not None
        }
    return {}


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump(exclude_none=True))
    if hasattr(value, "__dict__"):
        return {
            str(key): _jsonable(item)
            for key, item in vars(value).items()
            if item is not None
        }
    return value


def _assistant_tool_message(message: Any) -> ChatMessage:
    payload: ChatMessage = {
        "role": "assistant",
        "content": getattr(message, "content", None) or "",
        "tool_calls": [
            _model_dump(call) for call in (getattr(message, "tool_calls", None) or [])
        ],
    }
    _copy_replay_fields(_model_dump(message), payload)
    return payload


# Gateway fields the next request must carry back unchanged: reasoning text,
# and agy's native Gemini parts with their thought signatures.
_REPLAY_FIELDS = ("reasoning_content", "extra_content")


def _copy_replay_fields(dumped: dict[str, Any], payload: ChatMessage) -> None:
    for name in _REPLAY_FIELDS:
        value = dumped.get(name)
        if value is not None:
            payload[name] = value


def _parse_tool_arguments(raw_arguments: Any) -> dict[str, Any]:
    arguments, _error = _parse_tool_arguments_checked(raw_arguments)
    return arguments


def _parse_tool_arguments_checked(
    raw_arguments: Any,
) -> tuple[dict[str, Any], str]:
    if not isinstance(raw_arguments, str):
        return {}, "工具参数必须是 JSON 对象。"
    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError:
        return {}, "工具参数不是有效 JSON。"
    if not isinstance(arguments, dict):
        return {}, "工具参数 JSON 的顶层必须是对象。"
    return arguments, ""


async def complete_text(
    user_text: str,
    *,
    system_prompt: str,
    group_context: tuple[str, ...] | str = (),
    memory_context: str = "",
    current_user: str = "",
    model: str | None = None,
    profile: ModelProfile | str | None = None,
    tool_context: str = "",
    trace: AgentTrace | None = None,
    final_text_sink: FinalTextSink | None = None,
    final_stream_state: FinalStreamState | None = None,
    input_images: tuple[ToolImage, ...] = (),
) -> str:
    _last_completion_profile.set(None)
    selected_profile = _resolve_profile(profile, model)
    messages = _build_messages(
        user_text,
        system_prompt=system_prompt,
        group_context=group_context,
        memory_context=memory_context,
        current_user=current_user,
        tool_context=tool_context,
        input_images=input_images,
    )
    response, emitted = await _completion_with_optional_stream(
        final_text_sink,
        selected_profile,
        trace=trace,
        **_completion_kwargs(messages, selected_profile),
    )
    if trace is not None:
        _configure_trace(trace, _actual_profile(selected_profile))
        trace.add_usage(response)
        trace.messages.extend(messages)
        trace.messages.append(_assistant_final_message(response.choices[0].message))
    content = response.choices[0].message.content
    if final_stream_state is not None:
        final_stream_state.sent_prefix = emitted
        final_stream_state.streamed_calls += int(bool(emitted))
    return (content or "").strip()


REPLY_SUMMARY_PROMPT = (
    "下面是你刚写好的一条回答，太长了，一条消息发不下；完整版会作为 Markdown 文件跟在后面发出。"
    "用原回答的语气和人称写一段摘要，600 字以内：先给结论，再列最要紧的几点。"
    "不要提文件，系统会自己附上说明。只输出摘要。"
)


async def summarize_reply(text: str, *, profile: ModelProfile | str | None = None) -> str:
    return await complete_text(text, system_prompt=REPLY_SUMMARY_PROMPT, profile=profile)


async def complete_json(
    system_prompt: str,
    user_text: str,
    *,
    model: str | None = None,
    profile: ModelProfile | str | None = None,
    trace: AgentTrace | None = None,
    recover_empty_response: bool = True,
) -> dict[str, Any]:
    _last_completion_profile.set(None)
    selected_profile = _resolve_profile(profile, model)
    if not selected_profile.capabilities.json_mode:
        system_prompt = (
            system_prompt
            + "\n\n只输出一个有效 JSON 对象，不要使用 Markdown 代码块或额外说明。"
        )
    messages: list[ChatMessage] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]
    request = _completion_kwargs(messages, selected_profile)
    if selected_profile.capabilities.json_mode:
        request["response_format"] = {"type": "json_object"}
    completion = _completion_with_optional_stream if recover_empty_response else _completion_once
    response, _ = await completion(
        None,
        selected_profile,
        trace=trace,
        **request,
    )
    if trace is not None:
        _configure_trace(trace, _actual_profile(selected_profile))
        trace.add_usage(response)
        trace.messages.extend(messages)
    content = (response.choices[0].message.content or "").strip()
    if trace is not None:
        trace.messages.append(_assistant_final_message(response.choices[0].message))
    if content.startswith("```"):
        content = content.split("\n", 1)[-1]
        if content.rstrip().endswith("```"):
            content = content.rstrip()[:-3].rstrip()
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Model background job returned invalid JSON") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("Model background job must return a JSON object")
    return payload


class _ToolLoopRun:
    def __init__(
        self,
        prompt: AgentPrompt,
        toolset: ToolSet,
        model: ModelRun,
        tool_choice: ToolChoice,
        limits: ToolLoopLimits,
        callbacks: ToolLoopCallbacks,
        checkpoint: ToolLoopCheckpoint | None,
    ) -> None:
        self.prompt = prompt
        self.toolset = toolset
        self.model = model
        self.tool_choice = tool_choice
        self.limits = limits
        self.callbacks = callbacks
        self.checkpoint = checkpoint
        self.saved = checkpoint.state if checkpoint is not None else None
        self.completed = False
        if checkpoint is not None and (checkpoint.sink is not None or checkpoint.state is not None) and (
            checkpoint.sink is None or not checkpoint.idempotency_key_prefix
        ):
            raise LLMConfigError("Checkpointing requires a sink and stable turn key")
        if self.saved is not None:
            if not self.saved.get("resumable"):
                raise RuntimeError("Checkpoint content was suppressed and cannot be resumed")
            if self.saved.get("phase") == "final":
                self.completed = True
                self.final_answer = self.saved["answer"]
                return

        _last_completion_profile.set(None)
        self.profile = _resolve_profile(model.profile, model.model)
        self.trace = model.trace
        self.raw_tools = toolset.definitions
        if callbacks.final_feedback is not None and (
            callbacks.final_text_sink is not None
            or not self.raw_tools
            or not self.profile.capabilities.tools
            or limits.max_rounds is None
            or limits.max_rounds < 1
        ):
            raise LLMConfigError("Host final feedback requires a bounded non-streaming tool loop without entry dispatch")
        self.tool_loop_enabled = bool(self.raw_tools and self.profile.capabilities.tools)
        if not self.tool_loop_enabled:
            return

        self.messages = _build_messages(
            prompt.user_text,
            group_context=prompt.group_context,
            memory_context=prompt.memory_context,
            current_user=prompt.current_user,
            tool_context=prompt.tool_context,
            system_prompt=prompt.system_prompt,
            input_images=prompt.input_images,
            prior=prompt.prior,
        )
        self.base_message_count = len(self.messages)
        if self.saved is not None:
            self.messages.extend(self.saved["messages"])
        if self.trace is not None:
            _configure_trace(self.trace, self.profile)
            self.trace.messages.append({"role": "user", "content": prompt.user_text})
            if self.saved is not None:
                self.trace.messages.extend(deepcopy(self.saved["messages"]))
        self.tools = enabled_tool_definitions(self.raw_tools)
        self.catalog = toolset.catalog or ToolCatalog(self.tools)
        self.tool_chars = max(0, 4 * _context_limits(self.profile)[0])
        self.unknown_stop_reason = "之前的工具执行结果未知；已停止后续工具调用。"
        self.retractions = 0
        self.outage_since: float | None = None
        self.outage_failures = 0
        self.outage_announced = False
        self.last_word, self.quiet_limit = time.monotonic(), _FIRST_WORD_SECONDS
        self.remind_at = self.last_word + self.quiet_limit
        self.state = _restore_tool_loop_state(self.saved, tool_choice)
        if self.saved is None and not self.tools:
            self.state.next_tool_choice = "none"

    async def publish_transcript(self, items: list[ChatMessage]) -> None:
        if self.callbacks.transcript_sink is not None:
            # Without the system prompt; a later system message is the host stopping the loop.
            start = 1 if items and items[0].get("role") == "system" else 0
            self.callbacks.transcript_sink(deepcopy(items[start:]))

    async def save(self, phase: str, index: int = 0) -> None:
        if self.checkpoint is None or self.checkpoint.sink is None:
            return
        await self.checkpoint.sink(
            _tool_loop_checkpoint_snapshot(
                self.state, self.messages, self.base_message_count, phase, index
            )
        )

    async def save_final(self, answer: str) -> None:
        if self.checkpoint is not None and self.checkpoint.sink is not None:
            await self.checkpoint.sink(_final_tool_loop_checkpoint_snapshot(answer))

    async def emit(self, kind: LoopEventKind, **fields: Any) -> None:
        await _emit_loop_event(
            self.callbacks.event_sink, AgentLoopEvent(kind=kind, **fields)
        )

    async def _request_tool_loop_model(self) -> tuple[Any, list[Any], str] | None:
        if self.state.phase != "model":
            self.state.tool_round += 1
            await _append_pending_feedback(
                self.messages, self.trace, self.callbacks.feedback_provider
            )
        request = _completion_kwargs(self.messages, self.profile, self.tool_chars)
        offered = self.tools
        limit, _ = _context_limits(_actual_profile(self.profile))
        estimated = _request_tokens(request, self.tools)
        used = estimated + self.state.prompt_overhead
        near_context_limit = 10 * used >= 9 * limit
        round_limit = self.limits.foreground and self.state.tool_round == self.limits.max_rounds
        if not self.state.closing and (near_context_limit or round_limit):
            if near_context_limit and not self.limits.foreground:
                self.state.stop_reason = '模型上下文即将达到限制。'
                return None
            self.state.closing = True
            warning = {"role": "system", "content": _WRAP_UP}
            self.messages.append(warning)
            request["messages"].append(warning)
            if self.trace is not None:
                self.trace.messages.append(dict(warning))
        if self.state.closing:
            offered = [
                tool for tool in self.tools
                if tool["function"]["name"] in _CLOSING_TOOLS
            ]
            estimated = _request_tokens(request, offered)
            if not offered or estimated + self.state.prompt_overhead > limit:
                self.state.stop_reason = '前台已到收尾边界。'
                return None
        if self.state.phase != "model":
            await self.save("model")
        await self.publish_transcript(self.messages)
        completion = await self._complete_unless_interrupted(request, offered)
        if completion is None:
            # The same round again, with the new messages added.
            self.state.tool_round -= 1
            self.state.phase = "between"
            return await self._request_tool_loop_model()
        response, emitted = completion
        usage = _model_dump(getattr(response, "usage", None))
        actual = _safe_usage_int(usage.get("prompt_tokens") or usage.get("input_tokens"))
        if actual:
            self.state.prompt_overhead = max(0, actual - estimated)
        if self.trace is not None:
            _configure_trace(self.trace, _actual_profile(self.profile))
            self.trace.add_usage(response)
        message = response.choices[0].message
        tool_calls = list(getattr(message, "tool_calls", None) or [])
        return message, tool_calls, emitted

    async def _complete_unless_interrupted(
        self, request: dict[str, Any], offered: list[dict[str, Any]],
    ) -> tuple[Any, str] | None:
        """One model call, or None when a new message stopped it before it said anything."""
        interrupt = self.callbacks.interrupt or TurnInterrupt()
        started = time.monotonic()
        call = asyncio.timeout(None)
        try:
            async with call:
                if not self.state.closing and self.retractions < _MAX_RETRACTIONS:
                    interrupt.open(call)
                try:
                    completion = await self._complete(
                        interrupt,
                        **request,
                        tools=offered,
                        tool_choice="auto" if self.state.closing else self.state.next_tool_choice,
                    )
                finally:
                    interrupt.close()
        except TimeoutError:
            if not call.expired():
                raise
            self.retractions += 1
            _logger.info("Stopped a silent model call after %.1fs for new messages (%d in a row).",
                         time.monotonic() - started, self.retractions)
            return None
        self.retractions = 0
        return completion

    async def _complete(self, interrupt: TurnInterrupt, **request: Any) -> tuple[Any, str]:
        """One model call, made again while the provider is briefly down and nothing was said."""
        sink = self.callbacks.final_text_sink
        spoke = False

        class Speech:
            # The sink still decides how much of the text may go out.
            ready_prefix = staticmethod(getattr(type(sink), "ready_prefix", ready_stream_prefix))

            async def __call__(self, text: str) -> None:
                nonlocal spoke
                spoke = True
                interrupt.close()
                assert sink is not None
                await sink(text)

        while True:
            try:
                completion = await _completion_with_optional_stream(
                    Speech() if sink is not None else None, self.profile, trace=self.trace, **request,
                )
            except LLMError as error:
                if spoke or not await self._wait_out_outage(error):
                    raise
            else:
                self.outage_since = None
                return completion

    async def _wait_out_outage(self, error: LLMError) -> bool:
        """Pause before the next try, or say no when there should be none.

        A rate limit is only waited out for the time the provider itself named.
        A new message ends the pause like it ends a silent call: the round is asked again at
        once with that message, and the wait so far still counts.
        """
        named = error.retry_after if isinstance(error, LLMRateLimitError) else None
        if named is None and not is_outage(error):
            return False
        now = time.monotonic()
        if self.outage_since is None:
            self.outage_since, self.outage_failures = now, 0
        pause = max(_OUTAGE_PAUSES[min(self.outage_failures, len(_OUTAGE_PAUSES) - 1)], named or 0)
        waited = now - self.outage_since + pause
        deadline = self.limits.deadline
        if waited > _OUTAGE_WAIT_SECONDS or (
                deadline is not None and now + pause + _OUTAGE_TURN_MARGIN_SECONDS > deadline):
            return False
        self.outage_failures += 1
        if waited >= _OUTAGE_NOTICE_SECONDS and not self.outage_announced and self.callbacks.outage_notice is not None:
            await self.callbacks.outage_notice()
            self.outage_announced = True
        _logger.info("Model %s is unavailable; try %d in %.0fs.", self.profile.name, self.outage_failures + 1, pause)
        await asyncio.sleep(pause)
        return True

    async def _handle_tool_loop_model_reply(
        self,
        message: Any,
        tool_calls: list[Any],
        emitted: str,
    ) -> ToolLoopReply:
        if tool_calls and self.callbacks.tool_batch_sink is not None and self.state.phase not in {"batch", "inflight"}:
            self.callbacks.tool_batch_sink(
                tuple(str(getattr(getattr(call, "function", None), "name", "")) for call in tool_calls)
            )
        if not tool_calls:
            content = (message.content or "").strip()
            feedback = (
                self.callbacks.final_feedback(content)
                if self.callbacks.final_feedback is not None
                else None
            )
            if feedback and (
                self.limits.max_rounds is None
                or self.state.tool_round < self.limits.max_rounds
            ):
                candidate = _assistant_final_message(message)
                self.messages.extend([
                    candidate,
                    {
                        "role": "user",
                        "content": "[宿主报告校验未通过，请依据证据修正，不要重新执行有副作用的操作]\n"
                            + quote_evidence(feedback, "validation_feedback"),
                    },
                ])
                if self.trace is not None:
                    self.trace.messages.append(candidate)
                await self.publish_transcript(self.messages)
                self.state.next_tool_choice = "auto"
                self.state.phase = "between"
                await self.save(self.state.phase)
                return "continue", None
            # With no round left to answer them, new messages stay queued for their own turn.
            raced_feedback = (
                await _drain_feedback(self.callbacks.feedback_provider)
                if not emitted and (
                    self.limits.max_rounds is None
                    or self.state.tool_round < self.limits.max_rounds
                ) else []
            )
            if raced_feedback:
                # Nobody saw this answer. Left in the transcript it reads as already said,
                # and the model would answer only what came after it.
                _logger.info("Discarded an unsent answer (%d chars): new messages arrived first.", len(content))
                feedback_message = _feedback_message(raced_feedback)
                self.messages.append(feedback_message)
                if self.trace is not None:
                    self.trace.messages.append(dict(feedback_message))
                self.state.next_tool_choice = "auto"
                self.state.phase = "between"
                await self.save(self.state.phase)
                return "continue", None
            if self.trace is not None:
                self.trace.messages.append(_assistant_final_message(message))
            await self.publish_transcript(
                [*self.messages, _assistant_final_message(message)]
            )
            if self.callbacks.final_stream_state is not None:
                self.callbacks.final_stream_state.sent_prefix = emitted
                self.callbacks.final_stream_state.streamed_calls += int(bool(emitted))
            await self.save_final(content)
            return "final", content

        if self.state.phase not in {"batch", "inflight"}:
            assistant_message = _assistant_tool_message(message)
            self.messages.append(assistant_message)
            await self.publish_transcript(self.messages)
            if self.trace is not None:
                self.trace.messages.append(dict(assistant_message))
            model_note = str(assistant_message.get("content") or "").strip()
            if model_note:
                self.state.loop_sequence += 1
                await self.emit(
                    "model_note", sequence=self.state.loop_sequence, note=model_note
                )
            self.state.next_index = 0
            self.state.batch_images = False
            self.state.budget_exhausted = False
            await self.save("batch", 0)
        return "tools", None

    async def _prepare_tool_loop_call(
        self,
        index: int,
        call: Any,
    ) -> tuple[str, str, dict[str, Any], ToolPolicy | None, str, dict[str, Any], int, bool] | None:
        if index < self.state.next_index:
            return None
        function = getattr(call, "function", None)
        name = getattr(function, "name", "")
        call_id = str(getattr(call, "id", "") or "")
        arguments, parse_error = _parse_tool_arguments_checked(
            getattr(function, "arguments", "")
        )
        policy = self.catalog.policy(name) if self.catalog.contains(name) else None
        fingerprint = _tool_call_fingerprint(name, arguments)
        event_fields = _policy_event_fields(
            policy,
            call_id=call_id,
            fingerprint=fingerprint,
        ) if policy is not None else {}
        resumed_inflight = self.state.phase == "inflight" and index == self.state.next_index
        if not resumed_inflight:
            self.state.loop_sequence += 1
            self.state.total_tool_calls += 1
        tool_sequence = self.state.loop_sequence
        is_handoff = policy is not None and policy.execution_mode in {"durable-eligible", "durable-required"} and (
            policy.execution_mode == "durable-required" or arguments.get("background") is True
        )
        if resumed_inflight and not (
            (policy is not None and not is_handoff and policy.idempotency in {"pure", "idempotent"})
            or (
                self.checkpoint is not None
                and name in self.checkpoint.replay_safe_tools
            )
        ):
            self.messages.append({"role": "tool", "tool_call_id": call_id, "content": UNKNOWN_RESULT})
            self.state.tool_context_chars += len(UNKNOWN_RESULT)
            if self.trace is not None:
                self.trace.messages.append(dict(self.messages[-1]))
            await self.emit(
                "tool_finished",
                sequence=tool_sequence,
                tool_name=name,
                result=UNKNOWN_RESULT,
                state="outcome-unknown",
                **event_fields,
            )
            self.state.budget_exhausted = True
            self.state.stop_reason = self.unknown_stop_reason
            self.state.phase = "batch"
            await self.save(self.state.phase, index + 1)
            await self.publish_transcript(self.messages)
            return None
        validation = self.catalog.validate(name, arguments, parse_error=parse_error)
        if self.state.stop_reason == self.unknown_stop_reason:
            validation_error = "之前的工具结果未知，已停止后续调用。"
        elif self.state.total_tool_calls > (
            self.limits.max_total_calls or settings.tool_max_total_calls
        ):
            validation_error = "本回合工具调用总数已达到系统预算。"
            self.state.budget_exhausted = True
            self.state.stop_reason = validation_error
        elif self.state.closing and name not in _CLOSING_TOOLS:
            validation_error = '前台收尾时只能用 say、send_file、send_image 和 agent。'
        elif not validation.ok:
            validation_error = validation.message
        elif not resumed_inflight and _is_repeated_tool_call(
            fingerprint,
            policy,
            self.state.fingerprint_history,
            self.state.fingerprint_counts,
        ):
            # Refuse only this call; the turn goes on and the total-call budget still bounds loops.
            validation_error = (
                "检测到重复或循环工具调用，这次没有执行。页面或状态可能已经变了："
                "换一种写法或做法继续；做不下去就照实说明卡在哪。"
            )
        else:
            validation_error = ""
        if validation_error:
            rejected_result = UNKNOWN_RESULT if resumed_inflight else json.dumps(
                {"ok": False, "error": validation_error},
                ensure_ascii=False,
            )
            if resumed_inflight:
                self.state.tool_context_chars += len(rejected_result)
                self.state.budget_exhausted = True
                self.state.stop_reason = self.unknown_stop_reason
            await self.emit(
                "tool_finished" if resumed_inflight else "tool_rejected",
                sequence=tool_sequence,
                tool_name=name,
                arguments=arguments,
                result=rejected_result,
                state="outcome-unknown" if resumed_inflight else "rejected",
                **event_fields,
            )
            self.messages.append({
                "role": "tool",
                "tool_call_id": getattr(call, "id", ""),
                "content": rejected_result,
            })
            if self.trace is not None:
                self.trace.messages.append(dict(self.messages[-1]))
            self.state.phase = "batch"
            await self.save(self.state.phase, index + 1)
            await self.publish_transcript(self.messages)
            return None
        if not resumed_inflight:
            self.state.fingerprint_history.append(fingerprint)
            self.state.fingerprint_counts[fingerprint] = (
                self.state.fingerprint_counts.get(fingerprint, 0) + 1
            )
        return (
            call_id,
            name,
            arguments,
            policy,
            fingerprint,
            event_fields,
            tool_sequence,
            is_handoff,
        )

    async def _execute_tool_loop_call(
        self,
        index: int,
        call: Any,
        tool_images: list[Any],
        drawing: asyncio.Task[str | ToolImage] | None,
    ) -> None:
        prepared = await self._prepare_tool_loop_call(index, call)
        if prepared is None:
            return
        call_id, name, arguments, policy, fingerprint, event_fields, tool_sequence, is_handoff = prepared
        await self.save("inflight", index)
        await self.emit(
            "tool_started",
            sequence=tool_sequence,
            tool_name=name,
            arguments=arguments,
            state="started",
            **event_fields,
        )
        started_at = time.monotonic()
        completion_state = ""
        invocation = active_tool_call_id.set(call_id)
        idempotency_key_prefix = (
            self.checkpoint.idempotency_key_prefix
            if self.checkpoint is not None
            else ""
        )
        step_token = active_tool_step.set(
            (idempotency_key_prefix, tool_sequence) if idempotency_key_prefix else None
        )
        try:
            if is_handoff:
                if self.callbacks.handoff_tool is None:
                    tool_result = json.dumps(
                        {"ok": False, "error": "持久任务执行器暂时不可用。"},
                        ensure_ascii=False,
                    )
                    completion_state = "failed"
                else:
                    tool_result = await asyncio.wait_for(
                        self.callbacks.handoff_tool(name, arguments, fingerprint),
                        timeout=min(policy.timeout_seconds, _HANDOFF_TOOL_TIMEOUT_CAP_SECONDS),
                    )
                    completion_state = (
                        "handed-off"
                        if _tool_result_succeeded(tool_result)
                        else "failed"
                    )
            else:
                tool_result = await asyncio.wait_for(
                    self.toolset.execute(name, arguments) if drawing is None else drawing,
                    timeout=policy.timeout_seconds,
                )
        except TimeoutError:
            if is_handoff or policy.idempotency != "pure":
                tool_result = UNKNOWN_RESULT
                completion_state = "outcome-unknown"
                self.state.budget_exhausted = True
                self.state.stop_reason = self.unknown_stop_reason
            else:
                tool_result = json.dumps(
                    {"ok": False, "error": "工具读取超时，已停止等待。"},
                    ensure_ascii=False,
                )
                completion_state = "timed-out"
            compensation_result = await _run_tool_compensation(
                self.callbacks.compensate_tool,
                policy,
                name,
                arguments,
                "timeout",
            )
            if compensation_result is not None:
                self.state.loop_sequence += 1
                await self.emit(
                    "tool_compensated",
                    sequence=self.state.loop_sequence,
                    tool_name=name,
                    arguments=arguments,
                    result=compensation_result,
                    state="compensated",
                    **event_fields,
                )
        except asyncio.CancelledError:
            cancelled_result = json.dumps(
                {"ok": False, "error": "任务已由用户或系统取消。"},
                ensure_ascii=False,
            )
            await self.emit(
                "tool_finished",
                sequence=tool_sequence,
                tool_name=name,
                result=cancelled_result,
                state="cancelled",
                duration_ms=max(int((time.monotonic() - started_at) * 1000), 0),
                **event_fields,
            )
            compensation_result = await _run_tool_compensation(
                self.callbacks.compensate_tool,
                policy,
                name,
                arguments,
                "cancelled",
            )
            if compensation_result is not None:
                self.state.loop_sequence += 1
                await self.emit(
                    "tool_compensated",
                    sequence=self.state.loop_sequence,
                    tool_name=name,
                    arguments=arguments,
                    result=compensation_result,
                    state="compensated",
                    **event_fields,
                )
            raise
        except ModelBudgetExceeded:
            raise
        except Exception:
            _logger.exception("Tool %s failed", name)
            tool_result = json.dumps(
                {"ok": False, "error": "工具执行时发生内部错误。"},
                ensure_ascii=False,
            )
            completion_state = "failed"
        finally:
            active_tool_step.reset(step_token)
            active_tool_call_id.reset(invocation)
        await self._finish_tool_loop_result(
            index,
            name,
            call_id,
            fingerprint,
            event_fields,
            tool_sequence,
            tool_result,
            completion_state,
            started_at,
            tool_images,
        )

    async def _finish_tool_loop_result(
        self,
        index: int,
        name: str,
        call_id: str,
        fingerprint: str,
        event_fields: dict[str, Any],
        tool_sequence: int,
        tool_result: str | ToolImage,
        completion_state: str,
        started_at: float,
        tool_images: list[Any],
    ) -> None:
        if name in _SEEN_IN_CHAT and _tool_result_succeeded(tool_result):
            self.last_word, self.quiet_limit = time.monotonic(), _NEXT_WORD_SECONDS
            self.remind_at = self.last_word + self.quiet_limit
        # A failed local file read cannot have sent a message. Permit its
        # next attempt; successful/uncertain deliveries still cannot replay.
        if name in {"send_file_from_sandbox", "send_file", "send_image"}:
            result = _result_fields(tool_result)
            if result.get("retryable") is True and result.get("message_accepted") is False:
                self.state.fingerprint_history.pop()
                self.state.fingerprint_counts[fingerprint] -= 1
        remaining_context = max(self.tool_chars - self.state.tool_context_chars, 0)
        if isinstance(tool_result, ToolImage):
            tool_images.extend(tool_result.parts())
            self.state.batch_images = True
        tool_result = _bounded_tool_result(
            tool_result,
            min(settings.tool_max_result_chars, remaining_context),
        )
        self.state.tool_context_chars += len(tool_result)
        self.messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": tool_result,
        })
        if self.trace is not None:
            self.trace.messages.append(dict(self.messages[-1]))
        await self.emit(
            "tool_finished",
            sequence=tool_sequence,
            tool_name=name,
            result=tool_result,
            state=completion_state or _tool_completion_state(name, tool_result),
            duration_ms=max(int((time.monotonic() - started_at) * 1000), 0),
            **event_fields,
        )
        if self.state.tool_context_chars >= self.tool_chars:
            self.state.budget_exhausted = True
        self.state.phase = "batch"
        await self.save(self.state.phase, index + 1)
        await self.publish_transcript(self.messages)

    async def _execute_tool_loop_batch(self, tool_calls: list[Any], tool_images: list[Any]) -> None:
        """Run one round's calls in order. Its pictures are started together and collected in turn."""
        slots = asyncio.Semaphore(_DRAWN_TOGETHER)

        async def draw(arguments: dict[str, Any]) -> str | ToolImage:
            async with slots:
                return await self.toolset.execute("generate_image", arguments)

        pictures: dict[int, dict[str, Any]] = {}
        for index, call in enumerate(tool_calls):
            if index >= self.state.next_index and call.function.name == "generate_image":
                arguments, parse_error = _parse_tool_arguments_checked(call.function.arguments)
                if self.catalog.validate("generate_image", arguments, parse_error=parse_error).ok:
                    pictures[index] = arguments
        drawings = {
            index: asyncio.create_task(draw(arguments))  # noqa: TID251  # cancelled and awaited below
            for index, arguments in pictures.items() if len(pictures) > 1
        }
        try:
            for index, call in enumerate(tool_calls):
                await self._execute_tool_loop_call(index, call, tool_images, drawings.get(index))
        finally:
            for drawing in drawings.values():
                drawing.cancel()
            await asyncio.gather(*drawings.values(), return_exceptions=True)

    async def _finish_tool_loop_batch(
        self,
        tool_calls: list[Any],
        max_calls: int,
        tool_images: list[Any],
        lost_batch_images: bool,
    ) -> bool:
        for index, call in enumerate(tool_calls[max_calls:], start=max_calls):
            if index < self.state.next_index:
                continue
            function = getattr(call, "function", None)
            name = getattr(function, "name", "")
            arguments, _parse_error = _parse_tool_arguments_checked(
                getattr(function, "arguments", "")
            )
            self.state.total_tool_calls += 1
            rejection = (
                "之前的工具结果未知，已停止后续调用。" if self.state.stop_reason == self.unknown_stop_reason
                else "本回合工具调用总数已达到系统预算。"
                if self.state.total_tool_calls > (self.limits.max_total_calls or settings.tool_max_total_calls)
                else f"一轮最多执行 {max_calls} 个工具调用，这个没有执行；需要的话挑最要紧的下一轮再调。"
            )
            if self.state.total_tool_calls > (self.limits.max_total_calls or settings.tool_max_total_calls):
                self.state.budget_exhausted = True
                if self.state.stop_reason != self.unknown_stop_reason:
                    self.state.stop_reason = rejection
            rejected_result = json.dumps(
                {"ok": False, "error": rejection},
                ensure_ascii=False,
            )
            self.state.loop_sequence += 1
            await self.emit(
                "tool_rejected",
                sequence=self.state.loop_sequence,
                tool_name=name,
                arguments=arguments,
                result=rejected_result,
                state="rejected",
            )
            self.messages.append({
                "role": "tool",
                "tool_call_id": getattr(call, "id", ""),
                "content": rejected_result,
            })
            if self.trace is not None:
                self.trace.messages.append(dict(self.messages[-1]))
            self.state.phase = "batch"
            await self.save(self.state.phase, index + 1)
        now = time.monotonic()
        if (self.limits.foreground and not self.state.closing and not self.state.budget_exhausted
                and now >= self.remind_at
                and self.state.tool_context_chars + len(_QUIET_REMINDER) < self.tool_chars):
            # Mark the host decision, not the tool's text: escaping/truncation happens when building the request.
            self.messages[-1]["quiet_notice"] = max(1, int(now - self.last_word))
            if self.trace is not None:
                self.trace.messages[-1]["quiet_notice"] = self.messages[-1]["quiet_notice"]
            self.remind_at = now + self.quiet_limit
            self.state.tool_context_chars += len(_QUIET_REMINDER)
        if lost_batch_images:
            self.messages.append({"role": "user", "content": "[恢复时部分图片未保存，无法查看原图片。]"})
        if tool_images:
            self.messages.append({"role": "user", "content": tool_images})
        await self.publish_transcript(self.messages)
        if self.callbacks.after_tool_round is not None:
            self.callbacks.after_tool_round()
        if self.state.closing or self.state.budget_exhausted:
            if self.state.closing and not self.state.budget_exhausted:
                self.state.stop_reason = '前台收尾工具机会已使用。'
            if self.state.tool_context_chars >= self.tool_chars and self.state.stop_reason != self.unknown_stop_reason:
                self.state.stop_reason = "工具结果累计内容已达到系统预算。"
            self.state.phase = "stop"
            await self.save(self.state.phase)
            return True
        return False

    async def _finalize_tool_loop(self) -> str:
        if self.state.phase != "stop":
            await self.save("stop")
        stop_message = {
            "role": "system",
            "content": (
                f"{self.state.stop_reason}现在不要再调用工具，"
                "请根据已经成功获得的结果直接回答；如果任务尚未完成，"
                "必须明确说明卡在哪一步以及还缺少什么，不要假装已经完成。"
            ),
        }
        self.messages.append(stop_message)
        if self.trace is not None:
            self.trace.messages.append(dict(stop_message))
        request = _completion_kwargs(self.messages, self.profile, self.tool_chars)
        if _request_tokens(request, []) + self.state.prompt_overhead > _context_limits(_actual_profile(self.profile))[1]:
            answer = (
                '前台上下文已满，无法继续核实或整理结果。请不要把未确认的步骤当作已完成。'
                if self.limits.foreground
                else '上下文已满，无法继续核实或整理结果。请不要把未确认的步骤当作已完成。'
            )
            final_message = {"role": "assistant", "content": answer}
            await self.publish_transcript([*self.messages, final_message])
            if self.trace is not None:
                self.trace.messages.append(final_message)
            await self.save_final(answer)
            return answer
        response, emitted = await self._complete(TurnInterrupt(), **request)
        if self.trace is not None:
            _configure_trace(self.trace, _actual_profile(self.profile))
            self.trace.add_usage(response)
        content = response.choices[0].message.content
        if content:
            await self.publish_transcript(
                [*self.messages, _assistant_final_message(response.choices[0].message)]
            )
            if self.trace is not None:
                self.trace.messages.append(
                    _assistant_final_message(response.choices[0].message)
                )
            if self.callbacks.final_stream_state is not None:
                self.callbacks.final_stream_state.sent_prefix = emitted
                self.callbacks.final_stream_state.streamed_calls += int(bool(emitted))
            answer = content.strip()
            await self.save_final(answer)
            return answer
        raise RuntimeError("Model did not finish after reaching the tool limit.")

    async def run(self) -> str:
        if self.completed:
            return self.final_answer
        if not self.tool_loop_enabled:
            answer = await complete_text(
                self.prompt.user_text,
                group_context=self.prompt.group_context,
                memory_context=self.prompt.memory_context,
                current_user=self.prompt.current_user,
                profile=self.profile,
                tool_context=self.prompt.tool_context,
                trace=self.trace,
                final_text_sink=self.callbacks.final_text_sink,
                final_stream_state=self.callbacks.final_stream_state,
                system_prompt=self.prompt.system_prompt,
                input_images=self.prompt.input_images,
            )
            await self.publish_transcript([
                {"role": "user", "content": self.prompt.user_text},
                {"role": "assistant", "content": answer},
            ])
            await self.save_final(answer)
            return answer

        while self.state.phase != "stop" and (
            self.state.phase in {"batch", "inflight", "model"}
            or self.limits.max_rounds is None
            or self.state.tool_round < self.limits.max_rounds
        ):
            tool_images: list[Any] = []
            lost_batch_images = self.state.phase in {"batch", "inflight"} and self.state.batch_images
            message = None
            if self.state.phase in {"batch", "inflight"}:
                assistant_message = next(
                    item for item in reversed(self.messages) if item.get("tool_calls")
                )
                tool_calls = [
                    SimpleNamespace(
                        id=call.get("id", ""),
                        function=SimpleNamespace(**call["function"]),
                    )
                    for call in assistant_message["tool_calls"]
                ]
                emitted = ""
            else:
                result = await self._request_tool_loop_model()
                if result is None:
                    break
                message, tool_calls, emitted = result
            reply = await self._handle_tool_loop_model_reply(
                message, tool_calls, emitted
            )
            if reply[0] == "continue":
                continue
            if reply[0] == "final":
                return reply[1]
            max_calls = self.limits.max_calls_per_round or settings.tool_max_calls_per_round
            await self._execute_tool_loop_batch(tool_calls[:max_calls], tool_images)
            if await self._finish_tool_loop_batch(
                tool_calls, max_calls, tool_images, lost_batch_images
            ):
                break
            self.state.next_tool_choice = "auto"
            self.state.phase = "between"
            await self.save(self.state.phase)

        return await self._finalize_tool_loop()


_DEFAULT_MODEL_RUN = ModelRun()
_DEFAULT_TOOL_LOOP_LIMITS = ToolLoopLimits()
_DEFAULT_TOOL_LOOP_CALLBACKS = ToolLoopCallbacks()


async def run_tool_loop(
    prompt: AgentPrompt,
    toolset: ToolSet,
    *,
    model: ModelRun = _DEFAULT_MODEL_RUN,
    tool_choice: ToolChoice = "auto",
    limits: ToolLoopLimits = _DEFAULT_TOOL_LOOP_LIMITS,
    callbacks: ToolLoopCallbacks = _DEFAULT_TOOL_LOOP_CALLBACKS,
    checkpoint: ToolLoopCheckpoint | None = None,
) -> str:
    """Run one loop. Checkpoint sink commits fenced snapshots or raises.

    A stable, unique turn prefix is required for checkpointing. The caller must
    restore the same inputs, tools and budgets, and suppress unsafe turns. Unsafe
    results and images are omitted. In-flight keyed/non-idempotent tools replay
    only with an explicit downstream dedup guarantee in replay_safe_tools
    (e.g. say with the same keyed QQ outbox). The feedback provider must redeliver
    until its consumption is committed with the snapshot. Streaming may already
    have delivered text on crash.
    """
    return await _ToolLoopRun(
        prompt, toolset, model, tool_choice, limits, callbacks, checkpoint
    ).run()


async def _completion_with_optional_stream(
    sink: FinalTextSink | None,
    profile: ModelProfile,
    *,
    trace: AgentTrace | None = None,
    **kwargs: Any,
) -> tuple[Any, str]:
    response, emitted = await _completion_once(sink, profile, trace=trace, **kwargs)
    actual = _actual_profile(profile)
    choice = response.choices[0]
    message = choice.message
    if (
        emitted
        or (message.content or "").strip()
        or getattr(message, "tool_calls", None)
        or getattr(message, "refusal", None)
        or getattr(choice, "finish_reason", None) == "content_filter"
        or not (
            _model_dump(message).get("reasoning_content")
            or getattr(choice, "finish_reason", None) in {"length", "max_tokens"}
        )
    ):
        return response, emitted

    _record_empty_completion(trace, actual, response)
    recovery = dict(kwargs)
    recovery["messages"] = [
        *kwargs["messages"],
        {
            "role": "system",
            "content": (
                "上次生成没有产出可发送的正文。现在只给出简洁的最终回答，"
                "使用已有上下文和工具结果，不再调用工具或重复已经完成的动作。"
                "信息不足或问题尚无定论时如实说明，不要编造结果或证明。"
            ),
        },
    ]
    if recovery.get("tools"):
        recovery["tool_choice"] = "none"
    recovery.pop("stream", None)
    recovery.pop("stream_options", None)
    token_field = (
        "max_completion_tokens"
        if "max_completion_tokens" in recovery
        else "max_tokens"
    )
    recovery[token_field] = min(
        int(recovery.get(token_field) or actual.max_output_tokens or 4096), 4096
    )
    retry_profile = replace(actual, thinking="disabled")

    # Buffer the repair until a usable final answer exists; never replay tool execution.
    repaired, _ = await asyncio.wait_for(
        _completion_once(None, retry_profile, trace=trace, **recovery),
        timeout=_FINAL_ANSWER_REPAIR_TIMEOUT_SECONDS,
    )
    repaired_choice = repaired.choices[0]
    repaired_message = repaired_choice.message
    if (
        (repaired_message.content or "").strip()
        and not getattr(repaired_message, "tool_calls", None)
    ):
        return repaired, ""
    if (
        getattr(repaired_message, "refusal", None)
        or getattr(repaired_choice, "finish_reason", None) == "content_filter"
    ):
        if trace is not None:
            trace.add_usage(repaired)
        raise LLMEmptyResponseError("Model declined the final-answer repair")
    _record_empty_completion(trace, retry_profile, repaired)
    raise LLMEmptyResponseError("Model returned no final answer after bounded recovery")


def _record_empty_completion(
    trace: AgentTrace | None,
    profile: ModelProfile,
    response: Any,
) -> None:
    choice = response.choices[0]
    finish_reason = getattr(choice, "finish_reason", None)
    reason_code = (
        "reasoning_budget_exhausted"
        if finish_reason in {"length", "max_tokens"}
        else "empty_response"
    )
    reason = (
        "思考达到输出上限，未生成正文"
        if reason_code == "reasoning_budget_exhausted"
        else "未生成可发送正文"
    )
    logging.getLogger(__name__).warning(
        "Model final answer missing: profile=%s finish_reason=%s; bounded recovery",
        profile.name,
        finish_reason,
    )
    if trace is None:
        return
    _configure_trace(trace, profile)
    trace.add_usage(response)
    if (
        trace.model_routing
        and trace.model_routing[-1].get("actual_profile") == profile.name
    ):
        route = trace.model_routing[-1]
        route.update(
            actual_profile="", actual_model="", reason_code=reason_code,
            reason=reason, fallback=False,
        )
        for outcome in reversed(route.get("outcomes", [])):
            if outcome.get("profile") == profile.name:
                outcome.update(status="failed", reason_code=reason_code, reason=reason)
                break


async def _completion_once(
    sink: FinalTextSink | None,
    profile: ModelProfile,
    **kwargs: Any,
) -> tuple[Any, str]:
    if (
        sink is None
        or not settings.stream_enabled
        or not profile.capabilities.streaming
    ):
        return await _invoke_completion(profile, **kwargs), ""
    return await _create_streaming_completion(sink, profile, **kwargs)


async def _create_streaming_completion(
    sink: FinalTextSink,
    profile: ModelProfile | None = None,
    **kwargs: Any,
) -> tuple[Any, str]:
    if profile is None:
        profile = _resolve_profile(model=str(kwargs.get("model") or ""))
    stream = await _invoke_completion(
        profile,
        **kwargs,
        stream=True,
        stream_options={"include_usage": True},
    )
    content = ""
    reasoning = ""
    emitted_length = 0
    finish_reason: str | None = None
    usage: Any = None
    calls: dict[int, dict[str, str]] = {}
    # agy sends replay metadata once, on the candidate's terminal chunk.
    extra_content: Any = None
    call_extras: dict[int, Any] = {}
    try:
        async for chunk in stream:
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage
            choices = list(getattr(chunk, "choices", None) or [])
            if not choices:
                continue
            choice = choices[0]
            finish_reason = getattr(choice, "finish_reason", None) or finish_reason
            delta = getattr(choice, "delta", None)
            if delta is None:
                continue
            piece = getattr(delta, "content", None)
            if isinstance(piece, str):
                content += piece
            dumped_delta = _model_dump(delta)
            reasoning_piece = dumped_delta.get("reasoning_content")
            if isinstance(reasoning_piece, str):
                reasoning += reasoning_piece
            if dumped_delta.get("extra_content") is not None:
                extra_content = dumped_delta["extra_content"]
            for raw_call in list(getattr(delta, "tool_calls", None) or []):
                index = int(getattr(raw_call, "index", 0) or 0)
                call_extra = _model_dump(raw_call).get("extra_content")
                if call_extra is not None:
                    call_extras[index] = call_extra
                current = calls.setdefault(
                    index,
                    {"id": "", "type": "function", "name": "", "arguments": ""},
                )
                raw_id = getattr(raw_call, "id", None)
                if isinstance(raw_id, str):
                    current["id"] += raw_id
                raw_type = getattr(raw_call, "type", None)
                if isinstance(raw_type, str):
                    current["type"] = raw_type
                function = getattr(raw_call, "function", None)
                if function is not None:
                    name = getattr(function, "name", None)
                    arguments = getattr(function, "arguments", None)
                    if isinstance(name, str):
                        current["name"] += name
                    if isinstance(arguments, str):
                        current["arguments"] += arguments
            safe, _held = getattr(type(sink), "ready_prefix", ready_stream_prefix)(content)
            if len(safe) > emitted_length:
                await sink(safe[emitted_length:])
                emitted_length = len(safe)
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            result = close()
            if hasattr(result, "__await__"):
                await result
    tool_calls = [
        SimpleNamespace(
            id=value["id"],
            type=value["type"],
            function=SimpleNamespace(
                name=value["name"],
                # Some providers omit argument deltas for parameterless tools.
                arguments=value["arguments"] or "{}",
            ),
            **({"extra_content": call_extras[index]} if index in call_extras else {}),
        )
        for index, value in sorted(calls.items())
    ]
    message = SimpleNamespace(
        role="assistant",
        content=content,
        tool_calls=tool_calls,
        reasoning_content=reasoning or None,
        extra_content=extra_content,
    )
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        usage=usage,
    )
    return response, content[:emitted_length]


def ready_stream_prefix(text: str) -> tuple[str, str]:
    """Return only the prefix whose paragraph boundaries cannot still change."""
    boundary = text.rfind("\n\n")
    if boundary < 0:
        return "", text
    safe = text[: boundary + 2]
    first_paragraph = safe.split("\n\n", 1)[0].strip()
    if re.fullmatch(r"\[(?:silence|沉默|静默)(?:[:：][^\]]+)?\]", first_paragraph):
        return "", text
    fence_count = sum(
        1 for line in safe.splitlines() if line.lstrip().startswith("```")
    )
    if fence_count % 2:
        return "", text
    return safe, text[len(safe) :]


def _bounded_tool_result(tool_result: object, max_chars: int) -> str:
    text = str(tool_result)
    if max_chars <= 0:
        return json.dumps(
            {"ok": False, "error": "工具结果上下文预算已用完。"},
            ensure_ascii=False,
        )
    if len(text) <= max_chars:
        return text
    return truncate_head_tail(text, max_chars)


def _assistant_final_message(message: Any) -> ChatMessage:
    payload: ChatMessage = {
        "role": "assistant",
        "content": getattr(message, "content", None) or "",
    }
    _copy_replay_fields(_model_dump(message), payload)
    return payload


async def _emit_loop_event(
    event_sink: LoopEventSink | None,
    event: AgentLoopEvent,
) -> None:
    if event_sink is None:
        return
    try:
        await event_sink(event)
    except Exception as exc:  # noqa: BLE001  # the optional journal sink must not break the active turn
        _logger.warning("Turn journal event sink failed: %s", exc)


async def _append_pending_feedback(
    messages: list[ChatMessage],
    trace: AgentTrace | None,
    provider: FeedbackProvider | None,
) -> None:
    notes = await _drain_feedback(provider)
    if not notes:
        return
    message = _feedback_message(notes)
    messages.append(message)
    if trace is not None:
        trace.messages.append(dict(message))


async def _drain_feedback(
    provider: FeedbackProvider | None,
) -> list[str]:
    if provider is None:
        return []
    try:
        notes = await provider()
    except Exception as exc:  # noqa: BLE001  # report the optional feedback failure and continue the turn
        _logger.warning("Turn feedback provider failed: %s", exc)
        return []
    return [str(note).strip()[:4000] for note in notes if str(note).strip()]


def _feedback_message(notes: list[str]) -> ChatMessage:
    if any(note.startswith("[新消息]") for note in notes):
        return {
            "role": "user",
            "content": "\n\n".join(notes),
        }
    return {
        "role": "user",
        "content": "[feedback]: " + " | ".join(notes),
    }


def _tool_completion_state(tool_name: str, result: str) -> str:
    if tool_name.startswith("mcp__"):
        payload = _result_fields(result)
        if payload.get("status") in {"awaiting_approval", "waiting", "ready", "connecting", "dispatched"}:
            return "waiting"
        if payload.get("needs_attention") is True:
            return "outcome-unknown"
    if not _tool_result_succeeded(result):
        return "failed"
    if any(
        label.startswith("send:") or label == "write:memory"
        for label in policy_for_tool(tool_name).side_effects
    ):
        return "committed"
    return "succeeded"


def _result_fields(result: object) -> dict:
    try:
        payload = json.loads(str(result))
    except ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _tool_result_succeeded(result: object) -> bool:
    return _result_fields(result).get('ok') is not False


def _tool_call_fingerprint(name: str, arguments: dict[str, Any]) -> str:
    encoded = json.dumps(
        {"name": name, "arguments": arguments},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def _policy_event_fields(
    policy: ToolPolicy,
    *,
    call_id: str,
    fingerprint: str,
) -> dict[str, Any]:
    return {
        "call_id": call_id,
        "fingerprint": fingerprint,
        "risk": policy.risk,
        "idempotency": policy.idempotency,
        "side_effects": policy.side_effects,
        "execution_mode": policy.execution_mode,
    }


def _is_repeated_tool_call(
    fingerprint: str,
    policy: ToolPolicy,
    history: list[str],
    counts: dict[str, int],
) -> bool:
    count = counts.get(fingerprint, 0)
    if count >= policy.max_identical_calls:
        return True
    if policy.idempotency == "non-idempotent" and count > 0:
        return True
    return (
        len(history) >= 3
        and history[-3] == history[-1]
        and history[-2] == fingerprint
        and history[-1] != fingerprint
    )


async def _run_tool_compensation(
    compensator: ToolCompensator | None,
    policy: ToolPolicy,
    name: str,
    arguments: dict[str, Any],
    reason: str,
) -> str | None:
    if compensator is None or policy.compensation == "none":
        return None
    try:
        return await asyncio.shield(compensator(name, arguments, reason))
    except Exception as exc:  # noqa: BLE001  # return a safe tool result for any compensation failure
        return json.dumps(
            {"ok": False, "error": f"补偿操作失败：{type(exc).__name__}"},
            ensure_ascii=False,
        )


def _safe_usage_int(value: Any) -> int:
    try:
        return max(int(value or 0), 0)
    except (TypeError, ValueError):
        return 0


def _configure_trace(trace: AgentTrace, profile: ModelProfile) -> None:
    trace.provider = profile.provider_identity
    trace.profile = profile.name
    trace.model = profile.model
    route = {
        "provider": profile.provider_identity,
        "profile": profile.name,
        "model": profile.model,
    }
    if not trace.model_routes or trace.model_routes[-1] != route:
        trace.model_routes.append(route)


def _actual_profile(fallback: ModelProfile) -> ModelProfile:
    return _last_completion_profile.get() or fallback


async def list_llm_models(
    profile: ModelProfile | str | None = None,
) -> list[str]:
    selected_profile = _resolve_profile(profile)
    _catalog, gateway = _runtime()
    return await gateway.list_models(selected_profile)


LLMTrace = AgentTrace
