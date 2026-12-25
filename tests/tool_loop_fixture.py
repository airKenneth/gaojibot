from types import SimpleNamespace as NS

from src.plugins.ai_chat.agent_loop import (
    AgentPrompt, ModelRun, ToolLoopCallbacks, ToolLoopCheckpoint, ToolLoopLimits,
    ToolSet,
)


def loop_inputs(**values):
    values = dict(values)
    prompt = AgentPrompt(
        user_text=values.pop('user_text'),
        system_prompt=values.pop('system_prompt'),
        group_context=values.pop('group_context', ()),
        memory_context=values.pop('memory_context', ''),
        current_user=values.pop('current_user', ''),
        tool_context=values.pop('tool_context', ''),
        input_images=values.pop('input_images', ()),
    )
    toolset = ToolSet(
        values.pop('tools'),
        values.pop('execute_tool'),
        values.pop('tool_catalog', None),
    )
    model = ModelRun(
        model=values.pop('model', None),
        profile=values.pop('profile', None),
        trace=values.pop('trace', None),
    )
    limits = ToolLoopLimits(
        max_rounds=values.pop('max_tool_rounds', 3),
        max_calls_per_round=values.pop('max_calls_per_round', None),
        max_total_calls=values.pop('max_total_calls', None),
        foreground_quiet_calls=values.pop('foreground_quiet_calls', 0),
        deadline=values.pop('deadline', None),
    )
    callbacks = ToolLoopCallbacks(
        event_sink=values.pop('event_sink', None),
        feedback_provider=values.pop('feedback_provider', None),
        interrupt=values.pop('interrupt', None),
        final_text_sink=values.pop('final_text_sink', None),
        final_stream_state=values.pop('final_stream_state', None),
        handoff_tool=values.pop('handoff_tool', None),
        compensate_tool=values.pop('compensate_tool', None),
        transcript_sink=values.pop('transcript_sink', None),
        after_tool_round=values.pop('after_tool_round', None),
        tool_batch_sink=values.pop('tool_batch_sink', None),
        final_feedback=values.pop('final_feedback', None),
        outage_notice=values.pop('outage_notice', None),
    )
    checkpoint = ToolLoopCheckpoint(
        state=values.pop('checkpoint_state', None),
        sink=values.pop('checkpoint_sink', None),
        idempotency_key_prefix=values.pop('idempotency_key_prefix', ''),
        replay_safe_tools=values.pop('checkpoint_replay_safe_tools', frozenset()),
    )
    return {
        'prompt': prompt,
        'toolset': toolset,
        'model': model,
        'limits': limits,
        'callbacks': callbacks,
        'checkpoint': checkpoint,
        **values,
    }


def tool(name, **schema):
    return {'type': 'function', 'function': {'name': name, 'parameters': {'type': 'object', **schema}}}


def batch(*names, start=0):
    calls = [NS(id=f'call-{i}', function=NS(name=name, arguments='{}')) for i, name in enumerate(names, start)]
    return NS(choices=[NS(message=NS(content='', tool_calls=calls))])


def final(text='done'):
    return NS(choices=[NS(message=NS(content=text, tool_calls=[]))])
