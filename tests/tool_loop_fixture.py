from types import SimpleNamespace as NS

from src.plugins.ai_chat.agent_loop import AgentPrompt, ModelRun, ToolSet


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
    return {'prompt': prompt, 'toolset': toolset, 'model': model, **values}


def tool(name, **schema):
    return {'type': 'function', 'function': {'name': name, 'parameters': {'type': 'object', **schema}}}


def batch(*names, start=0):
    calls = [NS(id=f'call-{i}', function=NS(name=name, arguments='{}')) for i, name in enumerate(names, start)]
    return NS(choices=[NS(message=NS(content='', tool_calls=calls))])


def final(text='done'):
    return NS(choices=[NS(message=NS(content=text, tool_calls=[]))])
