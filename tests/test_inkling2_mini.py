"""Original Mini template controls and existing structured chat adapters."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from jinja2 import Environment, nodes
from jinja2.ext import Extension
import pytest

from tllama.helpers.thinking import resolve_think, thinking_profile
from tllama.native_api import read_result
from tllama.native_requests import prepare_openai_chat, prepare_ollama_chat
from tllama.schemas.ollama import OllamaChatRequest
from tllama.schemas.openai import ChatCompletionRequest

from test_native_requests import resolved
from test_native_api import collected


TEMPLATE = (Path(__file__).with_name('fixtures') / 'inkling2-mini' / 'chat_template.jinja').read_text()
METADATA = {'arch': 'inkling2_loop', 'template': TEMPLATE}


@pytest.mark.parametrize("endpoint", ["/api/chat", "/api/generate"])
def test_inkling_reasoning_budget_reaches_chat_without_a_worker_override(client, native_reply, endpoint):
    state = native_reply(metadata=METADATA)
    payload = {"model": "m", "stream": False, "think": True}
    if endpoint == "/api/chat":
        payload["messages"] = [{"role": "user", "content": "next"}]
    else:
        payload["prompt"] = "next"
    for opts in ({}, {"reasoning_budget_tokens": 0}, {"reasoning_budget_tokens": -1}):
        response = client.post(endpoint, json={**payload, "options": opts})
        assert response.status_code == 200, response.text
        kind, body = state.worker.calls[-1]
        assert kind == "chat"
        assert {k: body[k] for k in opts} == opts
        assert ("reasoning_budget_tokens" in body) == bool(opts)


class TrainingGeneration(Extension):
    """Native inference ignores training-span tags; keep their original bytes."""
    tags = {'generation'}

    def parse(self, parser):
        token = next(parser.stream)
        return nodes.Scope(parser.parse_statements(['name:endgeneration'], drop_needle=True)).set_lineno(token.lineno)


def rendered_native(body):
    # Model .3 preprocessing here so the app stays compatible with that build.
    # .4 preserves top-level none; both builds read the template kwargs.
    # Exercising this rule catches regressions that boolean-only tests miss.
    kwargs = dict(body.get('chat_template_kwargs', {}))
    if body.get('reasoning_effort') == 'none':
        kwargs.pop('reasoning_effort', None)
    elif body.get('reasoning_effort'):
        kwargs['reasoning_effort'] = body['reasoning_effort']
    env = Environment(extensions=[TrainingGeneration])
    # Match native tojson's Python-style keyword support (plain Jinja lacks it).
    env.filters['tojson'] = lambda value, **kwargs: json.dumps(value, **kwargs)
    env.globals['raise_exception'] = lambda message: (_ for _ in ()).throw(ValueError(message))
    return env.from_string(TEMPLATE).render(messages=body['messages'], tools=body.get('tools', []), **kwargs)


@pytest.mark.parametrize('value,level', [(None, '0.9'), (True, '0.9'), (False, '0'),
    ('none', '0'), ('minimal', '0.1'), ('low', '0.2'), ('medium', '0.7'),
    ('high', '0.9'), ('xhigh', '0.99'), ('max', '0.99')])
@pytest.mark.parametrize('api', ['ollama', 'openai', 'responses'])
def test_original_template_receives_actual_effort_including_disable(resolved, value, level, api):
    messages = [{'role': 'user', 'content': '17 * 23?'}]
    if api == 'ollama':
        request = OllamaChatRequest(model='arbitrary-alias', messages=messages, think=value)
        prepared = prepare_ollama_chat(request, resolved=resolved, metadata_info=METADATA)
    elif api == 'responses':
        from tllama.native_responses import chat_request
        from tllama.schemas.responses import ResponsesRequest

        request = ResponsesRequest(model='arbitrary-alias', input=messages, think=value)
        prepared = prepare_openai_chat(chat_request(request), resolved=resolved, metadata_info=METADATA,
                                       think_override=request.think)
    else:
        effort = 'none' if value is False else 'high' if value is True else value
        request = ChatCompletionRequest(model='another-alias', messages=messages, reasoning_effort=effort)
        prepared = prepare_openai_chat(request, resolved=resolved, metadata_info=METADATA)
    body = prepared.body()
    assert 'Thinking effort level: ' + level + '<|end_message|>' in rendered_native(body)
    assert body['reasoning_format'] == 'deepseek'
    if value is None:
        assert 'chat_template_kwargs' not in body and 'reasoning_effort' not in body
    else:
        assert 'reasoning_effort' not in body
        assert body['chat_template_kwargs']['reasoning_effort']


def test_disable_negative_control_would_revert_to_template_high_default(resolved):
    body = prepare_ollama_chat(OllamaChatRequest(model='m', messages=[{'role':'user','content':'hi'}], think=False),
                               resolved=resolved, metadata_info=METADATA).body()
    assert 'Thinking effort level: 0<' in rendered_native(body)
    body['reasoning_effort'] = body['chat_template_kwargs'].pop('reasoning_effort')
    assert 'Thinking effort level: 0.9<' in rendered_native(body)


def test_exact_template_qualifies_controls_without_model_name_allowlist(caplog):
    assert sha256(TEMPLATE.encode()).hexdigest() == '53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc'
    profile = thinking_profile(METADATA)
    assert profile.default == 'high' and profile.values[0] is False
    assert resolve_think('unsupported', METADATA) == 'high'
    assert 'using model default' in caplog.text
    assert thinking_profile({**METADATA, 'template': TEMPLATE + '\n'}) is None
    assert thinking_profile({'arch':'inkling2_loop', 'template':'{{ Prompt }}'}) is None
    assert resolve_think('custom-effort', {**METADATA, 'template':TEMPLATE+'\n'}) == 'custom-effort'


def test_explicit_template_override_does_not_receive_the_original_template_mapping(resolved):
    resolved = replace(resolved, launch=replace(resolved.launch, template='{{ messages }}'))
    body = prepare_ollama_chat(OllamaChatRequest(model='m', messages=[], think=False),
                               resolved=resolved, metadata_info=METADATA).body()
    assert body['reasoning_effort'] == 'none'
    assert 'reasoning_effort' not in body['chat_template_kwargs']


def test_original_tool_history_renders_sorted_arguments_and_separate_image_block(resolved):
    messages = [
        {'role':'assistant','content':None,'reasoning':'use tool', 'tool_calls':[
            {'id':'call-1','type':'function','function':{'name':'weather','arguments':'{"z":1,"city":"Praha"}'}}]},
        {'role':'tool','tool_call_id':'call-1','content':'sunny'},
        {'role':'user','content':[{'type':'text','text':'describe'},
            {'type':'image_url','image_url':{'url':'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLbtAAAAABJRU5ErkJggg=='}}]}]
    request = ChatCompletionRequest(model='m',messages=messages,reasoning_effort='low',tools=[{
        'type':'function','function':{'name':'weather','parameters':{'type':'object','properties':{'city':{'type':'string'}}}}}])
    body = prepare_openai_chat(request,resolved=resolved,metadata_info=METADATA).body()
    # Native canonicalizes OpenAI JSON strings before rendering its template.
    history = body['messages'][1]['tool_calls'][0]['function']
    history['arguments'] = json.loads(history['arguments'])
    rendered = rendered_native(body)
    assert '<|content_thinking|>use tool<|end_message|>' in rendered
    assert 'weather<|content_invoke_tool_json|>{"name":"weather","args":{"city":"Praha","z":1}}' in rendered
    assert '<|message_tool|>weather<|content_text|>sunny' in rendered
    assert '<|content_text|>describe<|end_message|><|message_user|><|content_image|>' in rendered


@pytest.mark.parametrize('stream', [False, True])
async def test_structured_native_reasoning_and_tools_need_no_inkling_marker_reparser(resolved, stream):
    request = prepare_openai_chat(ChatCompletionRequest(model='m',messages=[]),resolved=resolved,metadata_info=METADATA)
    if stream:
        parts = await collected([
            {'choices':[{'delta':{'reasoning_content':'calculate'},'finish_reason':None}]},
            {'choices':[{'delta':{'content':'answer','tool_calls':[{'index':0,'id':'call-1','type':'function',
                'function':{'name':'weather','arguments':'{"city":'}}]},'finish_reason':None}]},
            {'choices':[{'delta':{'tool_calls':[{'index':0,'function':{'arguments':'"Praha"}'}}]},'finish_reason':None}]},
            {'choices':[{'delta':{},'finish_reason':'tool_calls'}]},
        ], request)
        assert ''.join(p.reasoning for p in parts) == 'calculate'
        assert ''.join(p.content for p in parts) == 'answer'
        result = parts[-1]
    else:
        result = read_result({'choices':[{'message':{'content':'answer','reasoning_content':'calculate',
            'tool_calls':[{'id':'call-1','type':'function','function':{'name':'weather','arguments':'{"city":"Praha"}'}}]},
            'finish_reason':'tool_calls'}]},request)
        assert result.content == 'answer' and result.reasoning == 'calculate'
    assert result.terminal and result.finish_reason == 'tool_calls'
    assert result.tool_calls[0]['function']['arguments'] == '{"city":"Praha"}'


# Imported fixture uses actual owned stub subprocesses and private TCP IPC.
from test_native_public_api import public
from test_native_manager import native_manager, records


@pytest.mark.parametrize('path', ['/api/chat', '/v1/chat/completions'])
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('value,effort', [(False, 'none'), ('low', 'low')])
async def test_public_inkling_effort_crosses_owned_worker_boundary(public, monkeypatch, path, stream, value, effort):
    manager, client, name, toml = public
    factory = manager._native._factory
    monkeypatch.setattr(manager._native, "_factory", lambda spec: factory(replace(spec, transport="tcp")))
    toml.write_text(toml.read_text().replace('jinja="{{ bos_token }}{{ System }}|{{ Prompt }}"',
                                             'jinja=' + json.dumps(TEMPLATE)))
    monkeypatch.setattr(manager, '_get_model_metadata_sync', lambda _: dict(METADATA))
    body = {'model':name, 'messages':[{'role':'user','content':'hi'}], 'stream':stream}
    body['think' if path == '/api/chat' else 'reasoning_effort'] = value if path == '/api/chat' else effort
    response = await client.post(path, json=body)
    assert response.status_code == 200, response.text
    requests = [r['body'] for r in records(manager.test.roots[0], 'requests') if r['path'] == '/v1/chat/completions']
    assert len(requests) == 1
    assert 'reasoning_effort' not in requests[0]
    assert requests[0]['chat_template_kwargs']['reasoning_effort'] == effort
    assert requests[0]['reasoning_format'] == 'deepseek'
    assert 'Thinking effort level: ' + ('0<' if effort == 'none' else '0.2<') in rendered_native(requests[0])
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.fixture
def mini_generate(public, monkeypatch):
    manager, client, name, toml = public
    factory = manager._native._factory
    monkeypatch.setattr(manager._native, '_factory', lambda spec: factory(replace(spec, transport='tcp')))
    toml.write_text(toml.read_text().replace('jinja="{{ bos_token }}{{ System }}|{{ Prompt }}"',
                                             'jinja=' + json.dumps(TEMPLATE)))
    monkeypatch.setattr(manager, '_get_model_metadata_sync', lambda _: dict(METADATA))
    return manager, client, name, toml


@pytest.mark.parametrize('stream,system,effort', [(False, None, 'none'), (True, '', 'low')])
async def test_mini_text_generate_uses_native_chat_with_generate_reply(mini_generate, stream, system, effort):
    manager, client, name, _ = mini_generate
    schema = {'type': 'object', 'properties': {'answer': {'type': 'integer'}}}
    response = await client.post('/api/generate', json={'model': name, 'prompt': 'answer',
        'system': system, 'think': effort, 'stream': stream, 'format': schema,
        'options': {'num_keep': 3, 'num_predict': 42, 'stop': ['CLIENT STOP']}})
    assert response.status_code == 200, response.text
    frames = [json.loads(line) for line in response.text.splitlines()]
    assert ''.join(frame['response'] for frame in frames) == '{"answer":42}'
    assert ''.join(frame.get('thinking', '') for frame in frames) == 'myšlenka'
    assert all(frame['model'] == name and 'message' not in frame for frame in frames)
    assert sum(frame['done'] for frame in frames) == 1
    assert frames[-1]['done'] and frames[-1]['done_reason'] == 'stop' and frames[-1]['context'] == []
    assert frames[-1]['prompt_eval_count'] == 6 and frames[-1]['eval_count'] == 10
    calls = records(manager.test.roots[0], 'requests')
    assert not any(call['path'] == '/completion' for call in calls)
    [sent] = [call['body'] for call in calls if call['path'] == '/v1/chat/completions']
    assert sent['messages'] == [{'role': 'system', 'content': 'SYSTEM' if system is None else system},
                                {'role': 'user', 'content': 'answer'}]
    assert 'reasoning_effort' not in sent and sent['chat_template_kwargs']['reasoning_effort'] == effort
    level = '0' if effort == 'none' else '0.2'
    assert f'Thinking effort level: {level}<' in rendered_native(sent)
    assert sent['response_format'] == {'type': 'json_object', 'schema': schema}
    assert sent['n_predict'] == 42 and sent['n_keep'] == 3 and sent['stop'] == ['CLIENT STOP']
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('extra,error', [
    ({'template': '{{ Prompt }}'}, 'request template is unsupported'),
    ({'prompt': 'x' * 2500, 'options': {'num_keep': 4}}, 'latest chat turn and system prompt'),
])
async def test_mini_generate_rejects_template_override_and_oversized_turn(mini_generate, extra, error):
    manager, client, name, _ = mini_generate
    response = await client.post('/api/generate', json={'model': name, 'prompt': 'hello',
        'stream': True, **extra})
    assert response.status_code == 400 and error in response.json()['error']
    assert not any(call['path'] in {'/completion', '/v1/chat/completions'}
                   for call in records(manager.test.roots[0], 'requests'))
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('raw', [False, True])
async def test_mini_raw_and_custom_model_template_keep_completion(mini_generate, raw):
    manager, client, name, toml = mini_generate
    if not raw:
        toml.write_text(toml.read_text().replace('jinja=' + json.dumps(TEMPLATE),
                                                'jinja="{{ System }}|{{ Prompt }}"'))
    response = await client.post('/api/generate', json={'model': name, 'prompt': 'hello',
        'stream': False, 'raw': raw})
    assert response.status_code == 200, response.text
    calls = records(manager.test.roots[0], 'requests')
    assert not any(call['path'] == '/v1/chat/completions' for call in calls)
    [sent] = [call['body'] for call in calls if call['path'] == '/completion']
    assert ''.join(chr(token - 10) for token in sent['prompt'][1:]) == ('hello' if raw else 'SYSTEM|hello')
