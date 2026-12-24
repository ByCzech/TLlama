"""Stateless Responses projections over existing native chat ownership."""

import json

import pytest

from test_native_manager import native_manager, records
from test_native_public_api import public
from test_native_vision import vision
from test_native_chat_audio import audio_chat, audio_part, native_part


def calls(manager):
    return [record['body'] for root in manager.test.roots for record in records(root, 'requests')
            if record['path'] == '/v1/chat/completions']


@pytest.mark.parametrize('provided', [False, True])
async def test_responses_text_retains_model_defaults_and_replays_local_reasoning(public, provided):
    manager, client, name, _ = public
    body = {'model': name, 'input': 'hello', 'store': False}
    if provided:
        body.update(instructions='custom instructions', temperature=0.1, max_output_tokens=17)
    response = await client.post('/v1/responses', json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['object'] == 'response' and result['id'].startswith('resp_')
    assert result['status'] == 'completed' and result['store'] is False
    assert result['model'] == name and result['previous_response_id'] is None
    assert result['usage']['input_tokens'] == 25
    assert result['usage']['output_tokens'] == 10
    assert result['usage']['total_tokens'] == 35
    reason, answer = result['output']
    assert reason['type'] == 'reasoning' and reason['summary'] == []
    assert reason['content'] == [{'type': 'reasoning_text', 'text': 'myšlenka'}]
    assert answer['type'] == 'message'
    assert answer['content'][0]['text'] == 'Ahoj světe'
    sent = calls(manager)[0]
    assert sent['temperature'] == (0.1 if provided else 0.4)
    if provided:
        assert sent['n_predict'] == 17
    assert sent['messages'][0]['content'] == ('custom instructions' if provided else 'SYSTEM')
    second = await client.post('/v1/responses', json={'model': name, 'input': [
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'hello'}]},
        *result['output'], {'role': 'user', 'content': 'next'}]})
    assert second.status_code == 200, second.text
    replayed = calls(manager)[1]['messages']
    assert replayed[-2] == {'role': 'assistant', 'content': 'Ahoj světe', 'reasoning_content': 'myšlenka'}
    assert replayed[-1] == {'role': 'user', 'content': 'next'}
    assert manager.native_snapshot()[0]['leases'] == 0


async def test_responses_structured_text_format_and_instruction_precedence(public):
    manager, client, name, _ = public
    schema = {'type': 'object', 'properties': {'answer': {'type': 'integer'}}, 'required': ['answer']}
    response = await client.post('/v1/responses', json={'model': name, 'input': [
        {'role': 'developer', 'content': 'developer instruction'}, {'role': 'user', 'content': 'hello'}],
        'text': {'format': {'type': 'json_schema', 'name': 'result', 'schema': schema, 'strict': True}}})
    assert response.status_code == 200, response.text
    sent = calls(manager)[0]
    assert sent['messages'][0]['role'] == 'developer' and sent['messages'][0]['content'] == 'developer instruction'
    assert sent['response_format'] == {'type': 'json_schema', 'json_schema': {
        'name': 'result', 'schema': schema, 'strict': True}}
    assert json.loads(response.json()['output'][-1]['content'][0]['text']) == {'answer': 42}


@pytest.mark.parametrize('extra', [
    {'store': True}, {'background': True}, {'previous_response_id': 'resp_old'},
    {'conversation': 'conv_old'}, {'truncation': 'invalid'}, {'truncation': True}, {'include': ['reasoning.encrypted_content']},
    {'text': {'verbosity': 'high'}}, {'reasoning': {'summary': 'auto'}},
    {'input': []}, {'input': [{'type': 'item_reference', 'id': 'msg_old'}]},
    {'input': [{'role': 'user', 'content': [{'type': 'input_image', 'image_url': 'https://other.invalid/i.png'}]}]},
    {'input': [{'type': 'reasoning', 'encrypted_content': 'opaque', 'summary': []}]},
    {'input': [{'role': 'user', 'content': [{'type': 'input_file', 'file_id': 'file_123'}]}]},
])
async def test_responses_unsupported_features_rejected_before_native_load(public, extra):
    manager, client, name, _ = public
    response = await client.post('/v1/responses', json={'model': name, 'input': 'hello', **extra})
    assert response.status_code == 400, response.text
    assert response.json()['error']['type'] == 'invalid_request_error'
    assert not manager.test.ledger


async def test_responses_missing_model_has_openai_error(public):
    manager, client, _, _ = public
    response = await client.post('/v1/responses', json={'model': 'missing', 'input': 'hello'})
    assert response.status_code == 404 and not manager.test.ledger

@pytest.mark.parametrize('mode', ['normal', 'growing-name'])
async def test_responses_function_cycle(public, monkeypatch, mode):
    from test_native_public_tools import TOOLS, KEYS, messages

    manager, client, name, _ = public
    monkeypatch.setenv('STUB_TOOLS', mode)
    tools = [{'type': 'function', **tool['function']} for tool in TOOLS]
    body = {'model': name, 'input': messages(), 'tools': tools,
            'tool_choice': {'type': 'function', 'name': 'lookup_record'}, 'parallel_tool_calls': True}
    response = await client.post('/v1/responses', json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['status'] == 'completed'
    functions = [item for item in result['output'] if item['type'] == 'function_call']
    assert len(functions) == 2
    assert len({call['id'] for call in functions}) == 2
    assert len({call['call_id'] for call in functions}) == 2
    assert all(call['name'] == 'lookup_record' and call['status'] == 'completed' for call in functions)
    assert [json.loads(call['arguments']) for call in functions] == [{'key': key} for key in KEYS]
    first = calls(manager)[0]
    assert first['tools'] == TOOLS and first['tool_choice'] == 'required'
    body['input'] += [{'type': 'reasoning', 'content': [{'type': 'reasoning_text', 'text': 'keep reasoning'}]},
                      *result['output'], *[
                          {'type': 'function_call_output', 'call_id': call['call_id'],
                           'output': json.dumps({'marker': f'MARKER_{i}'})}
                          for i, call in enumerate(functions)]]
    body['tool_choice'] = 'none'
    second = await client.post('/v1/responses', json=body)
    assert second.status_code == 200, second.text
    assert second.json()['output'][-1]['content'][0]['text'] == 'MARKER_0 MARKER_1'
    replay = next(message for message in calls(manager)[1]['messages'] if message.get('tool_calls'))
    assert replay['reasoning_content'] == 'keep reasoning'
    assert [call['id'] for call in replay['tool_calls']] == [item['call_id'] for item in functions]
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('extra', [
    {'tools': [{'type': 'web_search'}]},
    {'tool_choice': 'required'},
    {'tools': [{'type': 'function', 'name': 'foo', 'unknown': True}]},
    {'input': [{'type': 'function_call_output', 'call_id': 'missing', 'output': 'oops'}]},
    {'input': [{'type': 'function_call', 'call_id': 'id', 'name': 'fn', 'arguments': '{}'}]},
    {'input': [{'type': 'function_call', 'call_id': 'id', 'name': 'fn', 'arguments': 'broken'},
               {'type': 'function_call_output', 'call_id': 'id', 'output': 'oops'}]},
])
async def test_responses_invalid_tool_contract_rejected(public, extra):
    manager, client, name, _ = public
    response = await client.post('/v1/responses', json={'model': name, 'input': 'hello', **extra})
    assert response.status_code == 400, response.text
    assert not manager.test.ledger


def sse(response):
    assert response.status_code == 200 and response.headers['content-type'].startswith('text/event-stream')
    events = []
    for frame in response.text.strip().split('\n\n'):
        header, data = frame.split('\n', 1)
        value = json.loads(data.removeprefix('data: '))
        assert header == 'event: ' + value['type']
        events.append(value)
    assert [event['sequence_number'] for event in events] == list(range(len(events)))
    return events


async def test_responses_stream_text_and_reasoning(public):
    manager, client, name, _ = public
    events = sse(await client.post('/v1/responses', json={'model': name, 'input': 'hello', 'stream': True}))
    assert [event['type'] for event in events[:2]] == ['response.created', 'response.in_progress']
    assert events[-1]['type'] == 'response.completed'
    result = events[-1]['response']
    assert result['status'] == 'completed'
    assert result['usage']['total_tokens'] == 35
    assert {event['response']['id'] for event in (events[0], events[1], events[-1])} == {result['id']}
    for index, item in enumerate(result['output']):
        assert [event['item'] for event in events if event['type'] == 'response.output_item.done'
                and event['output_index'] == index] == [item]
        added = next(event['item'] for event in events if event['type'] == 'response.output_item.added'
                     and event['output_index'] == index)
        assert added['status'] == 'in_progress' and added['id'] == item['id']
        kind = 'reasoning_text' if item['type'] == 'reasoning' else 'output_text'
        fragments = [event for event in events if event['type'] == 'response.' + kind + '.delta'
                     and event['item_id'] == item['id']]
        assert ''.join(event['delta'] for event in fragments) == item['content'][0]['text']
    assert next(item for item in result['output'] if item['type'] == 'message')['content'][0]['text'] == 'Ahoj světe'
    replay = await client.post('/v1/responses', json={'model': name, 'input': [
        {'role': 'user', 'content': 'hello'}, *result['output'], {'role': 'user', 'content': 'next'}]})
    assert replay.status_code == 200, replay.text
    assert calls(manager)[1]['messages'][-2]['reasoning_content'] == 'myšlenka'
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('mode', ['normal', 'growing-name', 'malformed-json', 'no-done', 'truncated'])
async def test_responses_stream_function_calls(public, monkeypatch, mode):
    from test_native_public_tools import TOOLS, KEYS, messages

    manager, client, name, _ = public
    monkeypatch.setenv('STUB_TOOLS', mode)
    events = sse(await client.post('/v1/responses', json={'model': name, 'input': messages(), 'stream': True,
        'tools': [{'type': 'function', **tool['function']} for tool in TOOLS]}))
    if mode in ('normal', 'growing-name'):
        assert events[-1]['type'] == 'response.completed'
        functions = [item for item in events[-1]['response']['output'] if item['type'] == 'function_call']
        assert len(functions) == 2
        assert [json.loads(item['arguments']) for item in functions] == [{'key': key} for key in KEYS]
        for item in functions:
            assert [event['delta'] for event in events if event['type'] == 'response.function_call_arguments.delta'
                    and event['item_id'] == item['id']] == [item['arguments']]
            assert [event['arguments'] for event in events if event['type'] == 'response.function_call_arguments.done'
                    and event['item_id'] == item['id']] == [item['arguments']]
    else:
        assert events[-1]['type'] == 'response.failed'
        assert events[-1]['response']['error']['message']
        assert no_success(events)
        assert not any(event['type'].startswith('response.function_call_arguments.') for event in events)
    assert manager.native_snapshot()[0]['leases'] == 0


def no_success(events):
    return not any(event['type'] in ('response.completed', 'response.incomplete') for event in events)


async def test_responses_stream_length_has_incomplete_terminal():
    from contextlib import asynccontextmanager
    from tllama.native_api import NativeResult, ReplyContext
    from tllama.native_responses import ResponsesReply
    from tllama.schemas.responses import ResponsesRequest

    class Native:
        @asynccontextmanager
        async def stream(self):
            async def events():
                yield NativeResult(content='partial')
                yield NativeResult(finish_reason='length', terminal=True)
            yield events()

    reply = ResponsesReply(ResponsesRequest(model='test', input='hello', stream=True))
    frames = [json.loads(frame.split('\n')[1].removeprefix('data: '))
              async for frame in reply.stream(Native(), ReplyContext('test'))]
    assert frames[-1]['type'] == 'response.incomplete'
    result = frames[-1]['response']
    assert result['incomplete_details'] == {'reason': 'max_output_tokens'}
    assert result['output'][0]['status'] == 'incomplete'
    assert result['output'][0]['content'][0]['text'] == 'partial'
    assert not any(frame['type'] == 'response.completed' for frame in frames)


async def test_responses_stream_cancel_releases_native_lease(public):
    import asyncio
    from test_native_public_api import stream_mode
    from test_native_manager import wait_until

    manager, client, name, _ = public
    stream_mode(manager, 'hold')
    task = asyncio.create_task(client.post('/v1/responses', json={'model': name, 'input': 'hello', 'stream': True}))
    await wait_until(lambda: manager.test.roots and (manager.test.roots[0] / 'started').exists())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await wait_until(lambda: (manager.test.roots[0] / 'cancelled').exists())
    assert manager.native_snapshot()[0]['leases'] == 0
    assert manager.test.ledger[0].process.returncode is None


@pytest.mark.parametrize('stream', [False, True])
async def test_responses_inline_image_uses_existing_projector(vision, stream):
    from vision_fixtures import RED_BLUE_URL

    manager, client, name, _ = vision
    response = await client.post('/v1/responses', json={'model': name, 'stream': stream, 'input': [
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'Describe the two colored panels.'},
                                    {'type': 'input_image', 'image_url': RED_BLUE_URL, 'detail': 'auto'}]}]})
    assert response.status_code == 200, response.text
    result = sse(response)[-1]['response'] if stream else response.json()
    assert result['status'] == 'completed'
    message = next(item for item in result['output'] if item['type'] == 'message')
    assert json.loads(message['content'][0]['text']) == {'left': 'red', 'right': 'blue'}
    upstream = calls(manager)[0]
    assert upstream['messages'][-1]['content'][1]['image_url']['url'] == RED_BLUE_URL
    assert manager.native_snapshot()[0]['leases'] == 0

@pytest.mark.parametrize('stream', [False, True])
async def test_responses_auto_truncates_old_tool_cycle_preserving_instructions(public, stream):
    manager, client, name, _ = public
    def cycle(call_id, query):
        return [
            {'role': 'user', 'content': query},
            {'type': 'function_call', 'call_id': call_id, 'name': 'lookup', 'arguments': '{}'},
            {'type': 'function_call_output', 'call_id': call_id, 'output': 'result'},
        ]
    history = [*cycle('old', 'x' * 2500),
               {'role': 'developer', 'content': 'KEEP'},
               {'role': 'assistant', 'content': 'old answer'},
               *cycle('new', 'latest question')]
    response = await client.post('/v1/responses', json={
        'model': name, 'instructions': 'SYSTEM', 'input': history,
        'truncation': 'auto', 'stream': stream,
        'tools': [{'type': 'function', 'name': 'lookup', 'parameters': {'type': 'object'}}]})
    assert response.status_code == 200, response.text
    result = sse(response)[-1]['response'] if stream else response.json()
    assert result['truncation'] == 'auto'
    assert result['status'] == 'completed'
    [sent] = calls(manager)
    messages = sent['messages']
    assert [m['role'] for m in messages] == ['system', 'developer', 'user', 'assistant', 'tool']
    assert [m['content'] for m in messages[:3]] == ['SYSTEM', 'KEEP', 'latest question']
    assert messages[-2]['tool_calls'][0]['id'] == 'new' and messages[-1]['tool_call_id'] == 'new'
    assert '--no-context-shift' in manager.test.ledger[0].command
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('extra', [{}, {'truncation': None}, {'truncation': 'disabled'}, {'truncation': 'auto'}])
async def test_responses_latest_overflow_is_rejected(public, extra):
    manager, client, name, _ = public
    response = await client.post('/v1/responses', json={
        'model': name, 'input': 'x' * 2500, 'stream': True, **extra})
    assert response.status_code == 400, response.text
    expected = 'latest chat turn' if extra.get('truncation') == 'auto' else 'truncation=disabled'
    assert expected in response.text
    assert 'effective context' in response.text
    assert not calls(manager)
    assert manager.native_snapshot()[0]['leases'] == 0


async def test_responses_disabled_preserves_history_and_reuses_worker(public):
    manager, client, name, _ = public
    for extra in ({}, {'truncation': None}, {'truncation': 'disabled'}, {'truncation': 'auto'}):
        response = await client.post('/v1/responses', json={'model': name, 'input': 'hello', **extra})
        assert response.status_code == 200, response.text
        assert response.json()['truncation'] == (extra.get('truncation') or 'disabled')
    assert all(body == calls(manager)[0] for body in calls(manager))
    response = await client.post('/v1/responses', json={'model': name, 'input': [
        {'role': 'user', 'content': 'x' * 2500},
        {'role': 'assistant', 'content': 'old answer'}, {'role': 'user', 'content': 'latest'}]})
    assert response.status_code == 400 and 'effective context is 2048' in response.text
    assert len(calls(manager)) == 4 and len(manager.test.ledger) == 1
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('policy', ['auto', 'disabled'])
async def test_responses_truncation_counts_media(vision, monkeypatch, policy):
    from vision_fixtures import RED_BLUE_URL

    manager, client, name, _ = vision
    monkeypatch.setenv('STUB_CHAT_COUNT', 'context')
    response = await client.post('/v1/responses', json={'model': name, 'truncation': policy, 'input': [
        {'role': 'user', 'content': [{'type': 'input_image', 'image_url': RED_BLUE_URL}]},
        {'role': 'assistant', 'content': 'old image description'},
        {'role': 'user', 'content': 'latest question'}]})
    counted = [r['body'] for r in records(manager.test.roots[0], 'requests')
               if r['path'] == '/v1/chat/completions/input_tokens']
    assert counted[0]['messages'][-3]['content'][0]['image_url']['url'] == RED_BLUE_URL
    if policy == 'auto':
        assert response.status_code == 200, response.text
        assert len(counted) == 2 and calls(manager)[0]['messages'] == counted[-1]['messages']
        assert counted[-1]['messages'][-1] == {'role': 'user', 'content': 'latest question'}
    else:
        assert response.status_code == 400 and 'truncation=disabled' in response.text
        assert len(counted) == 1 and not calls(manager)
    assert manager.native_snapshot()[0]['leases'] == 0

@pytest.mark.parametrize('think,effort,expected,enabled,conflict', [
    (False, 'high', 'none', False, True),
    (True, 'none', None, True, True),
    ('low', 'high', 'low', True, True),
    (' FALSE ', 'none', 'none', False, False),
    ('high', None, 'high', True, False),
    (None, 'low', 'low', True, False),
    ('  ', 'low', 'low', True, False),
])
async def test_responses_think_precedence(public, caplog, think, effort, expected, enabled, conflict):
    manager, client, name, _ = public
    payload = {'model': name, 'input': 'hello', 'think': think, 'stream': think is False}
    if effort is not None:
        payload['reasoning'] = {'effort': effort}
    response = await client.post('/v1/responses', json=payload)
    assert response.status_code == 200, response.text
    [sent] = calls(manager)
    assert sent['chat_template_kwargs']['enable_thinking'] is enabled
    assert sent.get('reasoning_effort') == expected
    assert 'think' not in sent
    assert ('Different think=' in caplog.text) is conflict


@pytest.mark.parametrize('extra', [{}, {'think': None}, {'think': ''}])
async def test_responses_unspecified_think_preserves_defaults(public, extra):
    manager, client, name, _ = public
    response = await client.post('/v1/responses', json={'model': name, 'input': 'hello', **extra})
    assert response.status_code == 200, response.text
    [sent] = calls(manager)
    assert 'chat_template_kwargs' not in sent and 'reasoning_effort' not in sent


@pytest.mark.parametrize('think', [0, 1, [], {}, 0.5])
async def test_responses_invalid_think_rejected_before_load(public, think):
    manager, client, name, _ = public
    response = await client.post('/v1/responses', json={
        'model': name, 'input': 'hello', 'think': think, 'reasoning': {'effort': 'low'}})
    assert response.status_code == 400, response.text
    assert not manager.test.ledger

def responses_audio_part():
    url = native_part(audio_part())['input_audio']['data']
    return {'type': 'input_audio', 'audio_url': url}


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('format', [None, {'type': 'audio/wav'}])
async def test_responses_audio_uses_same_chat_adapter(audio_chat, stream, format):
    manager, client, name, _ = audio_chat
    audio = responses_audio_part()
    if format is not None:
        audio['format'] = format
    response = await client.post('/v1/responses', json={
        'model': name, 'input': [{'role': 'user', 'content': [
            {'type': 'input_text', 'text': 'Summarize the recording.'}, audio]}], 'stream': stream})
    assert response.status_code == 200, response.text
    result = sse(response)[-1]['response'] if stream else response.json()
    assert result['status'] == 'completed' and result['truncation'] == 'disabled'
    [sent] = calls(manager)
    [count] = [r['body'] for r in records(manager.test.roots[0], 'requests')
               if r['path'] == '/v1/chat/completions/input_tokens']
    assert count['messages'] == sent['messages']
    assert sent['messages'][-1] == {'role': 'user', 'content': [
        {'type': 'text', 'text': 'Summarize the recording.'}, native_part(audio_part())]}
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('policy', ['auto', 'disabled'])
async def test_responses_truncation_respects_whole_audio_turn(audio_chat, monkeypatch, policy):
    manager, client, name, _ = audio_chat
    monkeypatch.setenv('STUB_CHAT_COUNT', 'context')
    audio = responses_audio_part()
    response = await client.post('/v1/responses', json={
        'model': name, 'instructions': 'SYSTEM', 'truncation': policy, 'input': [
            {'role': 'user', 'content': [audio]},
            {'type': 'function_call', 'call_id': 'old', 'name': 'lookup', 'arguments': '{}'},
            {'type': 'function_call_output', 'call_id': 'old', 'output': 'old result'},
            {'role': 'developer', 'content': 'KEEP'},
            {'role': 'assistant', 'content': 'old answer'},
            {'role': 'user', 'content': 'latest question'}]})
    logs = records(manager.test.roots[0], 'requests')
    counted = [r['body'] for r in logs if r['path'] == '/v1/chat/completions/input_tokens']
    assert counted[0]['messages'][1]['content'] == [native_part(audio_part())]
    assert not any(r['path'] in ('/tokenize', '/apply-template') for r in logs)
    if policy == 'auto':
        assert response.status_code == 200, response.text
        assert response.json()['truncation'] == 'auto'
        assert len(counted) == 2 and calls(manager)[0]['messages'] == counted[-1]['messages'] == [
            {'role': 'system', 'content': 'SYSTEM'}, {'role': 'developer', 'content': 'KEEP'},
            {'role': 'user', 'content': 'latest question'}]
    else:
        assert response.status_code == 400 and 'truncation=disabled' in response.text
        assert not calls(manager) and len(counted) == 1
    assert manager.native_snapshot()[0]['leases'] == 0


async def test_responses_latest_audio_is_never_truncated(audio_chat, monkeypatch):
    manager, client, name, _ = audio_chat
    monkeypatch.setenv('STUB_CHAT_COUNT', 'context')
    response = await client.post('/v1/responses', json={
        'model': name, 'truncation': 'auto', 'stream': True,
        'input': [{'role': 'user', 'content': [responses_audio_part()]}]})
    assert response.status_code == 400 and 'latest chat turn' in response.text
    assert not calls(manager) and manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('extra', [
    {'audio_url': 'https://other.invalid/a.wav'},
    {'audio_url': 'file:///etc/passwd'},
    {'audio_url': 'data:audio/mpeg;base64,AAAA'},
    {'audio_url': 'data:audio/wav;base64,AAAA'},
    {'audio_url': audio_part()['input_audio']['data']},
    {'file_id': 'file_123'}, {'format': {'type': 'audio/pcm', 'sample_rate': 16000}},
    {'format': {'type': 'audio/wav', 'sample_rate': 16000}}, {'format': 'wav'},
])
async def test_responses_invalid_audio_rejected_before_native_load(public, extra):
    manager, client, name, _ = public
    payload = {'model': name, 'input': [
        {'role': 'user', 'content': [{**responses_audio_part(), **extra}]}]}
    response = await client.post('/v1/responses', json=payload)
    assert response.status_code == 400, response.text
    assert not manager.test.ledger


async def test_responses_audio_budget_applies_before_auto_truncation(public, monkeypatch):
    manager, client, name, _ = public
    monkeypatch.setattr('tllama.audio_input.MAX_ASR_SECONDS', 0.015)
    response = await client.post('/v1/responses', json={
        'model': name, 'truncation': 'auto', 'input': [
            {'role': 'user', 'content': [responses_audio_part()]},
            {'role': 'assistant', 'content': 'old answer'},
            {'role': 'user', 'content': [responses_audio_part()]}]})
    assert response.status_code == 400 and 'cumulative 60-second limit' in response.text
    assert not manager.test.ledger
