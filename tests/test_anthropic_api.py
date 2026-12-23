"""Public Anthropic Messages contract over an owned native worker."""

import json

import pytest

from test_native_manager import native_manager, records
from test_native_public_api import public
from test_native_vision import vision


def request_body(name, **extra):
    return {'model': name, 'max_tokens': 2048, 'messages': [{'role': 'user', 'content': 'hello'}], **extra}


def calls(manager, path='/v1/chat/completions'):
    return [record['body'] for root in manager.test.roots for record in records(root, 'requests')
            if record['path'] == path]


async def test_messages_text_and_replay(public):
    manager, client, name, _ = public
    body = request_body(name)
    response = await client.post('/v1/messages', json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['type'] == 'message' and result['id'].startswith('msg_')
    assert result['model'] == name and result['role'] == 'assistant'
    assert result['stop_reason'] == 'end_turn' and result['stop_sequence'] is None
    assert result['content'] == [{'type': 'thinking', 'thinking': 'myšlenka', 'signature': ''},
                                 {'type': 'text', 'text': 'Ahoj světe'}]
    assert result['usage'] == {'input_tokens': 6, 'output_tokens': 10, 'cache_read_input_tokens': 19,
                               'cache_creation_input_tokens': None}
    assert calls(manager)[0]['messages'][0] == {'role': 'system', 'content': 'SYSTEM'}
    assert calls(manager)[0]['temperature'] == 0.4
    body['messages'] += [{'role': 'assistant', 'content': result['content']},
                         {'role': 'user', 'content': [{'type': 'text', 'text': 'next'}]}]
    response = await client.post('/v1/messages', json=body)
    assert response.status_code == 200, response.text
    assert calls(manager)[1]['messages'][-2] == {'role': 'assistant', 'content': 'Ahoj světe',
                                                 'reasoning_content': 'myšlenka'}
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('thinking,budget', [
    ({'type': 'enabled', 'budget_tokens': 1024}, 1024), ({'type': 'adaptive'}, None),
    ({'type': 'disabled'}, None),
])
async def test_messages_controls_use_common_precedence(public, thinking, budget):
    manager, client, name, _ = public
    response = await client.post('/v1/messages', json=request_body(name, system=[{'type': 'text', 'text': ''}],
        temperature=0.2, top_p=0.8, top_k=12, stop_sequences=['END'], thinking=thinking))
    assert response.status_code == 200, response.text
    [sent] = calls(manager)
    assert sent['messages'][0] == {'role': 'system', 'content': ''}
    assert sent['n_predict'] == 2048 and sent['temperature'] == 0.2
    assert sent['top_p'] == 0.8 and sent['top_k'] == 12 and sent['stop'] == ['END']
    assert sent.get('reasoning_budget_tokens') == budget


async def test_messages_inline_image(vision):
    from vision_fixtures import RED_BLUE, RED_BLUE_URL
    manager, client, name, _ = vision
    response = await client.post('/v1/messages', json=request_body(name, messages=[{
        'role': 'user', 'content': [{'type': 'text', 'text': 'Describe the two colored panels.'},
                                     {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png',
                                                                 'data': RED_BLUE}}]}]))
    assert response.status_code == 200, response.text
    assert json.loads(response.json()['content'][-1]['text']) == {'left': 'red', 'right': 'blue'}
    assert calls(manager)[0]['messages'][-1]['content'][1]['image_url']['url'] == RED_BLUE_URL
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('extra', [
    {'messages': []}, {'max_tokens': 0}, {'temperature': 2},
    {'thinking': {'type': 'enabled', 'budget_tokens': 2048}},
    {'thinking': {'type': 'adaptive', 'budget_tokens': 1024}},
    {'thinking': {'type': 'disabled'}, 'output_config': {'effort': 'high'}},
    {'messages': [{'role': 'assistant', 'content': 'prefill'}]},
    {'messages': [{'role': 'system', 'content': 'invalid'}]},
    {'system': [{'type': 'text', 'text': 'a', 'cache_control': {'type': 'ephemeral'}}]},
    {'messages': [{'role': 'user', 'content': [{'type': 'image', 'source': {'type': 'url',
                                                                         'url': 'https://other.invalid/i'}}]}]},
    {'messages': [{'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': 'a', 'signature': 'signed'}]},
                  {'role': 'user', 'content': 'hello'}]},
    {'messages': [{'role': 'user', 'content': [{'type': 'document', 'source': {}}]}]},
])
async def test_messages_unsupported_input_before_worker_admission(public, extra):
    manager, client, name, _ = public
    response = await client.post('/v1/messages', json=request_body(name, **extra))
    assert response.status_code == 400, response.text
    assert response.json()['type'] == 'error' and response.json()['error']['type'] == 'invalid_request_error'
    assert not manager.test.ledger


async def test_messages_unknown_model_has_anthropic_error(public):
    manager, client, _, _ = public
    response = await client.post('/v1/messages', json=request_body('missing'))
    assert response.status_code == 404 and response.json()['error']['type'] == 'not_found_error'
    assert not manager.test.ledger


async def test_messages_malformed_json_has_anthropic_error(public):
    _, client, _, _ = public
    response = await client.post('/v1/messages', content='{"broken":', headers={'content-type': 'application/json'})
    assert response.status_code == 400 and response.json()['type'] == 'error'


def tool_body(name, **extra):
    from test_native_public_tools import TOOLS, messages

    tools = [{'name': item['function']['name'], 'input_schema': item['function']['parameters']} for item in TOOLS]
    return request_body(name, messages=messages(), tools=tools, **extra)


@pytest.mark.parametrize('mode', ['normal', 'growing-name'])
async def test_messages_parallel_tool_cycle(public, monkeypatch, mode):
    from test_native_public_tools import KEYS, TOOLS

    manager, client, name, _ = public
    monkeypatch.setenv('STUB_TOOLS', mode)
    body = tool_body(name, tool_choice={'type': 'tool', 'name': 'lookup_record', 'disable_parallel_tool_use': False})
    response = await client.post('/v1/messages', json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['stop_reason'] == 'tool_use'
    blocks = [block for block in result['content'] if block['type'] == 'tool_use']
    assert len({block['id'] for block in blocks}) == 2
    assert [block['name'] for block in blocks] == ['lookup_record'] * 2
    assert [block['input'] for block in blocks] == [{'key': key} for key in KEYS]
    sent = calls(manager)[0]
    assert sent['tools'] == TOOLS and sent['tool_choice'] == 'required' and sent['parallel_tool_calls'] is True
    body['messages'] += [{'role': 'assistant', 'content': [
        {'type': 'thinking', 'thinking': 'keep reasoning', 'signature': ''}, *result['content']]},
        {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': block['id'],
                                     'content': json.dumps({'marker': f'MARKER_{i}'})}
                                    for i, block in enumerate(blocks)]}]
    body['tool_choice'] = {'type': 'none'}
    response = await client.post('/v1/messages', json=body)
    assert response.status_code == 200, response.text
    assert response.json()['content'][-1]['text'] == 'MARKER_0 MARKER_1'
    assert response.json()['stop_reason'] == 'end_turn'
    replay = next(message for message in calls(manager)[1]['messages'] if message.get('tool_calls'))
    assert replay['reasoning_content'] == 'keep reasoning'
    assert [call['id'] for call in replay['tool_calls']] == [block['id'] for block in blocks]
    assert [json.loads(call['function']['arguments']) for call in replay['tool_calls']] == [
        block['input'] for block in blocks]
    assert manager.native_snapshot()[0]['leases'] == 0


def test_messages_tool_result_error_and_following_user_text():
    from tllama.native_anthropic import chat_request
    from tllama.schemas.anthropic import MessagesRequest

    body = request_body('model', messages=[
        {'role': 'user', 'content': 'hello'},
        {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'call_1', 'name': 'fn', 'input': {}}]},
        {'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': 'call_1', 'is_error': True,
             'content': [{'type': 'text', 'text': 'failed'}]},
            {'type': 'text', 'text': 'try again'}]}])
    chat = chat_request(MessagesRequest(**body))
    assert chat.messages[-2].role == 'tool' and chat.messages[-2].content == 'Tool execution error:\nfailed'
    assert chat.messages[-1].role == 'user' and chat.messages[-1].content == [{'type': 'text', 'text': 'try again'}]


@pytest.mark.parametrize('extra', [
    {'tools': [{'type': 'web_search_20250305', 'name': 'web_search'}]},
    {'tool_choice': {'type': 'any'}},
    {'tools': [{'name': 'foo', 'input_schema': {'type': 'array'}}]},
    {'messages': [{'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'missing', 'content': 'x'}]}]},
    {'messages': [{'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'id', 'name': 'fn', 'input': {}}]},
                  {'role': 'user', 'content': 'missing result'}]},
])
async def test_messages_invalid_tools_rejected_before_load(public, extra):
    manager, client, name, _ = public
    response = await client.post('/v1/messages', json=request_body(name, **extra))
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
    return events


def reconstruct(events):
    assert events[0]['type'] == 'message_start' and events[-1]['type'] == 'message_stop'
    assert events[-2]['type'] == 'message_delta'
    content = []
    active = None
    for event in events[1:-2]:
        kind = event['type']
        if kind == 'content_block_start':
            assert active is None and event['index'] == len(content)
            active = event['index']
            content.append(event['content_block'].copy())
            if content[-1]['type'] == 'tool_use':
                content[-1]['input'] = ''
        elif kind == 'content_block_delta':
            assert event['index'] == active
            delta = event['delta']
            if delta['type'] == 'input_json_delta':
                content[active]['input'] += delta['partial_json']
            else:
                field = delta['type'].removesuffix('_delta')
                content[active][field] += delta[field]
        elif kind == 'content_block_stop':
            assert event['index'] == active
            if content[active]['type'] == 'tool_use':
                content[active]['input'] = json.loads(content[active]['input'])
            active = None
        else:
            pytest.fail(f'Unexpected event: {event}')
    assert active is None
    return content


async def test_messages_stream_replays_text_and_late_reasoning(public):
    manager, client, name, _ = public
    body = request_body(name, stream=True)
    events = sse(await client.post('/v1/messages', json=body))
    content = reconstruct(events)
    assert events[0]['message']['content'] == []
    assert events[0]['message']['usage']['input_tokens'] is None
    assert events[-2]['usage']['input_tokens'] == 6 and events[-2]['usage']['cache_read_input_tokens'] == 19
    assert events[-2]['usage']['output_tokens'] == 10 and events[-2]['delta']['stop_reason'] == 'end_turn'
    assert ''.join(block['text'] for block in content if block['type'] == 'text') == 'Ahoj světe'
    assert ''.join(block['thinking'] for block in content if block['type'] == 'thinking') == 'myšlenka'
    body['messages'] += [{'role': 'assistant', 'content': content}, {'role': 'user', 'content': 'next'}]
    body['stream'] = False
    response = await client.post('/v1/messages', json=body)
    assert response.status_code == 200, response.text
    assert calls(manager)[1]['messages'][-2]['reasoning_content'] == 'myšlenka'
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('mode', ['normal', 'growing-name', 'malformed-json', 'no-done', 'truncated'])
async def test_messages_stream_tool_validation(public, monkeypatch, mode):
    from test_native_public_tools import KEYS

    manager, client, name, _ = public
    monkeypatch.setenv('STUB_TOOLS', mode)
    events = sse(await client.post('/v1/messages', json=tool_body(name, stream=True)))
    if mode in ('normal', 'growing-name'):
        content = reconstruct(events)
        assert events[-2]['delta']['stop_reason'] == 'tool_use'
        assert [block['input'] for block in content if block['type'] == 'tool_use'] == [{'key': key} for key in KEYS]
    else:
        assert events[-1]['type'] == 'error' and events[-1]['error']['message']
        assert not any(event['type'] in ('message_delta', 'message_stop') for event in events)
        assert not any(event.get('content_block', {}).get('type') == 'tool_use' for event in events)
    assert manager.native_snapshot()[0]['leases'] == 0


async def test_messages_stream_max_tokens_and_partial_tool_calls():
    from contextlib import asynccontextmanager
    from tllama.native_api import NativeResult, ReplyContext
    from tllama.native_anthropic import MessagesReply
    from tllama.schemas.anthropic import MessagesRequest

    class Native:
        @asynccontextmanager
        async def stream(self):
            async def events():
                yield NativeResult(content='partial')
                yield NativeResult(tool_calls=({'id': 'call_1', 'function': {'name': 'fn', 'arguments': '{'}},),
                                   finish_reason='length', terminal=True)
            yield events()

    reply = MessagesReply(MessagesRequest(**request_body('test', stream=True)))
    events = [json.loads(frame.split('\n')[1].removeprefix('data: '))
              async for frame in reply.stream(Native(), ReplyContext('test'))]
    assert reconstruct(events) == [{'type': 'text', 'text': 'partial'}]
    assert events[-2]['delta']['stop_reason'] == 'max_tokens'


async def test_messages_stream_cancel_releases_native_lease(public):
    import asyncio
    from test_native_public_api import stream_mode
    from test_native_manager import wait_until

    manager, client, name, _ = public
    stream_mode(manager, 'hold')
    task = asyncio.create_task(client.post('/v1/messages', json=request_body(name, stream=True)))
    await wait_until(lambda: manager.test.roots and (manager.test.roots[0] / 'started').exists())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await wait_until(lambda: (manager.test.roots[0] / 'cancelled').exists())
    assert manager.native_snapshot()[0]['leases'] == 0
    assert manager.test.ledger[0].process.returncode is None


def count_body(name, **extra):
    body = request_body(name, **extra)
    del body['max_tokens']
    return body


async def test_messages_count_tokens_uses_same_prepared_native_chat_without_inference(public):
    manager, client, name, _ = public
    body = tool_body(name, thinking={'type': 'enabled', 'budget_tokens': 1024}, system='count system',
                     tool_choice={'type': 'auto', 'disable_parallel_tool_use': True})
    count = {key: value for key, value in body.items() if key != 'max_tokens'}
    response = await client.post('/v1/messages/count_tokens', json=count)
    assert response.status_code == 200 and response.json() == {'input_tokens': 37}
    [sent] = calls(manager, '/v1/chat/completions/input_tokens')
    assert not calls(manager)
    assert not calls(manager, '/apply-template') and not calls(manager, '/tokenize')
    assert manager.native_snapshot()[0]['leases'] == 0
    response = await client.post('/v1/messages', json=body)
    assert response.status_code == 200, response.text
    [generated] = calls(manager)
    for key in ('model', 'messages', 'tools', 'tool_choice', 'parallel_tool_calls', 'reasoning_budget_tokens',
                'reasoning_format'):
        assert sent[key] == generated[key]
    assert len(manager.test.ledger) == 1 and manager.native_snapshot()[0]['leases'] == 0


async def test_messages_count_tokens_passes_image_to_native_counter(vision):
    from vision_fixtures import RED_BLUE, RED_BLUE_URL
    manager, client, name, _ = vision
    response = await client.post('/v1/messages/count_tokens', json=count_body(name, messages=[{
        'role': 'user', 'content': [{'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png',
                                                                'data': RED_BLUE}}]}]))
    assert response.status_code == 200 and response.json() == {'input_tokens': 37}
    [sent] = calls(manager, '/v1/chat/completions/input_tokens')
    assert sent['messages'][-1]['content'][0]['image_url']['url'] == RED_BLUE_URL
    assert not calls(manager)
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('mode,status', [('unsupported', 501), ('invalid', 500)])
async def test_messages_count_tokens_native_errors(public, monkeypatch, mode, status):
    manager, client, name, _ = public
    monkeypatch.setenv('STUB_CHAT_COUNT', mode)
    response = await client.post('/v1/messages/count_tokens', json=count_body(name))
    assert response.status_code == status, response.text
    assert response.json()['type'] == 'error' and response.json()['error']['type'] == 'api_error'
    assert manager.native_snapshot()[0]['leases'] == 0
    assert not calls(manager)


async def test_messages_count_tokens_invalid_input_before_model_load(public):
    manager, client, name, _ = public
    response = await client.post('/v1/messages/count_tokens', json=count_body(name, stream=True))
    assert response.status_code == 400 and response.json()['type'] == 'error'
    assert not manager.test.ledger


async def test_messages_count_tokens_disconnect_releases_native_lease(public, monkeypatch):
    import asyncio
    from test_native_manager import wait_until

    manager, client, name, _ = public
    monkeypatch.setenv('STUB_CHAT_COUNT', 'hold')
    task = asyncio.create_task(client.post('/v1/messages/count_tokens', json=count_body(name)))
    await wait_until(lambda: manager.test.roots and (manager.test.roots[0] / 'started').exists())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await wait_until(lambda: (manager.test.roots[0] / 'cancelled').exists())
    assert manager.native_snapshot()[0]['leases'] == 0
    assert manager.test.ledger[0].process.returncode is None
