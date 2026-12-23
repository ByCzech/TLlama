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
