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
