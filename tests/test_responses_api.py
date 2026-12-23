"""Stateless Responses projections over existing native chat ownership."""

import json

import pytest

from test_native_manager import native_manager, records
from test_native_public_api import public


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
    {'conversation': 'conv_old'}, {'truncation': 'auto'}, {'include': ['reasoning.encrypted_content']},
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
