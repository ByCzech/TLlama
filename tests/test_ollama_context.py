"""Explicit input truncation is independent of launch-time context shifting."""

import asyncio

import pytest

from test_native_manager import native_manager, records
from test_native_public_api import public, request_body
from test_native_vision import vision
from test_native_fim import fim, body as fim_body, completions
from vision_fixtures import RED_BLUE, RED_BLUE_URL


def calls(manager, *paths):
    return [r['body'] for root in manager.test.roots for r in records(root, 'requests')
            if r['path'] in paths]


def inference(manager):
    return calls(manager, '/completion', '/v1/chat/completions')


def chat_history():
    return [{'role': 'system', 'content': 'SYSTEM'},
            {'role': 'user', 'content': 'x' * 2500},
            {'role': 'assistant', 'content': '', 'tool_calls': [
                {'function': {'name': 'lookup', 'arguments': {'q': 'old'}}}]},
            {'role': 'tool', 'content': 'old result', 'tool_name': 'lookup'},
            {'role': 'assistant', 'content': 'old answer'},
            {'role': 'system', 'content': 'KEEP THIS TOO'},
            {'role': 'user', 'content': 'current question'}]


@pytest.mark.parametrize('stream', [False, True])
async def test_truncate_chat_removes_complete_old_turn_without_enabling_shift(public, stream):
    manager, client, name, _ = public
    messages = chat_history()
    response = await client.post('/api/chat', json={'model': name, 'messages': messages,
        'stream': stream, 'truncate': True})
    assert response.status_code == 200, response.text
    [sent] = inference(manager)
    assert sent['messages'] == [messages[0], *messages[-2:]]
    assert 'truncate' not in sent and 'n_keep' not in sent
    assert '--no-context-shift' in manager.test.ledger[0].command
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('path', ['/api/chat', '/api/generate'])
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('keep', [None, 6])
async def test_truncate_false_refuses_overflow_even_with_num_keep(public, path, stream, keep):
    manager, client, name, _ = public
    payload = request_body(name, path, stream)
    if path == '/api/chat':
        payload['messages'] = chat_history()
    else:
        payload.update(prompt='x' * 2500, raw=True)
    if keep is not None:
        payload['options'] = {'num_keep': keep}
    response = await client.post(path, json={**payload, 'truncate': False})
    assert response.status_code == 400 and 'truncate=false' in response.text
    assert 'effective context is 2048' in response.text
    assert not inference(manager)
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('raw', [False, True])
@pytest.mark.parametrize('keep', [None, 6])
async def test_truncate_generate_preserves_bos_requested_prefix_and_recent_tail(public, raw, keep):
    manager, client, name, _ = public
    options = {} if keep is None else {'num_keep': keep}
    response = await client.post('/api/generate', json={'model': name, 'prompt': 'PREFIX' + 'x' * 2500 + 'SUFFIX',
        'raw': raw, 'options': options, 'stream': False, 'truncate': True})
    assert response.status_code == 200, response.text
    [sent] = inference(manager)
    tokens = sent['prompt']
    assert tokens[0] == 1 and len(tokens) < 2048
    rendered = ''.join(chr(t - 10) for t in tokens[1:])
    assert rendered.endswith('SUFFIX')
    if keep is not None:
        assert rendered.startswith('PREFIX' if raw else 'SYSTEM')
        assert sent['n_keep'] == keep
    else:
        assert rendered.startswith('x') and 'n_keep' not in sent
    assert 'truncate' not in sent


async def test_truncate_cannot_remove_latest_chat_turn(public):
    manager, client, name, _ = public
    response = await client.post('/api/chat', json={'model': name, 'truncate': True,
        'messages': [{'role': 'user', 'content': 'x' * 2500}], 'stream': True})
    assert response.status_code == 400 and 'latest chat turn' in response.text
    assert not inference(manager)
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('path', ['/api/chat', '/api/generate'])
async def test_concurrent_truncate_policies_use_effective_slot_context_without_reload(public, path):
    manager, client, name, _ = public
    payload = request_body(name, path)
    payload['options'] = {'num_parallel': 2, 'num_ctx': 2048}
    first = await client.post(path, json=payload)
    assert first.status_code == 200
    generation = manager.native_snapshot()[0]['generation']
    long = {**payload, **({'messages': chat_history()} if path == '/api/chat'
                         else {'prompt': 'x' * 2500})}
    allowed, denied = await asyncio.gather(
        client.post(path, json={**long, 'truncate': True}),
        client.post(path, json={**long, 'truncate': False}))
    assert allowed.status_code == 200, allowed.text
    assert denied.status_code == 400 and 'effective context is 2048' in denied.text
    # Short input is identical with the legacy or an explicit policy.
    for flag in (True, False, None):
        response = await client.post(path, json={**payload, 'truncate': flag})
        assert response.status_code == 200
    sent = inference(manager)
    assert len(sent) == 5 and all(r == sent[0] for r in sent[2:])
    assert len(manager.test.ledger) == 1 and manager.native_snapshot()[0]['generation'] == generation
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('flag', [True, False])
async def test_exact_context_boundary_requires_generation_room(public, flag):
    manager, client, name, _ = public
    payload = {'model': name, 'raw': True, 'stream': False, 'truncate': flag}
    fits = await client.post('/api/generate', json={**payload, 'prompt': 'x' * 2046})
    assert fits.status_code == 200 and len(inference(manager)[0]['prompt']) == 2047
    full = await client.post('/api/generate', json={**payload, 'prompt': 'x' * 2047})
    if flag:
        assert full.status_code == 200 and len(inference(manager)[1]['prompt']) < 2048
    else:
        assert full.status_code == 400 and len(inference(manager)) == 1


@pytest.mark.parametrize('flag', [True, False])
async def test_fim_recipe_is_never_truncated(fim, flag):
    manager, client, name, *_ = fim
    response = await client.post('/api/generate', json=fim_body(name, truncate=flag))
    assert response.status_code == 200, response.text
    [sent] = completions(manager)
    assert 'truncate' not in sent
    response = await client.post('/api/generate', json=fim_body(name, truncate=flag, prompt='x' * 2500))
    assert response.status_code == 400 and 'not truncated' in response.text
    assert completions(manager) == [sent]
    assert len(manager.test.ledger) == 1


async def test_chat_truncate_counts_media_and_discards_old_image_turn(vision, monkeypatch):
    manager, client, name, _ = vision
    monkeypatch.setenv('STUB_CHAT_COUNT', 'context')
    messages = [{'role': 'user', 'content': 'old', 'images': [RED_BLUE]},
                {'role': 'assistant', 'content': 'old answer'},
                {'role': 'user', 'content': 'current question'}]
    response = await client.post('/api/chat', json={'model': name, 'messages': messages,
        'stream': True, 'truncate': True})
    assert response.status_code == 200, response.text
    first, second = calls(manager, '/v1/chat/completions/input_tokens')
    assert first['messages'][1]['content'][-1]['image_url']['url'] == RED_BLUE_URL
    [sent] = inference(manager)
    assert sent['messages'] == second['messages'] == [
        {'role': 'system', 'content': 'SYSTEM'}, messages[-1]]
    assert not calls(manager, '/tokenize', '/apply-template')
    assert '--no-context-shift' in manager.test.ledger[0].command


@pytest.mark.parametrize('path', ['/api/chat', '/api/generate'])
@pytest.mark.parametrize('flag', [True, False])
async def test_latest_media_overflow_never_drops_image(vision, monkeypatch, path, flag):
    manager, client, name, _ = vision
    monkeypatch.setenv('STUB_CHAT_COUNT', 'context')
    payload = request_body(name, path, True)
    if path == '/api/chat':
        payload['messages'][0]['images'] = [RED_BLUE]
    else:
        payload['images'] = [RED_BLUE]
    response = await client.post(path, json={**payload, 'truncate': flag})
    assert response.status_code == 400, response.text
    [counted] = calls(manager, '/v1/chat/completions/input_tokens')
    assert counted['messages'][-1]['content'][-1]['image_url']['url'] == RED_BLUE_URL
    assert not inference(manager) and not calls(manager, '/apply-template', '/tokenize')
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('flag', [True, False])
@pytest.mark.parametrize('mode,status', [('normal', 200), ('unsupported', 501), ('invalid', 500)])
async def test_media_requires_native_count_for_explicit_policy(vision, monkeypatch, flag, mode, status):
    manager, client, name, _ = vision
    monkeypatch.setenv('STUB_CHAT_COUNT', mode)
    response = await client.post('/api/generate', json={'model': name, 'prompt': 'hello', 'images': [RED_BLUE],
        'stream': False, 'truncate': flag})
    assert response.status_code == status, response.text
    [counted] = calls(manager, '/v1/chat/completions/input_tokens')
    assert counted['messages'][-1]['content'][-1]['image_url']['url'] == RED_BLUE_URL
    if mode == 'normal':
        [sent] = inference(manager)
        assert sent['messages'] == counted['messages']
    else:
        assert not inference(manager)
    assert not calls(manager, '/tokenize', '/apply-template')
    assert manager.native_snapshot()[0]['leases'] == 0
