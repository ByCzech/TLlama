"""Inline WAV input uses the owned chat worker, not a separate ASR call."""

import asyncio
import base64

import pytest

from test_native_audio import wav_bytes
from test_native_manager import native_manager, records, wait_until
from test_native_public_api import public
from test_native_vision import vision
from test_native_requests import resolved
from tllama.native_requests import normalize_chat_input, prepare_chat
from vision_fixtures import RED_BLUE_URL


def audio_part(wav=None):
    if wav is None:
        wav = wav_bytes()
    return {'type': 'input_audio', 'input_audio': {
        'data': base64.b64encode(wav).decode('ascii'), 'format': 'wav'}}


def native_part(part):
    return {'type': 'input_audio', 'input_audio': {
        'data': 'data:audio/wav;base64,' + part['input_audio']['data'], 'format': 'wav'}}


def user(*parts):
    return {'role': 'user', 'content': list(parts)}


def calls(manager, *paths):
    return [r['body'] for root in manager.test.roots for r in records(root, 'requests') if r['path'] in paths]


@pytest.fixture
async def audio_chat(vision, monkeypatch):
    monkeypatch.setenv('STUB_AUDIO', '1')
    return vision


@pytest.mark.parametrize('stream', [False, True])
async def test_chat_audio_and_image_use_same_worker_and_native_count(audio_chat, stream):
    manager, client, name, _ = audio_chat
    audio = audio_part()
    parts = [{'type': 'text', 'text': 'Listen and look.'}, audio,
             {'type': 'image_url', 'image_url': {'url': RED_BLUE_URL}},
             {'type': 'text', 'text': 'Describe both.'}]
    response = await client.post('/v1/chat/completions', json={
        'model': name, 'messages': [user(*parts)], 'stream': stream, 'modalities': ['text']})
    assert response.status_code == 200 and '"error"' not in response.text, response.text
    if stream:
        assert '[DONE]' in response.text
    else:
        assert response.json()['choices'][0]['message']['content']
    [count] = calls(manager, '/v1/chat/completions/input_tokens')
    [sent] = calls(manager, '/v1/chat/completions')
    assert sent['messages'] == count['messages'] == [
        {'role': 'system', 'content': 'SYSTEM'}, user(parts[0], native_part(audio), *parts[2:])]
    assert not calls(manager, '/apply-template', '/tokenize', '/v1/audio/transcriptions')
    assert 'modalities' not in sent and len(manager.test.ledger) == 1
    assert manager.native_snapshot()[0]['leases'] == 0


async def test_audio_only_worker_does_not_require_vision(audio_chat):
    manager, client, name, _ = audio_chat
    manager.test.options['mode'] = 'no-vision'
    response = await client.post('/v1/chat/completions', json={
        'model': name, 'messages': [user(audio_part())]})
    assert response.status_code == 200, response.text
    assert manager.test.ledger[0].props['modalities'] == {'vision': False, 'audio': True}
    assert manager.native_snapshot()[0]['leases'] == 0
    response = await client.post('/v1/chat/completions', json={
        'model': name, 'messages': [user(audio_part(), {'type': 'image_url', 'image_url': {'url': RED_BLUE_URL}})]})
    assert response.status_code == 400
    assert len(calls(manager, '/v1/chat/completions')) == 1


@pytest.mark.parametrize('stream', [False, True])
async def test_vision_capability_does_not_imply_audio(vision, stream):
    manager, client, name, _ = vision
    response = await client.post('/v1/chat/completions', json={
        'model': name, 'messages': [user(audio_part())], 'stream': stream})
    assert response.status_code == 400 and 'does not support audio input' in response.text
    assert not calls(manager, '/v1/chat/completions/input_tokens', '/v1/chat/completions')
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('mode,status', [('context', 400), ('unsupported', 501), ('invalid', 500)])
async def test_chat_audio_requires_exact_native_context_count(audio_chat, monkeypatch, mode, status):
    manager, client, name, _ = audio_chat
    monkeypatch.setenv('STUB_CHAT_COUNT', mode)
    response = await client.post('/v1/chat/completions', json={
        'model': name, 'messages': [user(audio_part())], 'stream': True})
    assert response.status_code == status, response.text
    if mode == 'context':
        assert 'effective context is 2048' in response.text
    assert len(calls(manager, '/v1/chat/completions/input_tokens')) == 1
    assert not calls(manager, '/apply-template', '/tokenize', '/v1/chat/completions')
    assert manager.native_snapshot()[0]['leases'] == 0


async def test_cancel_during_audio_token_count_releases_worker(audio_chat, monkeypatch):
    manager, client, name, _ = audio_chat
    monkeypatch.setenv('STUB_CHAT_COUNT', 'hold')
    request = asyncio.create_task(client.post('/v1/chat/completions', json={
        'model': name, 'messages': [user(audio_part())], 'stream': True}))
    await wait_until(lambda: manager.test.roots and (manager.test.roots[0] / 'started').exists())
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    await wait_until(lambda: (manager.test.roots[0] / 'cancelled').exists())
    assert manager.native_snapshot()[0]['leases'] == 0


@pytest.mark.parametrize('part', [
    {'type': 'input_audio', 'input_audio': {'url': 'file:///etc/passwd', 'format': 'wav'}},
    {'type': 'input_audio', 'input_audio': {'data': 'https://example.invalid/a.wav', 'format': 'wav'}},
    {'type': 'input_audio', 'input_audio': {'data': 'data:audio/wav;base64,!', 'format': 'wav'}},
    {'type': 'input_audio', 'input_audio': {'data': 'AAAA', 'format': 'mp3'}},
    {'type': 'input_audio', 'input_audio': {'data': None, 'format': 'wav'}},
    {'type': 'input_audio', 'input_audio': {'data': 'AAAA', 'format': 'wav', 'extra': 1}},
    audio_part(b'not a wav'), audio_part(wav_bytes()[:-2]), audio_part(wav_bytes(rate=4000)),
])
async def test_invalid_audio_rejected_before_model_admission(public, part):
    manager, client, name, _ = public
    response = await client.post('/v1/chat/completions', json={'model': name, 'messages': [user(part)]})
    assert response.status_code == 400, response.text
    assert not manager.test.ledger


@pytest.mark.parametrize('extra', [{'modalities': ['text', 'audio']}, {'audio': {'voice': 'female', 'format': 'wav'}}])
async def test_audio_output_not_silently_discarded(public, extra):
    manager, client, name, _ = public
    response = await client.post('/v1/chat/completions', json={
        'model': name, 'messages': [user(audio_part())], **extra})
    assert response.status_code == 400 and 'text output only' in response.text
    assert not manager.test.ledger


@pytest.mark.parametrize('role', ['system', 'developer', 'assistant', 'tool'])
def test_chat_audio_input_is_user_content_only(role):
    with pytest.raises(ValueError, match='only in user messages'):
        normalize_chat_input([{'role': role, 'content': [audio_part()]}], tool_api='openai')


def test_ollama_input_contract_does_not_change():
    with pytest.raises(ValueError, match='Unsupported chat content part'):
        normalize_chat_input([user(audio_part())], tool_api='ollama')


@pytest.mark.parametrize('limit,match', [('bytes', 'decoded WAV limit'), ('seconds', 'second limit')])
def test_audio_budget_is_cumulative_across_messages(monkeypatch, resolved, limit, match):
    wav = wav_bytes()
    part = audio_part(wav)
    if limit == 'bytes':
        monkeypatch.setattr('tllama.audio_input.MAX_ASR_BYTES', 2 * len(wav))
    else:
        monkeypatch.setattr('tllama.audio_input.MAX_ASR_SECONDS', 0.02)
    history = [user(part), {'role': 'assistant', 'content': 'earlier'}, user(part)]
    prepared = prepare_chat(history, {}, resolved=resolved, tool_api='openai')
    assert prepared.body()['messages'][-1] == user(native_part(part))
    with pytest.raises(ValueError, match=match):
        prepare_chat(history + [user(part)], {}, resolved=resolved, tool_api='openai')
    assert history[0] == user(part)
