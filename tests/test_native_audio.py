import asyncio
import io
import json
import struct
import wave
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from starlette.requests import ClientDisconnect, Request

from tllama.audio_input import MAX_ASR_BYTES
from tllama.main import app
from tllama.native_audio import transcription_response
from tllama.routers import openai
from tllama.worker import NativeWorker, WorkerProtocolError
from tllama.worker_config import WorkerLaunchSpec


def wav_bytes(frames=160, rate=16000):
    with io.BytesIO() as output:
        with wave.open(output, 'wb') as wav:
            wav.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
            wav.writeframes(b'\x00\x01' * frames)
        return output.getvalue()


@pytest.fixture
async def audio_worker(tmp_path, monkeypatch):
    launches = []
    worker = NativeWorker(WorkerLaunchSpec(model=tmp_path / 'model.gguf', device='none', alias='private'))
    worker.props = {'modalities': {'audio': True}}
    worker._check_ready = lambda: None

    @asynccontextmanager
    async def acquire(model, *, operation):
        launches.append((model, operation))
        try:
            yield SimpleNamespace(worker=worker)
        finally:
            launches.append(None)

    monkeypatch.setattr(openai, 'model_manager', SimpleNamespace(acquire_native_model=acquire))
    yield worker, launches
    if worker._client is not None:
        await worker._client.aclose()


async def transcribe(**kwargs):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        return await client.post('/v1/audio/transcriptions', **kwargs)


async def test_transcription_routes_validated_wav_to_private_model(audio_worker):
    worker, launches = audio_worker
    wav = wav_bytes()
    requests = []

    async def native(request):
        requests.append(request)
        return httpx.Response(200, json={'text': 'Přepis', 'usage': {'ignored': True}})

    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(native), base_url='http://native')
    result = await transcribe(data={'model': 'public', 'language': 'cs'}, files={'file': ('ignore.wav', wav)})
    assert result.status_code == 200 and result.json() == {'text': 'Přepis'}
    assert launches == [('public', 'asr'), None]
    [request] = requests
    assert request.method == 'POST' and request.url.path == '/v1/audio/transcriptions'
    assert request.headers['content-type'].startswith('multipart/form-data; boundary=')
    body = await request.aread()
    assert wav in body and b'filename="audio.wav"' in body
    assert b'name="model"\r\n\r\nprivate' in body and b'name="language"\r\n\r\ncs' in body
    assert b'name="stream"\r\n\r\nfalse' in body and b'ignore.wav' not in body
    assert all(f'name="{field}"'.encode() not in body for field in ('prompt', 'temperature', 'max_tokens'))


@pytest.mark.parametrize('format', ['json', 'text'])
@pytest.mark.parametrize('temperature', ['0', '0.25', '1'])
async def test_transcription_options_and_text_projection(audio_worker, format, temperature):
    worker, launches = audio_worker
    seen = []

    async def native(request):
        seen.append(await request.aread())
        return httpx.Response(200, json={'text': 'Příliš žluťoučký kůň.'})

    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(native), base_url='http://native')
    result = await transcribe(data={'model': 'public', 'language': 'cs', 'prompt': 'Jména: Žižka',
                                    'temperature': temperature, 'max_tokens': '42', 'response_format': format},
                              files={'file': ('a.wav', wav_bytes())})
    assert result.status_code == 200
    if format == 'text':
        assert result.headers['content-type'] == 'text/plain; charset=utf-8'
        assert result.text == 'Příliš žluťoučký kůň.'
    else:
        assert result.json() == {'text': 'Příliš žluťoučký kůň.'}
    [body] = seen
    for field, value in {'prompt': 'Jména: Žižka', 'temperature': str(float(temperature)),
                         'max_tokens': '42', 'response_format': 'json'}.items():
        assert f'name="{field}"\r\n\r\n{value}\r\n'.encode() in body
    assert launches == [('public', 'asr'), None]


@pytest.mark.parametrize('extra', [
    {'temperature': 'NaN'}, {'temperature': 'inf'}, {'temperature': '-0.1'},
    {'temperature': '1.1'}, {'temperature': 'abc'}, {'temperature': ''},
    {'max_tokens': '0'}, {'max_tokens': '-1'}, {'max_tokens': '1.5'},
    {'max_tokens': '2147483648'}, {'max_tokens': 'invalid'}, {'max_tokens': ''},
    {'prompt': 'a' * 4097}, {'prompt': 'a\0b'},
])
async def test_invalid_transcription_options_are_rejected_before_load(audio_worker, extra):
    _, launches = audio_worker
    result = await transcribe(data={'model': 'public', **extra}, files={'file': ('a.wav', wav_bytes())})
    assert result.status_code == 400
    assert not launches


@pytest.mark.parametrize('variant,status', [
    ('invalid-wav', 400), ('truncated-wav', 400), ('unsupported-format', 400),
    ('duplicate-model', 400), ('stream', 400), ('too-long', 413),
    ('too-large', 413), ('incomplete-form', 400), ('json', 415),
])
async def test_transcription_rejects_bad_input_before_acquiring_worker(audio_worker, variant, status):
    _, launches = audio_worker
    data, wav = {'model': 'public'}, wav_bytes()
    files = None
    if variant == 'invalid-wav':
        wav = b'not a wav'
    elif variant == 'truncated-wav':
        wav = wav[:-2]
    elif variant == 'unsupported-format':
        data['response_format'] = 'srt'
    elif variant == 'duplicate-model':
        files = [('model', (None, 'other')), ('model', (None, 'public')), ('file', ('a.wav', wav))]
        data = None
    elif variant == 'stream':
        data['stream'] = 'maybe'
    elif variant == 'too-long':
        wav = wav_bytes(frames=60 * 16000 + 1)
    elif variant == 'too-large':
        wav = b' ' * MAX_ASR_BYTES
    elif variant == 'incomplete-form':
        result = await transcribe(content=b'--b\r\nContent-Disposition: form-data; name="model"\r\n\r\npublic',
                                  headers={'content-type': 'multipart/form-data; boundary=b'})
    elif variant == 'json':
        result = await transcribe(json={'model': 'public'})
    if variant not in ('incomplete-form', 'json'):
        result = await transcribe(data=data, files=files or {'file': ('a.wav', wav)})
    assert result.status_code == status
    assert launches == []


async def test_transcription_requires_live_audio_capability(audio_worker):
    worker, launches = audio_worker
    worker.props = {'modalities': {'audio': False}}
    result = await transcribe(data={'model': 'text'}, files={'file': ('a.wav', wav_bytes())})
    assert result.status_code == 400
    assert 'does not support audio input' in result.json()['error']['message']
    assert launches == [('text', 'asr'), None]


@pytest.mark.parametrize('status,payload,expected', [
    (200, {'text': ''}, 200), (200, {'text': 42}, 500),
    (400, {'error': {'message': 'unsupported input'}}, 400),
])
async def test_transcription_validates_native_result_and_releases_worker(audio_worker, status, payload, expected):
    worker, launches = audio_worker
    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(status, json=payload)),
                                       base_url='http://native')
    result = await transcribe(data={'model': 'public'}, files={'file': ('a.wav', wav_bytes())})
    assert result.status_code == expected
    assert launches[-1] is None
    assert not worker._slot.locked()


async def test_asr_disconnect_releases_lease_and_native_transport(audio_worker):
    worker, launches = audio_worker
    started = asyncio.Event()
    calls = 0

    async def native(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await asyncio.Future()
        return httpx.Response(200, json={'text': 'next'})

    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(native), base_url='http://native')
    request = httpx.Request('POST', 'http://test/v1/audio/transcriptions',
                            data={'model': 'public'}, files={'file': ('a.wav', wav_bytes())})
    messages = asyncio.Queue()
    await messages.put({'type': 'http.request', 'body': request.read()})
    scope = {'type': 'http', 'method': 'POST', 'path': '/v1/audio/transcriptions',
             'headers': [(key.lower(), value) for key, value in request.headers.raw]}
    response = asyncio.create_task(transcription_response(Request(scope, messages.get), openai.model_manager))
    await asyncio.wait_for(started.wait(), 2)
    await messages.put({'type': 'http.disconnect'})
    with pytest.raises(ClientDisconnect):
        await asyncio.wait_for(response, 2)
    assert not worker._slot.locked() and launches[-1] is None
    result = await transcribe(data={'model': 'public'}, files={'file': ('a.wav', wav_bytes())})
    assert result.json() == {'text': 'next'}


def asr_sse(*events):
    return ''.join('data: ' + (event if isinstance(event, str) else json.dumps(event)) + '\n\n'
                   for event in events)


def asr_events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]


@pytest.mark.parametrize('format', ['json', 'text'])
async def test_asr_stream_typed_events_and_private_multipart(audio_worker, format):
    worker, launches = audio_worker
    seen = []
    usage = {'type': 'tokens', 'input_tokens': 24, 'output_tokens': 3, 'total_tokens': 27,
             'input_tokens_details': {'cached_tokens': 2}}
    delta = {'type': 'transcript.text.delta', 'delta': 'Přepis'}
    done = {'type': 'transcript.text.done', 'text': 'Přepis', 'usage': usage}

    async def native(request):
        seen.append(await request.aread())
        assert request.url.path == '/v1/audio/transcriptions'
        return httpx.Response(200, headers={'content-type': 'text/event-stream'},
                              text=':\n\n' + asr_sse({**delta, 'internal': 'private'}, done, '[DONE]'))

    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(native), base_url='http://native')
    wav = wav_bytes()
    result = await transcribe(data={'model': 'public', 'stream': 'true', 'response_format': format,
                                    'language': 'cs', 'max_tokens': '42'},
                              files={'file': ('ignore.wav', wav)})
    assert result.status_code == 200 and result.headers['content-type'].startswith('text/event-stream')
    assert asr_events(result) == [delta, done]
    [body] = seen
    assert wav in body and b'filename="audio.wav"' in body and b'ignore.wav' not in body
    for field, value in {'model': 'private', 'response_format': 'json', 'stream': 'true',
                         'language': 'cs', 'max_tokens': '42'}.items():
        assert f'name="{field}"\r\n\r\n{value}\r\n'.encode() in body
    assert launches == [('public', 'asr'), None] and not worker._slot.locked()


async def test_asr_stream_done_without_delta(audio_worker):
    worker, launches = audio_worker
    done = {'type': 'transcript.text.done', 'text': ''}
    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(
        200, headers={'content-type': 'text/event-stream'}, text=asr_sse(done))),
        base_url='http://native')
    result = await transcribe(data={'model': 'public', 'stream': 'true'}, files={'file': ('a.wav', wav_bytes())})
    assert asr_events(result) == [done] and launches[-1] is None
    assert not worker._slot.locked()


@pytest.mark.parametrize('terminal', [
    [], ['[DONE]'], [{'type': 'transcript.text.delta', 'delta': 42}],
    [{'type': 'transcript.text.done', 'text': None}],
    [{'type': 'transcript.text.done', 'text': '\ud800'}],
    [{'type': 'transcript.text.done', 'text': '', 'usage': {'type': 'tokens'}}],
    [{'type': 'transcript.text.done', 'text': '', 'usage': {'type': 'tokens',
      'input_tokens': 4, 'output_tokens': 2, 'total_tokens': 7}}],
    [{'type': 'unknown', 'stop': True}],
    ['not json'], [{'error': {'message': 'failed during transcription', 'code': 500}}],
])
async def test_asr_stream_requires_valid_typed_terminal(audio_worker, terminal):
    worker, launches = audio_worker
    delta = {'type': 'transcript.text.delta', 'delta': 'partial'}
    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(
        200, headers={'content-type': 'text/event-stream'}, text=asr_sse(delta, *terminal))),
        base_url='http://native')
    result = await transcribe(data={'model': 'public', 'stream': 'true'}, files={'file': ('a.wav', wav_bytes())})
    events = asr_events(result)
    assert result.status_code == 200 and len(events) == 2 and events[0] == delta
    assert 'error' in events[1] and 'type' not in events[1]
    assert launches[-1] is None and not worker._slot.locked()


async def test_asr_stream_native_http_error(audio_worker):
    worker, launches = audio_worker
    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(
        400, json={'error': {'message': 'invalid audio'}})), base_url='http://native')
    result = await transcribe(data={'model': 'public', 'stream': 'true'}, files={'file': ('a.wav', wav_bytes())})
    [error] = asr_events(result)
    assert 'invalid audio' in error['error']['message'] and launches[-1] is None
    assert not worker._slot.locked()


async def test_asr_stream_capability_error_before_headers(audio_worker):
    worker, launches = audio_worker
    worker.props = {'modalities': {'audio': False}}
    result = await transcribe(data={'model': 'text', 'stream': 'true'}, files={'file': ('a.wav', wav_bytes())})
    assert result.status_code == 400
    assert 'does not support audio input' in result.json()['error']['message']
    assert launches == [('text', 'asr'), None]


async def test_asr_stream_releases_worker_on_disconnect(audio_worker):
    worker, launches = audio_worker
    waiting, closed = asyncio.Event(), asyncio.Event()

    class BlockingTranscript(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield asr_sse({'type': 'transcript.text.delta', 'delta': 'partial'}).encode()
            waiting.set()
            await asyncio.Future()

        async def aclose(self):
            closed.set()

    async def native(request):
        if b'name="stream"\r\n\r\ntrue' in await request.aread():
            return httpx.Response(200, headers={'content-type': 'text/event-stream'}, stream=BlockingTranscript())
        return httpx.Response(200, json={'text': 'next'})

    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(native), base_url='http://native')
    request = httpx.Request('POST', 'http://test/v1/audio/transcriptions',
                            data={'model': 'public', 'stream': 'true'}, files={'file': ('a.wav', wav_bytes())})
    messages = asyncio.Queue()
    await messages.put({'type': 'http.request', 'body': request.read()})
    scope = {'type': 'http', 'method': 'POST', 'path': '/v1/audio/transcriptions',
             'headers': [(key.lower(), value) for key, value in request.headers.raw]}
    response = await transcription_response(Request(scope, messages.get), openai.model_manager)
    sent = []

    async def send(message):
        sent.append(message)

    task = asyncio.create_task(response(scope, messages.get, send))
    await asyncio.wait_for(waiting.wait(), 2)
    assert any(b'partial' in message.get('body', b'') for message in sent)
    await messages.put({'type': 'http.disconnect'})
    await asyncio.wait_for(task, 2)
    assert closed.is_set() and launches[-1] is None and not worker._slot.locked()
    result = await transcribe(data={'model': 'public'}, files={'file': ('a.wav', wav_bytes())})
    assert result.json() == {'text': 'next'}


async def speak(**kwargs):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        return await client.post('/v1/audio/speech', **kwargs)


def native_model(*outputs):
    return httpx.Response(200, json={'data': [
        {'id': 'private', 'architecture': {'output_modalities': list(outputs)}},
    ]})


async def test_speech_preserves_complete_native_wav(audio_worker):
    worker, launches = audio_worker
    wav = wav_bytes(rate=24000)
    calls = []

    async def native(request):
        calls.append((request.method, request.url.path))
        if request.url.path == '/v1/models':
            return native_model('text', 'audio')
        assert json.loads(await request.aread()) == {'model': 'private', 'input': 'Hello!',
                                                    'voice': 'female', 'response_format': 'wav', 'stream': False}
        return httpx.Response(200, headers={'content-type': 'audio/wav'}, content=wav)

    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(native), base_url='http://native')
    result = await speak(json={'model': 'public', 'input': 'Hello!', 'voice': 'female', 'speed': 1})
    assert result.status_code == 200 and result.headers['content-type'] == 'audio/wav'
    assert result.content == wav
    assert calls == [('GET', '/v1/models'), ('POST', '/v1/audio/speech')]
    assert launches == [('public', 'tts'), None]


@pytest.mark.parametrize('media_type,voice,lang', [
    ('audio/pcm;rate=16000;encoding=signed-int;bits=16', None, None),
    ('audio/pcm;rate=24000;encoding=signed-int;bits=16', {'id': 'female'}, 'en'),
    ('audio/pcm;rate=48000;channels=2;encoding=signed-int;bits=16', 'male', 'cs'),
])
async def test_speech_pcm_preserves_native_bytes_and_actual_format(audio_worker, media_type, voice, lang):
    worker, launches = audio_worker
    pcm = b'\x00\x01\xff\x7f' * 16
    expected = {'model': 'private', 'input': 'Hello!', 'response_format': 'pcm', 'stream': False}
    request_body = {'model': 'public', 'input': 'Hello!', 'response_format': 'pcm'}
    if voice is not None:
        request_body['voice'] = voice
        expected['voice'] = voice['id'] if isinstance(voice, dict) else voice
    if lang is not None:
        request_body['lang'] = expected['lang'] = lang

    async def native(request):
        if request.url.path == '/v1/models':
            return native_model('audio')
        assert request.url.path == '/v1/audio/speech'
        assert json.loads(await request.aread()) == expected
        return httpx.Response(200, headers={'content-type': media_type}, content=pcm)

    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(native), base_url='http://native')
    result = await speak(json=request_body)
    assert result.status_code == 200 and result.headers['content-type'] == media_type
    assert result.content == pcm
    assert launches == [('public', 'tts'), None] and not worker._slot.locked()


@pytest.mark.parametrize('extra', [
    {'voice': {}}, {'voice': {'id': 'female', 'unknown': True}}, {'voice': {'id': 42}},
    {'voice': {'id': '  '}}, {'voice': {'id': 'x' * 129}},
    {'lang': ' '}, {'lang': 'en\0'}, {'lang': 1},
])
async def test_speech_rejects_bad_voice_object_and_lang_before_load(audio_worker, extra):
    _, launches = audio_worker
    result = await speak(json={'model': 'public', 'input': 'Hello!', **extra})
    assert result.status_code == 400
    assert not launches


@pytest.mark.parametrize('media_type,pcm', [
    ('audio/wav', b'\0\0'),
    ('audio/pcm;rate=24000;encoding=float;bits=32', b'\0\0\0\0'),
    ('audio/pcm;encoding=signed-int;bits=16', b'\0\0'),
    ('audio/pcm;rate=0;encoding=signed-int;bits=16', b'\0\0'),
    ('audio/pcm;rate=24000;rate=48000;encoding=signed-int;bits=16', b'\0\0'),
    ('audio/pcm;rate=24000;channels=0;encoding=signed-int;bits=16', b'\0\0'),
    ('audio/pcm;rate=24000;channels=2;encoding=signed-int;bits=16', b'\0\0'),
    ('audio/pcm;rate=24000;encoding=signed-int;bits=16', b'\0'),
    ('audio/pcm;rate=24000;encoding=signed-int;bits=16', b''),
])
async def test_speech_pcm_rejects_invalid_format_and_frames(audio_worker, media_type, pcm):
    worker, launches = audio_worker

    def native(request):
        if request.url.path == '/v1/models':
            return native_model('audio')
        return httpx.Response(200, headers={'content-type': media_type}, content=pcm)

    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(native), base_url='http://native')
    result = await speak(json={'model': 'public', 'input': 'Hello!', 'response_format': 'pcm'})
    assert result.status_code == 500, result.text
    assert launches == [('public', 'tts'), None] and not worker._slot.locked()


@pytest.mark.parametrize('extra', [
    {'input': '   '}, {'input': 'a' * 4097}, {'response_format': 'mp3'},
    {'speed': 2}, {'speed': True}, {'stream': 'true'}, {'voice': ' '}, {'instructions': 'sing'},
])
async def test_speech_rejects_unsupported_input_before_acquiring_worker(audio_worker, extra):
    _, launches = audio_worker
    result = await speak(json={'model': 'public', 'input': 'Hello!', **extra})
    assert result.status_code == 400
    assert launches == []


@pytest.mark.parametrize('response_type', ['bad-wav', 'wrong-mime', 'too-large', 'no-audio', 'native-error'])
async def test_speech_checks_native_capabilities_and_output(audio_worker, monkeypatch, response_type):
    worker, launches = audio_worker
    native_calls = []
    wav = wav_bytes()
    if response_type == 'too-large':
        monkeypatch.setattr('tllama.worker._MAX_RESPONSE', len(wav) - 1)

    def native(request):
        native_calls.append(request.url.path)
        if request.url.path == '/v1/models':
            return native_model('text' if response_type == 'no-audio' else 'audio')
        if response_type == 'native-error':
            return httpx.Response(400, json={'error': {'message': 'Unknown voice'}})
        return httpx.Response(200, headers={'content-type': 'application/json' if response_type == 'wrong-mime' else 'audio/wav'},
                              content=wav[:-2] if response_type == 'bad-wav' else wav)

    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(native), base_url='http://native')
    result = await speak(json={'model': 'public', 'input': 'Hello!'})
    assert result.status_code == (400 if response_type in ('no-audio', 'native-error') else 500)
    assert native_calls == (['/v1/models'] if response_type == 'no-audio' else ['/v1/models', '/v1/audio/speech'])
    assert launches[-1] is None
    assert not worker._slot.locked()


@pytest.mark.parametrize('format', ['wav', 'pcm'])
async def test_speech_disconnect_during_native_response(audio_worker, format):
    worker, launches = audio_worker
    started = asyncio.Event()
    audio = wav_bytes() if format == 'wav' else b'\0\x01' * 160
    media_type = 'audio/wav' if format == 'wav' else 'audio/pcm;rate=16000;encoding=signed-int;bits=16'
    runs = 0

    class BlockingAudio(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield audio[:16]
            started.set()
            await asyncio.Future()

    async def native(request):
        nonlocal runs
        if request.url.path == '/v1/models':
            return native_model('audio')
        runs += 1
        if runs == 1:
            return httpx.Response(200, headers={'content-type': media_type}, stream=BlockingAudio())
        return httpx.Response(200, headers={'content-type': media_type}, content=audio)

    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(native), base_url='http://native')
    request = httpx.Request('POST', 'http://test/v1/audio/speech', json={'model': 'public', 'input': 'Hello!', 'response_format': format})
    messages = asyncio.Queue()
    await messages.put({'type': 'http.request', 'body': request.read()})
    scope = {'type': 'http', 'method': 'POST', 'path': '/v1/audio/speech',
             'headers': [(key.lower(), value) for key, value in request.headers.raw]}
    response = asyncio.create_task(openai.speech(Request(scope, messages.get)))
    await asyncio.wait_for(started.wait(), 2)
    await messages.put({'type': 'http.disconnect'})
    with pytest.raises(ClientDisconnect):
        await asyncio.wait_for(response, 2)
    assert launches[-1] is None and not worker._slot.locked()
    assert (await speak(json={'model': 'public', 'input': 'Hello again!', 'response_format': format})).content == audio

def unknown_length_wav():
    wav = bytearray(wav_bytes())
    struct.pack_into('<I', wav, 4, 0xffffffff)
    struct.pack_into('<I', wav, 40, 0xffffffff)
    return bytes(wav)


_PCM16 = 'audio/pcm;rate=24000;encoding=signed-int;bits=16'


class FragmentedSpeech(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize('format,media_type,audio', [
    ('wav', 'audio/wav', unknown_length_wav()),
    ('wav', 'audio/wav', wav_bytes()),
    ('pcm', _PCM16, b'\0\x01' * 160),
    ('pcm', 'audio/pcm;rate=48000;channels=2;encoding=signed-int;bits=16', b'\0\x01\x02\x03' * 160),
])
async def test_speech_stream_preserves_fragmented_native_audio(audio_worker, format, media_type, audio):
    worker, launches = audio_worker
    source = FragmentedSpeech([audio[:7], audio[7:43], audio[43:47], audio[47:]])
    calls = []

    async def native(request):
        calls.append(request.url.path)
        if request.url.path == '/v1/models':
            return native_model('audio')
        assert json.loads(await request.aread()) == {
            'model': 'private', 'input': 'Hello!', 'voice': 'female', 'lang': 'en',
            'response_format': format, 'stream': True}
        return httpx.Response(200, headers={'content-type': media_type}, stream=source)

    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(native), base_url='http://native')
    result = await speak(json={'model': 'public', 'input': 'Hello!', 'voice': {'id': 'female'},
                               'lang': 'en', 'response_format': format, 'stream': True})
    assert result.status_code == 200 and result.headers['content-type'] == media_type
    assert 'content-length' not in result.headers and result.content == audio
    assert source.closed and launches == [('public', 'tts'), None] and not worker._slot.locked()
    assert calls == ['/v1/models', '/v1/audio/speech']


@pytest.mark.parametrize('format,media_type,audio', [
    ('wav', 'application/json', b'{}'),
    ('wav', 'audio/wav', b'not a wav'),
    ('wav', 'audio/wav', b'X' * 44),
    ('wav', 'audio/wav', unknown_length_wav()[:44]),
    ('wav', 'audio/wav', unknown_length_wav()[:45]),
    ('wav', 'audio/wav', wav_bytes() + b'\0\0'),
    ('pcm', _PCM16, b''),
    ('pcm', _PCM16, b'\0'),
    ('pcm', 'audio/pcm;rate=24000;encoding=float;bits=32', b'\0' * 4),
])
async def test_speech_stream_rejects_bad_first_audio_before_headers(audio_worker, format, media_type, audio):
    worker, launches = audio_worker
    source = FragmentedSpeech([audio])
    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda req: native_model('audio') if req.url.path == '/v1/models' else
        httpx.Response(200, headers={'content-type': media_type}, stream=source)), base_url='http://native')
    result = await speak(json={'model': 'public', 'input': 'Hello!', 'response_format': format, 'stream': True})
    assert result.status_code == 500 and 'error' in result.json()
    assert source.closed and launches[-1] is None and not worker._slot.locked()


@pytest.mark.parametrize('capable', [True, False])
async def test_speech_stream_preheader_errors(audio_worker, capable):
    worker, launches = audio_worker
    calls = []

    def native(request):
        calls.append(request.url.path)
        if request.url.path == '/v1/models':
            return native_model('audio' if capable else 'text')
        return httpx.Response(400, json={'error': {'message': 'Unknown voice'}})

    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(native), base_url='http://native')
    result = await speak(json={'model': 'public', 'input': 'Hello!', 'stream': True})
    assert result.status_code == 400
    assert ('Unknown voice' if capable else 'does not support audio output') in result.json()['error']['message']
    assert calls == (['/v1/models', '/v1/audio/speech'] if capable else ['/v1/models'])
    assert launches[-1] is None and not worker._slot.locked()


def speech_stream_request(format):
    request = httpx.Request('POST', 'http://test/v1/audio/speech',
                            json={'model': 'public', 'input': 'Hello!', 'response_format': format, 'stream': True})
    messages = asyncio.Queue()
    messages.put_nowait({'type': 'http.request', 'body': request.read()})
    scope = {'type': 'http', 'method': 'POST', 'path': '/v1/audio/speech',
             'headers': [(key.lower(), value) for key, value in request.headers.raw]}
    return Request(scope, messages.get), messages


@pytest.mark.parametrize('failure', ['native-transport', 'incomplete-frame', 'truncated-wav', 'size-limit'])
async def test_speech_stream_aborts_public_http_body_on_detectable_failure(audio_worker, monkeypatch, failure):
    worker, launches = audio_worker
    format = 'wav' if failure == 'truncated-wav' else 'pcm'
    media_type = 'audio/wav' if format == 'wav' else _PCM16
    first = wav_bytes()[:64] if format == 'wav' else b'\0\x01' * 256
    remainder = {'native-transport': [httpx.RemoteProtocolError('incomplete chunked read')],
                 'incomplete-frame': [b'\0'], 'truncated-wav': [], 'size-limit': [b'\0' * 1024]}[failure]
    if failure == 'size-limit':
        monkeypatch.setattr('tllama.worker._MAX_RESPONSE', 1024)
    source = FragmentedSpeech([first, *remainder])
    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda req: native_model('audio') if req.url.path == '/v1/models' else
        httpx.Response(200, headers={'content-type': media_type}, stream=source)), base_url='http://native')
    request, messages = speech_stream_request(format)
    response = await openai.speech(request)
    sent = []

    async def send(message):
        sent.append(message)

    with pytest.raises((WorkerProtocolError, httpx.RemoteProtocolError)):
        await response(request.scope, messages.get, send)
    assert sent[0]['type'] == 'http.response.start' and sent[0]['status'] == 200
    assert b''.join(m['body'] for m in sent[1:]) == first
    assert all(m.get('more_body') is True for m in sent[1:])
    assert source.closed and launches[-1] is None and not worker._slot.locked()


@pytest.mark.parametrize('format,after_headers', [('wav', False), ('wav', True), ('pcm', False), ('pcm', True)])
async def test_speech_stream_disconnect_releases_transport_and_worker(audio_worker, format, after_headers):
    worker, launches = audio_worker
    waiting, closed = asyncio.Event(), asyncio.Event()
    audio = unknown_length_wav() if format == 'wav' else b'\0\x01' * 160
    media_type = 'audio/wav' if format == 'wav' else _PCM16
    first = audio[:64] if after_headers else audio[:1]

    class BlockingSpeech(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield first
            waiting.set()
            await asyncio.Future()

        async def aclose(self):
            closed.set()

    async def native(request):
        if request.url.path == '/v1/models':
            return native_model('audio')
        if json.loads(await request.aread())['stream']:
            return httpx.Response(200, headers={'content-type': media_type}, stream=BlockingSpeech())
        return httpx.Response(200, headers={'content-type': media_type},
                              content=wav_bytes() if format == 'wav' else audio)

    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(native), base_url='http://native')
    request, messages = speech_stream_request(format)
    sent = []

    async def send(message):
        sent.append(message)

    if after_headers:
        response = await openai.speech(request)
        task = asyncio.create_task(response(request.scope, messages.get, send))
    else:
        task = asyncio.create_task(openai.speech(request))
    await asyncio.wait_for(waiting.wait(), 2)
    if after_headers:
        # The next native read is blocked, but the first audio is delivered.
        assert any(m.get('body') == first for m in sent)
    await messages.put({'type': 'http.disconnect'})
    if after_headers:
        await asyncio.wait_for(task, 2)
    else:
        with pytest.raises(ClientDisconnect):
            await asyncio.wait_for(task, 2)
    assert closed.is_set() and launches[-1] is None and not worker._slot.locked()
    result = await speak(json={'model': 'public', 'input': 'Hello again!', 'response_format': format})
    assert result.status_code == 200
    assert result.content == (wav_bytes() if format == 'wav' else audio)


async def test_speech_stream_send_failure_releases_prepared_native_response(audio_worker):
    worker, launches = audio_worker
    source = FragmentedSpeech([b'\0\x01' * 160])
    worker._client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda req: native_model('audio') if req.url.path == '/v1/models' else
        httpx.Response(200, headers={'content-type': _PCM16}, stream=source)), base_url='http://native')
    request, messages = speech_stream_request('pcm')
    response = await openai.speech(request)

    async def send(_):
        raise OSError('client gone')

    with pytest.raises(ClientDisconnect):
        await response(request.scope, messages.get, send)
    assert source.closed and launches[-1] is None and not worker._slot.locked()
