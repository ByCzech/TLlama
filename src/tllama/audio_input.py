"""Bounded multipart and WAV validation for public audio requests."""

import re
import struct
from typing import Annotated, Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, ValidationError
from python_multipart.exceptions import FormParserError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser


MAX_ASR_BYTES = 6 * 1024 * 1024
MAX_ASR_SECONDS = 60
MAX_SPEECH_BYTES = 32 * 1024
_ASR_FIELDS = {'model', 'language', 'prompt', 'temperature', 'max_tokens', 'response_format', 'stream'}


async def limited_body(request, limit):
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise HTTPException(413, f'Audio request exceeds the {limit}-byte limit')
        if chunk:
            yield chunk


def pcm16_wav(data):
    """Return the sample rate and frame count of a complete mono PCM16 RIFF."""
    if len(data) < 12 or data[:4] != b'RIFF' or data[8:12] != b'WAVE':
        raise ValueError('Expected a RIFF/WAVE file')
    if struct.unpack_from('<I', data, 4)[0] + 8 != len(data):
        raise ValueError('WAV has an invalid RIFF length')
    offset = 12
    rate = frames = None
    while offset + 8 <= len(data):
        name, size = struct.unpack_from('<4sI', data, offset)
        start = offset + 8
        offset = start + size + size % 2
        if offset > len(data):
            raise ValueError('WAV contains a truncated chunk')
        if name == b'fmt ':
            if rate is not None or size < 16:
                raise ValueError('WAV has an invalid format chunk')
            encoding, channels, rate, byte_rate, alignment, bits = struct.unpack_from('<HHIIHH', data, start)
            if (encoding, channels, alignment, bits) != (1, 1, 2, 16) or rate < 1 or byte_rate != rate * 2:
                raise ValueError('Audio must be mono PCM16 WAV')
        elif name == b'data':
            if frames is not None or rate is None or size < 2 or size % 2:
                raise ValueError('WAV has an invalid audio data chunk')
            frames = size // 2
    if offset != len(data) or frames is None:
        raise ValueError('WAV lacks complete audio data')
    return rate, frames


class _AudioMultipart(MultiPartParser):
    # The entire request is bounded. Keep files in memory so cancellation
    # cannot leave a partially written temporary upload behind. Starlette
    # used max_file_size for the spool threshold before spool_max_size.
    spool_max_size = max_file_size = MAX_ASR_BYTES
    complete = False

    def on_end(self):
        self.complete = True
        super().on_end()


async def read_transcription(request):
    media_type = request.headers.get('content-type', '').split(';', 1)[0].strip().lower()
    if media_type != 'multipart/form-data':
        raise HTTPException(415, 'Transcription requires multipart/form-data')
    parser = _AudioMultipart(request.headers, limited_body(request, MAX_ASR_BYTES),
                            max_files=1, max_fields=len(_ASR_FIELDS))
    parser.max_part_size = 4096
    try:
        form = await parser.parse()
    except (MultiPartException, FormParserError) as exc:
        raise HTTPException(400, 'Invalid transcription multipart form') from exc
    try:
        if not parser.complete:
            raise HTTPException(400, 'Incomplete transcription multipart form')
        audio = form.get('file')
        if not isinstance(audio, UploadFile):
            raise HTTPException(400, 'Transcription requires a WAV file in the file field')
        fields = {}
        for name, value in form.multi_items():
            if name == 'file' and value is audio:
                continue
            if name not in _ASR_FIELDS or name in fields or not isinstance(value, str):
                raise HTTPException(400, 'Unknown, duplicate or invalid transcription field')
            if len(value.encode('utf-8')) > 4096:
                raise HTTPException(400, 'Transcription field exceeds 4096 bytes')
            fields[name] = value
        model = fields.pop('model', '').strip()
        if not model or '\0' in model:
            raise HTTPException(400, 'Transcription requires a model name')
        if fields.get('response_format', 'json') not in ('json', 'text'):
            raise HTTPException(400, 'Transcription response_format must be json or text')
        if fields.get('stream', 'false') != 'false':
            raise HTTPException(400, 'Transcription supports only non-streaming responses')
        if '\0' in fields.get('prompt', ''):
            raise HTTPException(400, 'Transcription prompt must not contain NUL')
        if 'temperature' in fields:
            try:
                temperature = float(fields['temperature'])
            except ValueError:
                raise HTTPException(400, 'Transcription temperature must be between 0 and 1') from None
            if not 0 <= temperature <= 1:
                raise HTTPException(400, 'Transcription temperature must be between 0 and 1')
            fields['temperature'] = str(temperature)
        if 'max_tokens' in fields:
            value = fields['max_tokens']
            if not re.fullmatch(r'[0-9]+', value) or not 1 <= int(value) <= 2**31 - 1:
                raise HTTPException(400, 'Transcription max_tokens must be a positive 32-bit integer')
            fields['max_tokens'] = str(int(value))
        wav = await audio.read()
        try:
            rate, frames = pcm16_wav(wav)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not 8000 <= rate <= 48000:
            raise HTTPException(400, 'Transcription WAV sample rate must be between 8 and 48 kHz')
        if frames > rate * MAX_ASR_SECONDS:
            raise HTTPException(413, f'Transcription WAV exceeds {MAX_ASR_SECONDS} seconds')
        return model, fields, wav
    finally:
        await form.close()


VoiceName = Annotated[str, Field(min_length=1, max_length=128)]


class SpeechVoice(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')

    id: VoiceName


class SpeechRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')

    model: str = Field(min_length=1, max_length=4096)
    input: str = Field(min_length=1, max_length=4096)
    voice: VoiceName | SpeechVoice | None = None
    lang: str | None = Field(default=None, min_length=1, max_length=128)
    response_format: Literal['wav', 'pcm'] = 'wav'
    speed: StrictFloat = Field(default=1.0, ge=1.0, le=1.0)
    stream: StrictBool = False


async def read_speech(request):
    media_type = request.headers.get('content-type', '').split(';', 1)[0].strip().lower()
    if media_type != 'application/json':
        raise HTTPException(415, 'Speech synthesis requires application/json')
    data = bytearray()
    async for chunk in limited_body(request, MAX_SPEECH_BYTES):
        data.extend(chunk)
    try:
        fields = SpeechRequest.model_validate_json(data)
    except ValidationError as exc:
        details = ', '.join(f"{'.'.join(map(str, error['loc'])) or 'body'}: {error['msg']}"
                            for error in exc.errors(include_input=False, include_url=False))
        raise HTTPException(400, details) from exc
    model = fields.model.strip()
    if not model or '\0' in model or not fields.input.strip() or '\0' in fields.input:
        raise HTTPException(400, 'Speech synthesis requires a model name and non-empty input')
    if fields.stream:
        raise HTTPException(400, 'Speech synthesis supports only a complete WAV or PCM response')
    payload = {'input': fields.input, 'response_format': fields.response_format, 'stream': False}
    if fields.voice is not None:
        voice = fields.voice.id if isinstance(fields.voice, SpeechVoice) else fields.voice
        if not voice.strip() or '\0' in voice:
            raise HTTPException(400, 'Speech voice must be a non-empty name')
        payload['voice'] = voice
    if fields.lang is not None:
        if not fields.lang.strip() or '\0' in fields.lang:
            raise HTTPException(400, 'Speech lang must be a non-empty language')
        payload['lang'] = fields.lang
    return model, payload
