"""Public audio inference using an owned native worker lease."""

import asyncio
import json
from contextlib import AsyncExitStack

from fastapi import HTTPException, Response
from fastapi.responses import PlainTextResponse

from tllama.audio_input import read_speech, read_transcription
from tllama.errors import openai_stream_error_frame
from tllama.native_api import public_error
from tllama.native_disconnect import inference_until_disconnect
from tllama.native_routes import NativeStreamingResponse
from tllama.residency import _settle_owned


async def transcription_response(request, manager):
    model, fields, wav = await read_transcription(request)
    if fields.get('stream') == 'true':
        return await _stream_transcription(request, manager, model, fields, wav)

    async def transcribe():
        phase = 'load'
        try:
            async with manager.acquire_native_model(model, operation='asr') as lease:
                phase = 'inference'
                text = await lease.worker.transcribe(fields, wav)
                if fields.get('response_format') == 'text':
                    return PlainTextResponse(text)
                return {'text': text}
        except Exception as exc:
            error = public_error(exc, api='openai', phase=phase)
            raise HTTPException(error.status, error.message) from exc

    return await inference_until_disconnect(request, transcribe)


async def _stream_transcription(request, manager, model, fields, wav):
    response = None

    async def prepare():
        nonlocal response
        stack = AsyncExitStack()
        phase = 'load'
        try:
            lease = await stack.enter_async_context(manager.acquire_native_model(model, operation='asr'))
            phase = 'inference'
            lease.worker.require_audio_input()

            async def body():
                try:
                    async with lease.worker.transcription_stream(fields, wav) as events:
                        async for event in events:
                            yield 'data: ' + json.dumps(event, ensure_ascii=False) + '\n\n'
                except Exception as exc:
                    error = public_error(exc, api='openai')
                    yield openai_stream_error_frame(error.message, error.status)

            response = NativeStreamingResponse(body(), stack.pop_all(), media_type='text/event-stream')
            return response
        except Exception as exc:
            error = public_error(exc, api='openai', phase=phase)
            raise HTTPException(error.status, error.message) from exc
        finally:
            await _settle_owned(asyncio.create_task(stack.aclose()))

    try:
        return await inference_until_disconnect(request, prepare)
    except BaseException:
        if response is not None:
            await _settle_owned(asyncio.create_task(response._cleanup([])))
        raise


async def speech_response(request, manager):
    model, payload = await read_speech(request)
    if payload['stream']:
        return await _stream_speech(request, manager, model, payload)

    async def synthesize():
        phase = 'load'
        try:
            async with manager.acquire_native_model(model, operation='tts') as lease:
                phase = 'inference'
                audio, media_type = await lease.worker.speech(payload)
        except Exception as exc:
            error = public_error(exc, api='openai', phase=phase)
            raise HTTPException(error.status, error.message) from exc
        return Response(audio, media_type=media_type)

    return await inference_until_disconnect(request, synthesize)


async def _stream_speech(request, manager, model, payload):
    response = None

    async def prepare():
        nonlocal response
        stack = AsyncExitStack()
        phase = 'load'
        try:
            lease = await stack.enter_async_context(manager.acquire_native_model(model, operation='tts'))
            phase = 'inference'
            stream, media_type = await stack.enter_async_context(lease.worker.speech_stream(payload))
            # The binary body must not contain JSON or an artificial terminal
            # marker. Let failures after headers abort the HTTP body instead.
            response = NativeStreamingResponse(stream, stack.pop_all(), media_type=media_type)
            return response
        except Exception as exc:
            error = public_error(exc, api='openai', phase=phase)
            raise HTTPException(error.status, error.message) from exc
        finally:
            await _settle_owned(asyncio.create_task(stack.aclose()))

    try:
        return await inference_until_disconnect(request, prepare)
    except BaseException:
        if response is not None:
            await _settle_owned(asyncio.create_task(response._cleanup([])))
        raise
