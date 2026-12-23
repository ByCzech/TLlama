"""Public audio inference using an owned native worker lease."""

from fastapi import HTTPException, Response
from fastapi.responses import PlainTextResponse

from tllama.audio_input import read_speech, read_transcription
from tllama.native_api import public_error
from tllama.native_disconnect import inference_until_disconnect


async def transcription_response(request, manager):
    model, fields, wav = await read_transcription(request)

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


async def speech_response(request, manager):
    model, payload = await read_speech(request)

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
