"""Shared ownership and preparation for public native text and inline media endpoints."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, aclosing
from dataclasses import replace
import time

from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from starlette.requests import ClientDisconnect
from tllama.errors import ollama_stream_error_line, openai_stream_error_frame

from tllama.helpers.common import get_iso_time, validate_format, validate_sampling_options
from tllama.helpers.prompt_render import render_generate_text
from tllama.helpers.reasoning_split import detect_reasoning_format, completion_reasoning_format
from tllama.helpers.thinking import normalize_think, openai_effort_values, uses_inkling_mini_template
from tllama.helpers.vision import content_carries_images, request_carries_images, NO_MULTIMODAL_SUPPORT
from tllama.audio_input import content_carries_audio
from tllama.native_api import (NativeAPI, ReplyContext, ollama_response, openai_response,
                              ollama_stream, openai_stream, openai_text_response, openai_text_stream, public_error)
from tllama.native_config import _plain
from tllama.native_disconnect import inference_until_disconnect
from tllama.ollama_options import ollama_runtime_overrides
from tllama.ollama_context import (effective_slot_context, prepare_chat_context,
                                   reject_oversized_input, truncate_completion)
from tllama.native_fim import prepare_fim, prepare_fim_completion, validate_fim_input
from tllama.native_tool_input import tool_options
from tllama.native_requests import (NativeRequest, prepare_ollama_chat, prepare_openai_chat,
                                   prepare_completion, prepare_ollama_generate_chat,
                                   _response_format, normalize_chat_input, openai_sampling_options,
                                   reasoning_budget_tokens)
from tllama.residency import _settle_owned
from tllama.worker import WorkerProtocolError


class NativeStreamingResponse(StreamingResponse):
    """Own the acquired lease even if the body never starts or send fails."""

    def __init__(self, content, stack, *, media_type):
        super().__init__(content, media_type=media_type)
        self._stack, self._cleanup_task = stack, None

    async def _cleanup(self, tasks):
        try:
            # Wait for the producer to stop before closing its generator.
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.body_iterator.aclose()
        finally:
            await self._stack.aclose()

    async def __call__(self, scope, receive, send):
        tasks = []
        try:
            # Observe disconnects even under ASGI 2.4: a producer can be
            # waiting for its next native token without calling send again.
            stream = asyncio.create_task(self.stream_response(send))
            disconnected = asyncio.create_task(self.listen_for_disconnect(receive))
            tasks.extend((stream, disconnected))
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if stream in done:
                try:
                    await stream
                except OSError as exc:
                    raise ClientDisconnect() from exc
            else:
                await disconnected
        finally:
            if self._cleanup_task is None:
                self._cleanup_task = asyncio.create_task(self._cleanup(tasks))
            await _settle_owned(self._cleanup_task)
        if self.background is not None:
            await self.background()


def _normalize_generate_messages(request):
    messages = []
    if request.system is not None:
        messages.append({"role": "system", "content": request.system})
    messages.append({"role": "user", "content": request.prompt, "images": request.images})
    return normalize_chat_input(messages)


def _validate(request, api, kind):
    if api == "ollama":
        normalize_think(request.think)
        validate_format(request.format)
        validate_sampling_options(request.options)
        budget = reasoning_budget_tokens(request.options)
        if kind == "completion":
            if budget is not None and (request.raw or request.suffix is not None):
                raise ValueError("reasoning_budget_tokens requires native chat; use /api/chat")
            if request.suffix is not None:
                validate_fim_input(request)
            if request.context:
                raise ValueError("Nonempty generate context is unsupported; supply explicit messages instead")
            if request.raw and any(value is not None for value in (request.template, request.system, request.context)):
                raise ValueError("raw mode does not support template, system, or context")
            if request_carries_images(request.images):
                if request.raw:
                    raise ValueError("Images in /api/generate do not support raw mode")
                if request.template is not None:
                    raise ValueError("Images in /api/generate use the model template; request template is unsupported")
                return _normalize_generate_messages(request)
    elif kind == "completion":
        validate_sampling_options(openai_sampling_options(request))
    else:
        openai_effort_values(request)
        validate_sampling_options(openai_sampling_options(request))
        if request.response_format is not None:
            _response_format(request.response_format)
        if request.functions is not None or request.function_call is not None:
            raise ValueError("Deprecated functions/function_call is unsupported; use tools/tool_choice")
    if kind == "chat":
        tool_options(request.tools, getattr(request, "tool_choice", None), getattr(request, "parallel_tool_calls", None))
        if any(getattr(message, "function_call", None) is not None or message.role == "function"
               for message in request.messages):
            raise ValueError("Deprecated function-call history is unsupported; use tool messages")
        return normalize_chat_input(request.messages, tool_api=api)


def lease_metadata(lease):
    metadata = _plain(lease.definition.metadata)
    props = lease.worker.props or {}
    # Worker props reflect the actual selected template. TOML is already part
    # of the generation; no mutable definition/header lookup occurs here.
    template = lease.resolved.launch.template
    if not template:
        template = props.get("chat_template", metadata.get("template"))
    metadata["template"] = template
    metadata['tool_template'] = props.get('chat_template_tool_use', metadata.get('tool_template') or template)
    metadata["default_system_prompt"] = lease.resolved.system_prompt
    if lease.resolved.model_sampling is not None:
        metadata["sampling_defaults"] = _plain(lease.resolved.model_sampling)
        metadata["stop_defaults"] = list(lease.resolved.model_stop or ())
    return metadata


async def _completion_request(request, lease, metadata) -> NativeRequest:
    if request.suffix is not None:
        return await prepare_fim(request, lease, metadata)
    if not request.raw and uses_inkling_mini_template(metadata):
        if request.template is not None:
            raise ValueError("Inkling 2 Mini /api/generate uses the model template; request template is unsupported")
        # Native chat renders the original template and parses the Inkling
        # blocks. The public route still serializes an Ollama generate reply.
        return prepare_ollama_generate_chat(request, resolved=lease.resolved, metadata_info=metadata,
                                           normalized_messages=_normalize_generate_messages(request))
    props = lease.worker.props or {}
    bos, eos = props.get("bos_token", ""), props.get("eos_token", "")
    if not isinstance(bos, str) or not isinstance(eos, str):
        raise WorkerProtocolError("Native BOS/EOS properties must be strings")
    if request.raw:
        prompt, stop = request.prompt, None
        generation_prefix = prompt  # Raw callers explicitly own the prefill.
    else:
        prompt, stop = render_generate_text(metadata, request, bos_token=bos, eos_token=eos)
        generation_prefix = None
    # A request template replaces the model's template for this completion.
    reasoning_metadata = {**metadata, "template": request.template or metadata.get("template")}
    if not request.raw and detect_reasoning_format(reasoning_metadata) == "think_prefix":
        try:
            without_generation, _ = render_generate_text(
                metadata, request, bos_token=bos, eos_token=eos, add_generation_prompt=False, warn_thinking=False)
        except HTTPException:
            # Some custom templates require a generation prompt. Failure of
            # this optional comparison must not invalidate a valid render.
            pass
        else:
            if prompt.startswith(without_generation):
                generation_prefix = prompt[len(without_generation):]
    prepared = prepare_completion(prompt, request.options, resolved=lease.resolved, metadata_info=metadata,
                                  format_value=request.format,
                                  reasoning_format=completion_reasoning_format(reasoning_metadata, generation_prefix))
    body = prepared.body()
    if stop is not None:
        body["stop"] = stop
    tokens = await lease.worker.tokenize(prompt, add_special=True)
    # Preserve the former completion tokenizer's initial duplicate-BOS rule.
    if bos and prompt.startswith(bos) and len(tokens) > 1 and tokens[0] == tokens[1]:
        tokens = tokens[1:]
    if request.truncate is not None or "num_keep" in request.options:
        context = effective_slot_context(lease.worker)
        if len(tokens) >= context:
            if request.truncate is False:
                reject_oversized_input(len(tokens), context)
            raw = await lease.worker.tokenize(prompt, add_special=False)
            add_bos = bool(raw and len(tokens) > len(raw) and tokens[-len(raw):] == raw)
            # When explicitly opting into truncation, keep a template-supplied
            # BOS as well, even with no requested ordinary prefix tokens.
            if request.truncate is True and bos and prompt.startswith(bos):
                add_bos = add_bos or bool(raw and tokens and raw[0] == tokens[0])
            tokens = truncate_completion(tokens, context, request.options.get("num_keep", 0), add_bos=add_bos)
    body["prompt"] = tokens  # Native mixed token input does not add another BOS.
    return replace(prepared, payload=body)


async def serve_native(manager, request, *, api, kind="chat", http_request=None, reply=None, chat_builder=None, count_tokens=False, input_truncate=None):
    if http_request is None:
        return await _serve_native(manager, request, api=api, kind=kind, reply=reply, chat_builder=chat_builder, count_tokens=count_tokens,
                                      input_truncate=input_truncate)

    response = None

    async def prepare():
        nonlocal response
        response = await _serve_native(manager, request, api=api, kind=kind, reply=reply, chat_builder=chat_builder, count_tokens=count_tokens,
                                      input_truncate=input_truncate)
        return response

    try:
        # Watch the connection during the load and preparation of streams as
        # well as during complete non-streaming requests.
        return await inference_until_disconnect(http_request, prepare)
    except BaseException:
        if isinstance(response, NativeStreamingResponse):
            await _settle_owned(asyncio.create_task(response._cleanup([])))
        raise


async def _serve_native(manager, request, *, api, kind, reply=None, chat_builder=None, count_tokens=False, input_truncate=None):
    stack, transferred = AsyncExitStack(), False
    phase = "prepare"
    try:
        normalized = _validate(request, api, kind)
        keep_alive = request.keep_alive
        overrides = ollama_runtime_overrides(request.options) if api == "ollama" else {}
        load_kwargs = {"runtime_overrides": overrides} if overrides else {}
        if api == "ollama":
            seconds = manager.resolve_keep_alive(keep_alive)
            empty = (not request.messages if kind == "chat" else
                     not request.prompt and request.suffix is None and not normalized)
            if empty:
                phase = "load"
                if seconds == 0:
                    await manager.unload_native_model(request.model)
                else:
                    await manager.preload_native_model(request.model, keep_alive=keep_alive, **load_kwargs)
                payload = {"model": request.model, "created_at": get_iso_time(), "done": True,
                           "done_reason": "unload" if seconds == 0 else "load"}
                payload.update({"message": {"role": "assistant", "content": ""}} if kind == "chat" else {"response": ""})
                return payload
        started = time.monotonic_ns()
        phase = "load"
        lease = await stack.enter_async_context(manager.acquire_native_model(
            request.model, keep_alive=keep_alive, operation="generation", **load_kwargs))
        context = ReplyContext(request.model, started_ns=started, acquired_ns=time.monotonic_ns())
        if api == "openai" and kind == "completion":
            context = replace(context, completion_id="cmpl-" + context.completion_id.removeprefix("chatcmpl-"))
        metadata = lease_metadata(lease)
        phase = "prepare"
        has_images = any(content_carries_images(message['content']) for message in normalized or ())
        has_audio = any(content_carries_audio(message['content']) for message in normalized or ())
        if has_images or has_audio:
            modalities = (lease.worker.props or {}).get('modalities')
            if has_images and (not isinstance(modalities, dict) or modalities.get('vision') is not True):
                raise ValueError(NO_MULTIMODAL_SUPPORT)
            if has_audio and (not isinstance(modalities, dict) or modalities.get('audio') is not True):
                raise ValueError("This model does not support audio input")
        if kind == "completion" and api == "openai":
            options = openai_sampling_options(request)
            if request.suffix is not None:
                prepared = await prepare_fim_completion(request.prompt, request.suffix,
                                                        options, lease, metadata)
            else:
                # The caller owns the prompt; no chat template, system message
                # or hidden reasoning splitter is applied to text completions.
                prepared = prepare_completion(request.prompt, options, resolved=lease.resolved,
                                              metadata_info=metadata)
        elif kind == "completion" and normalized is not None:
            prepared = prepare_ollama_generate_chat(request, resolved=lease.resolved, metadata_info=metadata,
                                                   normalized_messages=normalized)
        elif kind == "completion":
            prepared = await _completion_request(request, lease, metadata)
        else:
            builder = chat_builder or (prepare_ollama_chat if api == "ollama" else prepare_openai_chat)
            prepared = builder(request, resolved=lease.resolved, metadata_info=metadata, normalized_messages=normalized)
        if api == "ollama":
            prepared = await prepare_chat_context(prepared, lease, truncate=request.truncate)
        elif input_truncate is not None:
            prepared = await prepare_chat_context(prepared, lease, truncate=input_truncate,
                                                  disabled_policy="truncation=disabled")
        elif has_audio:
            # Chat Completions has no input truncation policy. Do not silently
            # discard audio or rely on text-only rendering/tokenization.
            prepared = await prepare_chat_context(prepared, lease, truncate=False,
                                                  disabled_policy="audio input is not truncated")
        phase = "inference"
        if count_tokens:
            return {"input_tokens": await lease.worker.count_chat_tokens(prepared.body())}
        native = NativeAPI(lease.worker, prepared)
        if not request.stream:
            result = await native.result()
            if reply is not None:
                return reply.result(result, context)
            if api == "ollama":
                return ollama_response(result, context, kind=kind)
            return (openai_text_response if kind == "completion" else openai_response)(result, context)

        async def body():
            if reply is not None:
                async with aclosing(reply.stream(native, context)) as frames:
                    async for frame in frames:
                        yield frame
                return
            try:
                async with native.stream() as events:
                    frames = (ollama_stream(events, context, kind=kind) if api == "ollama" else
                              (openai_text_stream if kind == "completion" else openai_stream)(events, context, include_usage=bool(
                                  request.stream_options and request.stream_options.include_usage)))
                    async with aclosing(frames):
                        async for frame in frames:
                            yield frame
            except Exception as exc:
                # Opening an upstream response can fail before the serializer
                # begins, but the public streaming headers are already sent.
                error = public_error(exc, api=api)
                yield ollama_stream_error_line(error.message) if api == "ollama" else openai_stream_error_frame(error.message, error.status)

        response = NativeStreamingResponse(body(), stack.pop_all(),
                                           media_type="application/x-ndjson" if api == "ollama" else "text/event-stream")
        transferred = True
        return response
    except HTTPException:
        raise
    except Exception as exc:
        error = public_error(exc, api=api, phase=phase)
        raise HTTPException(error.status, error.message) from exc
    finally:
        if not transferred:
            await _settle_owned(asyncio.create_task(stack.aclose()))
