"""Anthropic Messages adaptation over the shared native chat contract."""

from dataclasses import dataclass
import json

from tllama.errors import anthropic_error_body
from tllama.native_api import public_error
from tllama.native_requests import openai_sampling_options, prepare_chat
from tllama.native_tool_input import tool_options
from tllama.native_tools import argument_object
from tllama.schemas.openai import ChatCompletionRequest
from tllama.schemas.anthropic import MessagesRequest
from tllama.worker import WorkerProtocolError


class MessagesChatRequest(ChatCompletionRequest):
    """Internal chat projection; not part of the OpenAI public schema."""
    think: bool | str | None = None
    budget_tokens: int | None = None
    top_k: int | None = None


def _keys(value, allowed, label):
    unknown = value.keys() - set(allowed)
    if unknown:
        raise ValueError(f'{label} has unsupported fields: {", ".join(sorted(unknown))}')


def _string(value, label, *, nonempty=False):
    if not isinstance(value, str) or nonempty and not value.strip():
        raise ValueError(f'{label} must be a {"nonempty " if nonempty else ""}string')
    return value


def _text_block(block):
    _keys(block, {'type', 'text'}, 'text block')
    return _string(block.get('text'), 'text block.text')


def _image_block(block):
    _keys(block, {'type', 'source'}, 'image block')
    source = block.get('source')
    if not isinstance(source, dict) or source.get('type') != 'base64':
        raise ValueError('Messages images require a base64 source')
    _keys(source, {'type', 'media_type', 'data'}, 'image source')
    media = source.get('media_type')
    if media not in ('image/jpeg', 'image/png', 'image/gif', 'image/webp'):
        raise ValueError('Unsupported image source media_type')
    data = _string(source.get('data'), 'image source.data', nonempty=True)
    return {'type': 'image_url', 'image_url': {'url': f'data:{media};base64,{data}'}}


def _thinking_block(block):
    _keys(block, {'type', 'thinking', 'signature'}, 'thinking block')
    if block.get('signature') not in (None, ''):
        raise ValueError('Only unsigned local thinking can be replayed')
    return _string(block.get('thinking'), 'thinking block.thinking')


def _system(value):
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise ValueError('system must be text or text blocks')
    texts = []
    for block in value:
        if not isinstance(block, dict) or block.get('type') != 'text':
            raise ValueError('system supports text blocks only')
        texts.append(_text_block(block))
    return ''.join(texts)


def _tool_use(block):
    _keys(block, {'type', 'id', 'name', 'input'}, 'tool_use')
    arguments = block.get('input')
    if not isinstance(arguments, dict):
        raise ValueError('tool_use.input must be an object')
    try:
        arguments = json.dumps(arguments, ensure_ascii=False, allow_nan=False)
        arguments.encode('utf-8')
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise ValueError('tool_use.input must be finite JSON') from exc
    return {'type': 'function', 'id': _string(block.get('id'), 'tool_use.id', nonempty=True),
            'function': {'name': _string(block.get('name'), 'tool_use.name', nonempty=True),
                         'arguments': arguments}}


def _tool_result(block):
    _keys(block, {'type', 'tool_use_id', 'content', 'is_error'}, 'tool_result')
    value = block.get('content', '')
    if isinstance(value, list):
        texts = []
        for part in value:
            if not isinstance(part, dict) or part.get('type') != 'text':
                raise ValueError('Only text tool results are integrated')
            texts.append(_text_block(part))
        value = ''.join(texts)
    value = _string(value, 'tool_result.content')
    failed = block.get('is_error', False)
    if type(failed) is not bool:
        raise ValueError('tool_result.is_error must be a boolean')
    # The common native chat history has no separate error bit. Make a
    # caller-declared failure visible as text, without claiming native support.
    if failed:
        value = 'Tool execution error:\n' + value
    return {'role': 'tool', 'tool_call_id': _string(block.get('tool_use_id'), 'tool_result.tool_use_id', nonempty=True),
            'content': value}


def _tools(request):
    tools = None if request.tools is None else []
    for tool in request.tools or []:
        _keys(tool, {'type', 'name', 'description', 'input_schema', 'strict'}, 'Messages tool')
        if tool.get('type', 'custom') != 'custom':
            raise ValueError('Only caller-executed custom tools are supported')
        schema = tool.get('input_schema')
        if not isinstance(schema, dict) or schema.get('type') != 'object':
            raise ValueError('tool.input_schema must be an object JSON schema')
        function = {'name': _string(tool.get('name'), 'tool.name', nonempty=True), 'parameters': schema}
        for key in ('description', 'strict'):
            if tool.get(key) is not None:
                function[key] = tool[key]
        tools.append({'type': 'function', 'function': function})
    choice, parallel = None, None
    if request.tool_choice is not None:
        value = request.tool_choice
        kind = value.get('type')
        _keys(value, {'type', 'disable_parallel_tool_use'} | ({'name'} if kind == 'tool' else set()), 'tool_choice')
        if kind == 'tool':
            choice = {'type': 'function', 'function': {'name': _string(value.get('name'), 'tool_choice.name', nonempty=True)}}
        elif kind in ('auto', 'any', 'none'):
            choice = 'required' if kind == 'any' else kind
        else:
            raise ValueError('Unsupported Messages tool_choice')
        if 'disable_parallel_tool_use' in value:
            disabled = value['disable_parallel_tool_use']
            if type(disabled) is not bool:
                raise ValueError('disable_parallel_tool_use must be a boolean')
            parallel = not disabled
    tool_options(tools, choice, parallel)
    return tools, choice, parallel


def _messages(request):
    result = []
    if request.system is not None:
        result.append({'role': 'system', 'content': _system(request.system)})
    for message in request.messages:
        _keys(message, {'role', 'content'}, 'message')
        role = message.get('role')
        if role not in ('user', 'assistant'):
            raise ValueError('Messages role must be user or assistant')
        content = message.get('content')
        if isinstance(content, str):
            result.append({'role': role, 'content': content})
            continue
        if not isinstance(content, list) or not content:
            raise ValueError('Messages content must be text or nonempty content blocks')
        parts, thinking, calls, results = [], [], [], []
        for block in content:
            if not isinstance(block, dict):
                raise ValueError('Messages content block must be an object')
            kind = block.get('type')
            if calls and kind != 'tool_use':
                raise ValueError('Only tool_use blocks may follow a tool_use in one assistant turn')
            if kind == 'tool_result' and role == 'user':
                if parts:
                    raise ValueError('tool_result blocks must precede ordinary user content')
                results.append(_tool_result(block))
                continue
            if kind == 'tool_use' and role == 'assistant':
                calls.append(_tool_use(block))
                continue
            if kind == 'text':
                parts.append({'type': 'text', 'text': _text_block(block)})
            elif kind == 'image' and role == 'user':
                parts.append(_image_block(block))
            elif kind == 'thinking' and role == 'assistant':
                thinking.append(_thinking_block(block))
            else:
                raise ValueError(f'Unsupported Messages content block: {kind!r}')
        result.extend(results)
        if parts or thinking or calls or not results:
            mapped = {'role': role, 'content': parts or ''}
            if thinking:
                mapped['reasoning'] = ''.join(thinking)
            if calls:
                mapped['tool_calls'] = calls
            result.append(mapped)
    if result[-1]['role'] not in ('user', 'tool'):
        raise ValueError('Assistant prefill is not integrated; the last message must be a user turn')
    return result


def chat_request(request):
    thinking = request.thinking
    effort = request.output_config.effort if request.output_config else None
    if thinking and thinking.type == 'disabled' and effort is not None:
        raise ValueError('output_config.effort conflicts with disabled thinking')
    think = effort if effort is not None else (thinking.type != 'disabled' if thinking else None)
    tools, choice, parallel = _tools(request)
    controls = {}
    if isinstance(request, MessagesRequest):
        controls = {'stream': request.stream, 'temperature': request.temperature, 'top_p': request.top_p,
                    'max_tokens': request.max_tokens, 'stop': request.stop_sequences, 'top_k': request.top_k}
    return MessagesChatRequest(
        model=request.model, messages=_messages(request),
        think=think, budget_tokens=thinking.budget_tokens if thinking else None,
        tools=tools, tool_choice=choice, parallel_tool_calls=parallel, **controls,
    )


def prepare_messages_chat(request, *, resolved, metadata_info=None, normalized_messages=None):
    opts = openai_sampling_options(request)
    if request.top_k is not None:
        opts['top_k'] = request.top_k
    if request.budget_tokens is not None:
        opts['reasoning_budget_tokens'] = request.budget_tokens
    return prepare_chat(request.messages, opts, resolved=resolved, metadata_info=metadata_info,
                        think=request.think, tools=request.tools, tool_choice=request.tool_choice,
                        parallel_tool_calls=request.parallel_tool_calls, normalized_messages=normalized_messages,
                        tool_api='openai')


def _usage(stats):
    # Anthropic separates cache reads from the other input tokens. Do not
    # double count native prompt_tokens, which already includes cache hits.
    total, cached = stats.input_tokens, stats.cached_tokens
    if total is not None and cached is not None and cached > total:
        raise WorkerProtocolError('Native cached token count exceeds total input tokens')
    return {'input_tokens': total - cached if total is not None and cached is not None else total,
            'output_tokens': stats.output_tokens, 'cache_read_input_tokens': cached,
            'cache_creation_input_tokens': None}


def _stop_reason(result):
    return {'stop': 'end_turn', 'length': 'max_tokens', 'tool_calls': 'tool_use'}[result.finish_reason]


def _tool_block(call):
    function = call['function']
    return {'type': 'tool_use', 'id': call['id'], 'name': function['name'],
            'input': argument_object(function['arguments'])}


@dataclass
class MessagesReply:
    request: object

    def envelope(self, context, *, content, stop_reason=None, usage=None):
        return {'id': 'msg_' + context.completion_id.removeprefix('chatcmpl-'),
                'type': 'message', 'role': 'assistant', 'model': self.request.model,
                'content': content, 'stop_reason': stop_reason, 'stop_sequence': None, 'usage': usage}

    def result(self, result, context):
        content = []
        if result.reasoning:
            # Raw local reasoning, not a Claude-signed thought or summary.
            content.append({'type': 'thinking', 'thinking': result.reasoning, 'signature': ''})
        if result.content or not content and result.finish_reason != 'tool_calls':
            content.append({'type': 'text', 'text': result.content})
        if result.finish_reason == 'tool_calls':
            content.extend(_tool_block(call) for call in result.tool_calls)
        return self.envelope(context, content=content, stop_reason=_stop_reason(result),
                             usage=_usage(result.stats))

    async def stream(self, native, context):
        """Sequential Anthropic content blocks with a validated native terminal."""
        index = -1
        active = None
        terminal = None

        def frame(kind, **fields):
            return f'event: {kind}\ndata: ' + json.dumps({'type': kind, **fields}, ensure_ascii=False) + '\n\n'

        def close_block():
            nonlocal active
            if active is not None:
                yield frame('content_block_stop', index=index)
                active = None

        def open_block(kind, content):
            nonlocal active, index
            yield from close_block()
            index += 1
            active = kind
            yield frame('content_block_start', index=index, content_block=content)

        def text_delta(kind, text):
            if active != kind:
                initial = {'type': 'thinking', 'thinking': '', 'signature': ''} if kind == 'thinking' else {
                    'type': 'text', 'text': ''}
                yield from open_block(kind, initial)
            yield frame('content_block_delta', index=index, delta={'type': kind + '_delta', kind: text})

        # Actual input/cache token metrics arrive from the native terminal.
        # Do not perform a duplicate tokenization or report a fabricated count.
        initial_usage = {'input_tokens': None, 'output_tokens': 0, 'cache_read_input_tokens': None,
                         'cache_creation_input_tokens': None}
        yield frame('message_start', message=self.envelope(context, content=[], usage=initial_usage))
        try:
            async with native.stream() as events:
                async for event in events:
                    if event.reasoning:
                        for value in text_delta('thinking', event.reasoning):
                            yield value
                    if event.content:
                        for value in text_delta('text', event.content):
                            yield value
                    if event.terminal:
                        terminal = event
            if terminal is None:
                raise WorkerProtocolError('Native Messages stream ended without a validated terminal')
            # Validate usage and all completed arguments before exposing a
            # tool_use block or a successful terminal event.
            usage = _usage(terminal.stats)
            tools = [_tool_block(call) for call in terminal.tool_calls] if terminal.finish_reason == 'tool_calls' else []
            stop_reason = _stop_reason(terminal)
            if index < 0 and not tools:
                for value in open_block('text', {'type': 'text', 'text': ''}):
                    yield value
            for value in close_block():
                yield value
            for tool in tools:
                for value in open_block('tool_use', {**tool, 'input': {}}):
                    yield value
                yield frame('content_block_delta', index=index,
                            delta={'type': 'input_json_delta', 'partial_json': json.dumps(
                                tool['input'], ensure_ascii=False, allow_nan=False)})
                for value in close_block():
                    yield value
            yield frame('message_delta', delta={'stop_reason': stop_reason, 'stop_sequence': None}, usage=usage)
            yield frame('message_stop')
        except Exception as exc:
            # Cancellation propagates; the shared streaming response closes
            # the native connection and releases the worker lease.
            error = public_error(exc, api='openai')
            yield frame('error', error=anthropic_error_body(error.status, error.message)['error'])
