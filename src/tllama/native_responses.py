"""Stateless Responses item adaptation over the shared native chat contract."""

from dataclasses import dataclass
import json
import time
from uuid import uuid4

from tllama.schemas.openai import ChatCompletionRequest
from tllama.native_tool_input import tool_options
from tllama.native_api import public_error
from tllama.worker import WorkerProtocolError


def _check_keys(value, allowed, label):
    unknown = value.keys() - set(allowed)
    if unknown:
        raise ValueError(f'{label} has unsupported fields: {", ".join(sorted(unknown))}')


def _string(value, label, *, nonempty=False):
    if not isinstance(value, str) or nonempty and not value:
        raise ValueError(f'{label} must be a {"nonempty " if nonempty else ""}string')
    return value


def _message(item):
    _check_keys(item, {'type', 'id', 'status', 'role', 'content', 'phase'}, 'Responses message')
    role = item.get('role')
    if role not in ('user', 'assistant', 'system', 'developer'):
        raise ValueError('Responses message role must be user, assistant, system or developer')
    if item.get('status') not in (None, 'completed'):
        raise ValueError('Only completed message history can be replayed')
    if item.get('phase') not in (None, 'final_answer', 'commentary'):
        raise ValueError('Unsupported Responses message phase')
    content = item.get('content')
    if isinstance(content, str):
        return {'role': role, 'content': content}
    if not isinstance(content, list) or not content:
        raise ValueError('Responses message needs text or nonempty content parts')
    parts = []
    for part in content:
        if not isinstance(part, dict):
            raise ValueError('Responses content part must be an object')
        kind = part.get('type')
        if kind == 'input_text':
            _check_keys(part, {'type', 'text'}, 'input_text')
            parts.append({'type': 'text', 'text': _string(part.get('text'), 'input_text.text')})
        elif kind == 'output_text' and role == 'assistant':
            _check_keys(part, {'type', 'text', 'annotations', 'logprobs'}, 'output_text')
            if part.get('annotations') or part.get('logprobs'):
                raise ValueError('Annotated/logprob output history is not integrated')
            parts.append({'type': 'text', 'text': _string(part.get('text'), 'output_text.text')})
        elif kind == 'input_image' and role == 'user':
            _check_keys(part, {'type', 'image_url', 'detail', 'file_id'}, 'input_image')
            if part.get('file_id') is not None or part.get('detail') not in (None, 'auto'):
                raise ValueError('Responses images require inline image_url with default detail')
            parts.append({'type': 'image_url', 'image_url': {
                'url': _string(part.get('image_url'), 'input_image.image_url')}})
        elif kind == 'input_audio' and role == 'user':
            _check_keys(part, {'type', 'audio_url', 'format', 'file_id'}, 'input_audio')
            url = part.get('audio_url')
            fmt = part.get('format')
            if part.get('file_id') is not None or not isinstance(url, str) or not url.startswith('data:'):
                raise ValueError('Responses input_audio requires an inline WAV data URL')
            if fmt is not None and fmt != {'type': 'audio/wav'}:
                raise ValueError('Responses input_audio supports only format.type=audio/wav')
            # The shared chat normalization validates the WAV and the request's
            # cumulative audio budget before any model can be acquired.
            parts.append({'type': 'input_audio', 'input_audio': {'data': url, 'format': 'wav'}})
        else:
            raise ValueError(f'Unsupported Responses content part: {kind!r}')
    return {'role': role, 'content': parts}


def _reasoning(item):
    _check_keys(item, {'type', 'id', 'status', 'content', 'summary', 'encrypted_content'}, 'reasoning item')
    if item.get('status') not in (None, 'completed'):
        raise ValueError('Only completed reasoning history can be replayed')
    if item.get('encrypted_content') is not None or item.get('summary'):
        raise ValueError('Encrypted or summarized reasoning history is not integrated')
    parts = item.get('content')
    if not isinstance(parts, list) or not parts:
        raise ValueError('Reasoning history requires explicit reasoning_text content')
    texts = []
    for part in parts:
        if not isinstance(part, dict) or part.get('type') != 'reasoning_text':
            raise ValueError('Reasoning history requires reasoning_text content')
        _check_keys(part, {'type', 'text'}, 'reasoning_text')
        texts.append(_string(part.get('text'), 'reasoning_text.text'))
    return ''.join(texts)


def _function_call(item):
    _check_keys(item, {'type', 'id', 'call_id', 'name', 'arguments', 'status'}, 'function_call')
    if item.get('status') not in (None, 'completed'):
        raise ValueError('Only completed function calls can be replayed')
    return {'type': 'function', 'id': _string(item.get('call_id'), 'function_call.call_id', nonempty=True),
            'function': {'name': _string(item.get('name'), 'function_call.name', nonempty=True),
                         'arguments': _string(item.get('arguments'), 'function_call.arguments')}}


def _function_output(item):
    _check_keys(item, {'type', 'id', 'call_id', 'output', 'status'}, 'function_call_output')
    if item.get('status') not in (None, 'completed'):
        raise ValueError('Only completed function results can be replayed')
    output = item.get('output')
    if isinstance(output, list):
        texts = []
        for part in output:
            if not isinstance(part, dict) or part.get('type') != 'input_text':
                raise ValueError('Only text function outputs are supported')
            _check_keys(part, {'type', 'text'}, 'function output text')
            texts.append(_string(part.get('text'), 'function output text'))
        output = ''.join(texts)
    return {'role': 'tool', 'tool_call_id': _string(item.get('call_id'), 'function_call_output.call_id', nonempty=True),
            'content': _string(output, 'function_call_output.output')}


def _messages(request):
    if isinstance(request.input, str):
        items = [{'role': 'user', 'content': request.input}]
    else:
        items = request.input
    if not items:
        raise ValueError('Responses input must contain text or history items')
    messages = []
    if request.instructions is not None:
        messages.append({'role': 'system', 'content': request.instructions})
    pending_reasoning = None
    assistant = None
    for item in items:
        kind = item.get('type', 'message')
        if kind == 'reasoning':
            if pending_reasoning is not None:
                raise ValueError('Reasoning history must precede its assistant message or calls')
            pending_reasoning = _reasoning(item)
            continue
        if kind == 'function_call':
            if assistant is None:
                assistant = {'role': 'assistant', 'content': ''}
                messages.append(assistant)
            if pending_reasoning is not None:
                if 'reasoning' in assistant:
                    raise ValueError('Assistant history has multiple reasoning items')
                assistant['reasoning'] = pending_reasoning
                pending_reasoning = None
            assistant.setdefault('tool_calls', []).append(_function_call(item))
            continue
        if kind == 'message':
            message = _message(item)
        elif kind == 'function_call_output':
            message = _function_output(item)
        else:
            raise ValueError(f'Unsupported Responses input item: {kind!r}')
        if pending_reasoning is not None:
            if message['role'] == 'assistant':
                message['reasoning'] = pending_reasoning
            elif assistant is not None and 'reasoning' not in assistant:
                # A native stream may emit structured reasoning after text.
                assistant['reasoning'] = pending_reasoning
            else:
                raise ValueError('Reasoning history requires an adjacent assistant message or calls')
            pending_reasoning = None
        messages.append(message)
        assistant = message if message['role'] == 'assistant' else None
    if pending_reasoning is not None:
        if assistant is None or 'reasoning' in assistant:
            raise ValueError('Reasoning history requires an adjacent assistant message or calls')
        assistant['reasoning'] = pending_reasoning
    return messages


def _tools(request):
    tools = None if request.tools is None else []
    for tool in request.tools or []:
        if tool.get('type') != 'function':
            raise ValueError('Only caller-executed function tools are supported')
        _check_keys(tool, {'type', 'name', 'description', 'parameters', 'strict'}, 'function tool')
        tools.append({'type': 'function', 'function': {key: value for key, value in tool.items()
                                                        if key != 'type' and value is not None}})
    choice = request.tool_choice
    if isinstance(choice, dict):
        _check_keys(choice, {'type', 'name'}, 'tool_choice')
        if choice.get('type') != 'function':
            raise ValueError('Only named function tool_choice is supported')
        choice = {'type': 'function', 'function': {'name': choice.get('name')}}
    # Use the shared validator before model admission, but retain the public
    # choice and complete definitions for the standard chat preparation path.
    tool_options(tools, choice, request.parallel_tool_calls)
    return tools, choice


def _format(request):
    value = request.text.format if request.text else None
    if value is None:
        return None
    kind = value.get('type')
    if kind in ('text', 'json_object'):
        _check_keys(value, {'type'}, 'text.format')
        return value
    if kind == 'json_schema':
        _check_keys(value, {'type', 'name', 'description', 'schema', 'strict'}, 'text.format')
        _string(value.get('name'), 'text.format.name', nonempty=True)
        if not isinstance(value.get('schema'), dict):
            raise ValueError('text.format.schema must be an object')
        if 'strict' in value and value['strict'] is not None and type(value['strict']) is not bool:
            raise ValueError('text.format.strict must be a boolean or null')
        if 'description' in value and value['description'] is not None:
            _string(value['description'], 'text.format.description')
        return {'type': 'json_schema', 'json_schema': {k: v for k, v in value.items()
                                                        if k != 'type' and v is not None}}
    raise ValueError('text.format must be text, json_object or json_schema')


def chat_request(request):
    tools, choice = _tools(request)
    return ChatCompletionRequest(
        model=request.model, messages=_messages(request), stream=request.stream,
        temperature=request.temperature, top_p=request.top_p, max_tokens=request.max_output_tokens,
        reasoning=request.reasoning.model_dump(exclude_none=True) if request.reasoning else None,
        response_format=_format(request), tools=tools, tool_choice=choice,
        parallel_tool_calls=request.parallel_tool_calls,
    )


def _id(prefix):
    return prefix + '_' + uuid4().hex


def _text_part(text):
    return {'type': 'output_text', 'text': text, 'annotations': [], 'logprobs': []}


def _message_item(text, status):
    return {'id': _id('msg'), 'type': 'message', 'role': 'assistant',
            'status': status, 'content': [_text_part(text)]}


def _reasoning_item(text, status):
    return {'id': _id('rs'), 'type': 'reasoning', 'status': status, 'summary': [],
            'content': [{'type': 'reasoning_text', 'text': text}]}


def _call_item(call, status):
    function = call.get('function', {})
    call_id, name = call.get('id'), function.get('name')
    if not call_id or not name:
        if status == 'incomplete':
            return None
        raise WorkerProtocolError('Native returned a function call without identity or name')
    return {'type': 'function_call', 'id': _id('fc'), 'status': status,
            'call_id': call_id, 'name': name, 'arguments': function.get('arguments', '')}


def _usage(stats):
    if any(n is None for n in (stats.input_tokens, stats.output_tokens, stats.total_tokens)):
        return None
    return {'input_tokens': stats.input_tokens, 'output_tokens': stats.output_tokens,
            'total_tokens': stats.total_tokens,
            'input_tokens_details': {'cached_tokens': stats.cached_tokens},
            # Native chat currently has no authoritative separate reasoning count.
            'output_tokens_details': {'reasoning_tokens': None}}


@dataclass
class ResponsesReply:
    request: object

    def envelope(self, context, *, status, output, usage=None, error=None):
        request = self.request
        return {'id': 'resp_' + context.completion_id.removeprefix('chatcmpl-'),
                'object': 'response', 'created_at': context.created,
                'completed_at': int(time.time()) if status == 'completed' else None,
                'status': status, 'error': error,
                'incomplete_details': {'reason': 'max_output_tokens'} if status == 'incomplete' else None,
                'model': request.model, 'output': output, 'usage': usage,
                'instructions': request.instructions, 'max_output_tokens': request.max_output_tokens,
                'temperature': request.temperature, 'top_p': request.top_p,
                'text': {'format': request.text.format if request.text and request.text.format else {'type': 'text'}},
                'reasoning': request.reasoning.model_dump(exclude_none=True) if request.reasoning else None,
                'store': False, 'background': False, 'previous_response_id': None,
                'truncation': request.truncation, 'tools': request.tools or [],
                'tool_choice': request.tool_choice or 'auto',
                'parallel_tool_calls': request.parallel_tool_calls is not False,
                'metadata': request.metadata or {}}

    def result(self, result, context):
        status = 'incomplete' if result.finish_reason == 'length' else 'completed'
        output = []
        if result.reasoning:
            output.append(_reasoning_item(result.reasoning, status))
        if result.content or not result.tool_calls:
            output.append(_message_item(result.content, status))
        for call in result.tool_calls:
            item = _call_item(call, status)
            if item is not None:
                output.append(item)
        return self.envelope(context, status=status, output=output, usage=_usage(result.stats))

    async def stream(self, native, context):
        """Typed SSE with final success contingent on the validated native terminal."""
        output = []
        indices = {}
        sequence = 0

        def frame(kind, **fields):
            nonlocal sequence
            value = {'type': kind, 'sequence_number': sequence, **fields}
            sequence += 1
            return f'event: {kind}\ndata: ' + json.dumps(value, ensure_ascii=False) + '\n\n'

        def response_frame(status, **fields):
            return frame('response.' + status, response=self.envelope(
                context, status=status, output=output, **fields))

        def add_text_item(kind):
            index = len(output)
            indices[kind] = index
            item = (_reasoning_item if kind == 'reasoning' else _message_item)('', 'in_progress')
            output.append(item)
            initial = {**item, 'content': []} if kind == 'message' else item
            yield frame('response.output_item.added', output_index=index, item=initial)
            if kind == 'message':
                yield frame('response.content_part.added', output_index=index, item_id=item['id'],
                            content_index=0, part=item['content'][0])

        def text_delta(kind, delta):
            if kind not in indices:
                yield from add_text_item(kind)
            index = indices[kind]
            item = output[index]
            item['content'][0]['text'] += delta
            name = 'reasoning_text' if kind == 'reasoning' else 'output_text'
            extra = {'logprobs': []} if kind == 'message' else {}
            yield frame('response.' + name + '.delta', output_index=index, item_id=item['id'],
                        content_index=0, delta=delta, **extra)

        # The response object has status in_progress for both initial events.
        yield frame('response.created', response=self.envelope(context, status='in_progress', output=output))
        yield response_frame('in_progress')
        terminal = None
        try:
            async with native.stream() as events:
                async for event in events:
                    if event.reasoning:
                        for value in text_delta('reasoning', event.reasoning):
                            yield value
                    if event.content:
                        for value in text_delta('message', event.content):
                            yield value
                    if event.terminal:
                        terminal = event
            if terminal is None:
                raise WorkerProtocolError('Native Responses stream ended without a validated terminal')
            status = 'incomplete' if terminal.finish_reason == 'length' else 'completed'
            # Translate complete tool identities only after native validation;
            # native name fragments are not necessarily standalone identities.
            functions = [_call_item(call, status) for call in terminal.tool_calls]
            functions = [item for item in functions if item is not None]
            if 'message' not in indices and not terminal.tool_calls:
                for value in add_text_item('message'):
                    yield value
            for kind, index in indices.items():
                item = output[index]
                part = item['content'][0]
                name = 'reasoning_text' if kind == 'reasoning' else 'output_text'
                extra = {'logprobs': []} if kind == 'message' else {}
                yield frame('response.' + name + '.done', output_index=index, item_id=item['id'],
                            content_index=0, text=part['text'], **extra)
                if kind == 'message':
                    yield frame('response.content_part.done', output_index=index, item_id=item['id'],
                                content_index=0, part=part)
                item['status'] = status
                yield frame('response.output_item.done', output_index=index, item=item)
            for item in functions:
                index = len(output)
                initial = {**item, 'status': 'in_progress', 'arguments': ''}
                output.append(initial)
                yield frame('response.output_item.added', output_index=index, item=initial)
                if item['arguments']:
                    yield frame('response.function_call_arguments.delta', output_index=index,
                                item_id=item['id'], delta=item['arguments'])
                if status == 'completed':
                    yield frame('response.function_call_arguments.done', output_index=index,
                                item_id=item['id'], arguments=item['arguments'], name=item['name'])
                output[index] = item
                yield frame('response.output_item.done', output_index=index, item=item)
            yield response_frame(status, usage=_usage(terminal.stats))
        except Exception as exc:
            # Disconnect/cancellation is not a successful or failed inference
            # event: asyncio.CancelledError bypasses this handler.
            error = public_error(exc, api='openai')
            for item in output:
                if item['status'] == 'in_progress':
                    item['status'] = 'incomplete'
            yield response_frame('failed', error={'code': 'server_error', 'message': error.message})
