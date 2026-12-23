"""Anthropic Messages adaptation over the shared native chat contract."""

from dataclasses import dataclass

from tllama.native_requests import openai_sampling_options, prepare_chat
from tllama.schemas.openai import ChatCompletionRequest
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
        parts, thinking = [], []
        for block in content:
            if not isinstance(block, dict):
                raise ValueError('Messages content block must be an object')
            kind = block.get('type')
            if kind == 'text':
                parts.append({'type': 'text', 'text': _text_block(block)})
            elif kind == 'image' and role == 'user':
                parts.append(_image_block(block))
            elif kind == 'thinking' and role == 'assistant':
                thinking.append(_thinking_block(block))
            else:
                raise ValueError(f'Unsupported Messages content block: {kind!r}')
        mapped = {'role': role, 'content': parts or ''}
        if thinking:
            mapped['reasoning'] = ''.join(thinking)
        result.append(mapped)
    if result[-1]['role'] != 'user':
        raise ValueError('Assistant prefill is not integrated; the last message must be a user turn')
    return result


def chat_request(request):
    thinking = request.thinking
    effort = request.output_config.effort if request.output_config else None
    if thinking and thinking.type == 'disabled' and effort is not None:
        raise ValueError('output_config.effort conflicts with disabled thinking')
    think = effort if effort is not None else (thinking.type != 'disabled' if thinking else None)
    return MessagesChatRequest(
        model=request.model, messages=_messages(request),
        stream=request.stream, temperature=request.temperature, top_p=request.top_p,
        max_tokens=request.max_tokens, stop=request.stop_sequences,
        think=think, budget_tokens=thinking.budget_tokens if thinking else None,
        top_k=request.top_k,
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
    return {'stop': 'end_turn', 'length': 'max_tokens'}[result.finish_reason]


@dataclass
class MessagesReply:
    request: object

    def envelope(self, context, *, content, stop_reason=None, usage=None):
        return {'id': 'msg_' + context.completion_id.removeprefix('chatcmpl-'),
                'type': 'message', 'role': 'assistant', 'model': self.request.model,
                'content': content, 'stop_reason': stop_reason, 'stop_sequence': None, 'usage': usage}

    def result(self, result, context):
        if result.tool_calls or result.finish_reason == 'tool_calls':
            raise WorkerProtocolError('Unexpected native tool calls')
        content = []
        if result.reasoning:
            # Raw local reasoning, not a Claude-signed thought or summary.
            content.append({'type': 'thinking', 'thinking': result.reasoning, 'signature': ''})
        if result.content or not content:
            content.append({'type': 'text', 'text': result.content})
        return self.envelope(context, content=content, stop_reason=_stop_reason(result),
                             usage=_usage(result.stats))
