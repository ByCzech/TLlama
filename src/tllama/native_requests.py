"""Prepare text and inline media chat payloads from a lease's resolved configuration.

No model lookup, transport, prompt rendering or public route selection occurs
here. Generate route selection and live media capability checks live in
native_routes.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Mapping, Literal

from tllama.helpers.chat import build_think_kwargs_ex, apply_default_system_prompt
from tllama.helpers.common import validate_format
from tllama.helpers.reasoning_split import detect_reasoning_format
from tllama.helpers.thinking import select_openai_think, thinking_profile
from tllama.native_config import ResolvedWorkerConfig, build_native_sampling, _plain
from tllama.native_params import freeze_values
from tllama.native_tool_input import tool_options, tool_history
from tllama.helpers.vision import normalize_image_content_parts, to_image_data_url
from tllama.audio_input import ChatAudioBudget


class UnsupportedNativeInput(ValueError):
    """An input whose native public mapping has not been implemented yet."""


def _json_copy(value):
    try:
        return json.loads(json.dumps(_plain(value), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("Native request data must contain finite JSON values") from exc


@dataclass(frozen=True)
class NativeRequest:
    kind: Literal["chat", "completion"]
    payload: Mapping
    reasoning_format: str = "none"

    def __post_init__(self):
        if self.kind not in {"chat", "completion"}:
            raise ValueError("Native request kind must be chat or completion")
        if self.reasoning_format not in {"none", "granite", "think_prefill", "gemma_channel", "gpt_oss_channel", "think_prefix"}:
            raise ValueError("Unknown reasoning format")
        if not isinstance(self.payload, Mapping):
            raise ValueError("Native request payload must be an object")
        object.__setattr__(self, "payload", freeze_values(_json_copy(self.payload)))

    def body(self):
        return _plain(self.payload)


def normalize_chat_input(messages, *, tool_api="ollama"):
    """Validate text/inline media before admission, preserving all media order."""
    result = []
    audio_budget = ChatAudioBudget()
    allowed_parts = {'text', 'image_url', 'input_audio'} if tool_api == 'openai' else {'text', 'image_url'}
    for message in messages:
        value = message.model_dump(exclude_none=True) if hasattr(message, "model_dump") else dict(message)
        if value.get("function_call") is not None or value.get("role") == "function":
            raise UnsupportedNativeInput("Deprecated function-call history needs an explicit native mapping")
        content = value.get("content")
        if isinstance(content, list):
            if any(not isinstance(part, dict) or not isinstance(part.get("type"), str)
                   or part["type"] not in allowed_parts for part in content):
                raise UnsupportedNativeInput("Unsupported chat content part")
            if any(part['type'] == 'text' and not isinstance(part.get("text"), str) for part in content):
                raise ValueError("Text content parts need string text")
            if any(part["type"] == "input_audio" for part in content):
                if value.get("role") != "user":
                    raise UnsupportedNativeInput("input_audio is supported only in user messages")
                content = [audio_budget.normalize(part) if part["type"] == "input_audio" else part
                           for part in content]
            content = normalize_image_content_parts(content)
        elif content is None:
            content = ""
        if not isinstance(content, (str, list)) or not isinstance(value.get("role"), str):
            raise ValueError("Chat messages need a string role and text or inline media content")
        images = value.get('images') or []
        if not isinstance(images, list) or any(not isinstance(image, str) for image in images):
            raise ValueError('Message images must be an array of base64 strings')
        if images:
            content = [{'type':'text', 'text':content}] if isinstance(content, str) else content
            content = content + [{'type':'image_url', 'image_url':{'url':to_image_data_url(image)}} for image in images]
        elif isinstance(content, list) and all(part['type'] == 'text' for part in content):
            content = ''.join(part['text'] for part in content)
        normalized = {"role": value["role"], "content": content}
        for key in ("name", "tool_call_id", "tool_calls", "reasoning_content"):
            if key in value:
                normalized[key] = value[key]
        if tool_api == "openai" and value.get("reasoning") is not None:
            # Public aliases have already become one ChatMessage.reasoning.
            # The pinned native server still expects reasoning_content.
            normalized["reasoning_content"] = value["reasoning"]
        if "tool_calls" in normalized:
            calls = normalized["tool_calls"]
            if not isinstance(calls, list) or any(not isinstance(call, dict) for call in calls):
                raise ValueError("tool_calls must be an array of objects")
            # Ollama's call objects need not carry OpenAI's type discriminator.
            normalized["tool_calls"] = [{"type": "function", **call} for call in calls]
        if value.get("tool_name") is not None:
            if value.get("name") is not None and value['name'] != value['tool_name']:
                raise ValueError("Conflicting tool result name and tool_name")
            normalized["name"] = value["tool_name"]
        if value.get("thinking") is not None:
            normalized["reasoning_content"] = value["thinking"]
        result.append(normalized)
    return tool_history(_json_copy(result), api=tool_api)


def _chat_messages(messages, resolved, normalized_messages=None, *, tool_api="ollama"):
    result = normalize_chat_input(messages, tool_api=tool_api) if normalized_messages is None else _json_copy(normalized_messages)
    # Presence, including an explicit empty system message, wins over TOML.
    return apply_default_system_prompt(result, {"default_system_prompt": resolved.system_prompt})


def _think_payload(think, metadata_info=None):
    if think is not None and type(think) not in (bool, str):
        raise ValueError("think must be a boolean, string or None")
    aliases = build_think_kwargs_ex(think, metadata_info)
    effort = aliases.pop("reasoning_effort", None)
    profile = thinking_profile(metadata_info)
    if effort is not None and profile is not None and profile.native_template_effort:
        # The .3 runtime erases top-level "none" during native preprocessing.
        # Passing the effort as a template kwarg also works on .4.
        aliases["reasoning_effort"] = effort
        effort = None
    body = {"chat_template_kwargs": aliases} if aliases else {}
    if effort is not None:
        body["reasoning_effort"] = effort
    return body


def _response_format(value):
    if not isinstance(value, dict):
        raise ValueError("response_format must be an object")
    kind = value.get("type")
    if kind not in {"text", "json_object", "json_schema"}:
        raise ValueError("response_format type must be text, json_object or json_schema")
    if kind == "json_object" and "schema" in value and not isinstance(value["schema"], dict):
        raise ValueError("response_format.schema must be an object")
    if kind == "json_schema":
        wrapper = value.get("json_schema")
        if not isinstance(wrapper, dict) or not isinstance(wrapper.get("schema"), dict):
            raise ValueError("response_format.json_schema.schema must be an object")
    return _json_copy(value)


def _chat_metadata(metadata_info, resolved, tools):
    reasoning_metadata = {**(metadata_info or {})}
    if resolved.launch.template:
        reasoning_metadata['template'] = resolved.launch.template
    elif tools and reasoning_metadata.get('tool_template'):
        reasoning_metadata['template'] = reasoning_metadata['tool_template']
    return reasoning_metadata


def reasoning_budget_tokens(options):
    key = "reasoning_budget_tokens"
    if key not in options:
        return None
    budget = options[key]
    if type(budget) is not int or not -1 <= budget < 2**31:
        raise ValueError(f"{key} must be an integer from -1 to 2147483647")
    return budget


def prepare_chat(messages, opts, *, resolved: ResolvedWorkerConfig, metadata_info=None,
                 think=None, response_format=None, tools=None, tool_choice=None,
                 parallel_tool_calls=None, normalized_messages=None, tool_api="ollama") -> NativeRequest:
    tools, tool_choice = tool_options(tools, tool_choice, parallel_tool_calls)
    reasoning_metadata = _chat_metadata(metadata_info, resolved, tools)
    body = build_native_sampling(opts or {}, metadata_info, resolved=resolved)
    body.update({"messages": _chat_messages(messages, resolved, normalized_messages, tool_api=tool_api),
                 "reasoning_format": "deepseek"})  # Structured fields, never legacy reasoning-in-content.
    body.update(_think_payload(think, reasoning_metadata))
    budget = reasoning_budget_tokens(opts or {})
    if budget is not None:
        body["reasoning_budget_tokens"] = budget
    if response_format is not None:
        body["response_format"] = _response_format(response_format)
    for name, value in {"tools": tools, "tool_choice": tool_choice,
                        "parallel_tool_calls": parallel_tool_calls}.items():
        if value is not None:
            body[name] = value
    return NativeRequest("chat", body, detect_reasoning_format(reasoning_metadata))


def _ollama_response_format(value):
    validate_format(value)
    if value == "json":
        return {"type": "json_object"}
    if isinstance(value, dict):
        return {"type": "json_object", "schema": value}
    return None


def prepare_ollama_chat(request, *, resolved: ResolvedWorkerConfig, metadata_info=None, normalized_messages=None):
    return prepare_chat(request.messages, request.options, resolved=resolved, metadata_info=metadata_info,
                        think=request.think, response_format=_ollama_response_format(request.format), tools=request.tools,
                        normalized_messages=normalized_messages)


def prepare_ollama_generate_chat(request, *, resolved: ResolvedWorkerConfig, metadata_info=None, normalized_messages):
    return prepare_chat([], request.options, resolved=resolved, metadata_info=metadata_info,
                        think=request.think, response_format=_ollama_response_format(request.format),
                        normalized_messages=normalized_messages)


def openai_sampling_options(request):
    return {name: value for name, value in {
        "temperature": request.temperature, "top_p": request.top_p,
        "num_predict": request.max_tokens, "stop": request.stop,
        "seed": request.seed, "frequency_penalty": request.frequency_penalty,
        "presence_penalty": request.presence_penalty,
    }.items() if value is not None}


def prepare_openai_chat(request, *, resolved: ResolvedWorkerConfig, metadata_info=None, normalized_messages=None,
                        think_override=None):
    # Do not silently send names which the pinned native parser ignores.
    if request.functions is not None or request.function_call is not None:
        raise UnsupportedNativeInput("Deprecated functions/function_call needs an explicit native mapping; use tools/tool_choice")
    opts = openai_sampling_options(request)
    thinking_metadata = _chat_metadata(metadata_info, resolved, request.tools)
    effort = select_openai_think(request, thinking_metadata, think_override=think_override)
    return prepare_chat(request.messages, opts, resolved=resolved, metadata_info=metadata_info,
                        think=effort, response_format=request.response_format, tools=request.tools,
                        tool_choice=request.tool_choice, parallel_tool_calls=request.parallel_tool_calls,
                        normalized_messages=normalized_messages, tool_api="openai")


def prepare_completion(prompt: str, opts, *, resolved: ResolvedWorkerConfig, metadata_info=None,
                       format_value=None, reasoning_format="none"):
    """Accept already-rendered or raw text; do not invent template/FIM policy."""
    if not isinstance(prompt, str):
        raise ValueError("Completion prompt must be a string")
    if reasoning_budget_tokens(opts or {}) is not None:
        raise UnsupportedNativeInput("reasoning_budget_tokens requires native chat; use /api/chat")
    validate_format(format_value)
    body = build_native_sampling(opts or {}, metadata_info, resolved=resolved)
    body["prompt"] = prompt
    if format_value == "json":
        body["json_schema"] = {"type": "object"}
    elif isinstance(format_value, dict):
        body["json_schema"] = format_value
    return NativeRequest("completion", body, reasoning_format)
