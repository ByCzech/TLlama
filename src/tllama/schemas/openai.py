import math

from pydantic import BaseModel, ConfigDict, StrictBool, StrictFloat, StrictInt, StrictStr, Field, field_validator, model_validator
from typing import List, Optional, Any, Dict, Union

from tllama.helpers.common import normalize_keep_alive
from tllama.schemas.generation import GenerationRequest


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra='forbid')
    include_usage: StrictBool = False


class ChatMessage(BaseModel):
    role: str
    content: Optional[Union[str, List[Dict[str, Any]]]] = None
    name: Optional[str] = None

    # OpenAI tool-call conversation support.
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    # Ollama-compatible reasoning history; the native wire name is mapped later.
    reasoning: Optional[StrictStr] = None

    @model_validator(mode='before')
    @classmethod
    def normalize_reasoning_alias(cls, value):
        if isinstance(value, dict) and 'reasoning_content' in value:
            value = dict(value)
            alias = value.pop('reasoning_content')
            reasoning = value.get('reasoning')
            if reasoning is not None and alias is not None and reasoning != alias:
                raise ValueError('Conflicting message reasoning and reasoning_content')
            if reasoning is None:
                value['reasoning'] = alias
        return value

    # Deprecated OpenAI compatibility path.
    function_call: Optional[Dict[str, Any]] = None


class ChatCompletionRequest(GenerationRequest):
    model: str
    messages: List[ChatMessage]

    stream: bool = False
    # No default value on purpose. chat_completions() forwards this into
    # build_sampling_kwargs() only when it is not None, so any non-None
    # default here is indistinguishable from a client that asked for that
    # value explicitly -- it would win over a virtual model's [sampling]
    # section and over TLlama's own baseline alike, on every request, with
    # nothing a client could do about it. Every other sampling field in
    # this schema already defaults to None for the same reason.
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    seed: StrictInt | None = None
    frequency_penalty: StrictFloat | None = None
    presence_penalty: StrictFloat | None = None
    stream_options: StreamOptions | None = None
    modalities: list[StrictStr] | None = None
    audio: dict | None = None

    @model_validator(mode='after')
    def supported_output_modalities(self):
        if self.modalities not in (None, ['text']) or self.audio is not None:
            raise ValueError('Chat Completions supports text output only; use /v1/audio/speech for synthesis')
        return self

    # Ollama-compatible extension, applied to residency rather than sampling.
    keep_alive: StrictStr | StrictInt | float | None = None

    @field_validator('keep_alive', mode='before')
    @classmethod
    def valid_keep_alive(cls, value):
        if value is not None:
            if type(value) not in (str, int, float) or type(value) is float and not math.isfinite(value):
                raise ValueError('keep_alive must be a duration or finite seconds')
            normalize_keep_alive(value)
        return value

    stop: Optional[Union[str, List[str]]] = None

    # OpenAI Chat Completions supports JSON mode / structured output shapes
    response_format: Optional[Dict[str, Any]] = None

    # OpenAI tool/function calling.
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    parallel_tool_calls: Optional[StrictBool] = None

    # Deprecated OpenAI compatibility path.
    functions: Optional[List[Dict[str, Any]]] = None
    function_call: Optional[Union[str, Dict[str, Any]]] = None

    # Simple compatibility path for reasoning control
    reasoning_effort: Optional[StrictStr] = None

    # Some clients may send nested reasoning config instead
    reasoning: Optional[Dict[str, Any]] = None


class CompletionRequest(BaseModel):
    """Single text completion, optionally using the registered FIM recipe."""
    model_config = ConfigDict(extra='forbid')
    model: StrictStr = Field(min_length=1)
    prompt: StrictStr
    suffix: StrictStr | None = None
    stream: StrictBool = False
    stream_options: StreamOptions | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: StrictInt | None = Field(default=None, ge=0)
    seed: StrictInt | None = None
    frequency_penalty: StrictFloat | None = None
    presence_penalty: StrictFloat | None = None
    stop: StrictStr | list[StrictStr] | None = None
    n: StrictInt = 1
    best_of: StrictInt = 1
    echo: StrictBool = False
    logprobs: StrictInt | None = None
    keep_alive: StrictStr | StrictInt | float | None = None

    @field_validator('keep_alive', mode='before')
    @classmethod
    def valid_keep_alive(cls, value):
        return ChatCompletionRequest.valid_keep_alive(value)

    @model_validator(mode='after')
    def supported_controls(self):
        if self.n != 1 or self.best_of != 1:
            raise ValueError('Only single completions (n=1, best_of=1) are supported')
        if self.echo or self.logprobs is not None:
            raise ValueError('echo and logprobs output are not integrated')
        if self.stream_options is not None and not self.stream:
            raise ValueError('stream_options requires stream=true')
        return self
