"""Supported stateless Anthropic Messages request subset."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr, model_validator


class ThinkingConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    type: Literal['enabled', 'disabled', 'adaptive']
    budget_tokens: StrictInt | None = Field(default=None, ge=1024, lt=2**31)

    @model_validator(mode='after')
    def budget_matches_type(self):
        if (self.budget_tokens is not None) != (self.type == 'enabled'):
            raise ValueError('thinking.budget_tokens is required only with thinking.type=enabled')
        return self


class OutputConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    effort: Literal['low', 'medium', 'high', 'xhigh', 'max'] | None = None


class MessagesInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    model: StrictStr = Field(min_length=1)
    messages: list[dict] = Field(min_length=1)
    system: StrictStr | list[dict] | None = None
    thinking: ThinkingConfig | None = None
    output_config: OutputConfig | None = None
    tools: list[dict] | None = None
    tool_choice: dict | None = None

    @model_validator(mode='after')
    def supported_tools(self):
        if self.tools or self.tool_choice is not None:
            raise ValueError('Messages tools are not integrated yet')
        return self


class MessagesRequest(MessagesInput):
    max_tokens: StrictInt = Field(ge=1, lt=2**31)
    temperature: StrictFloat | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    top_p: StrictFloat | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    top_k: StrictInt | None = Field(default=None, ge=0, lt=2**31)
    stop_sequences: list[StrictStr] | None = None
    stream: StrictBool = False
    metadata: dict[StrictStr, StrictStr] | None = None

    @model_validator(mode='after')
    def supported_controls(self):
        if self.stream:
            raise ValueError('Messages streaming is not integrated yet')
        if self.stop_sequences is not None and any(not item for item in self.stop_sequences):
            raise ValueError('stop_sequences must be nonempty strings')
        if self.thinking and self.thinking.budget_tokens is not None and self.thinking.budget_tokens >= self.max_tokens:
            raise ValueError('thinking.budget_tokens must be less than max_tokens')
        if self.metadata and self.metadata.keys() - {'user_id'}:
            raise ValueError('Only metadata.user_id is supported')
        return self
