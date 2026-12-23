"""The supported stateless subset of the OpenAI Responses request."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr, model_validator


class ResponseReasoning(BaseModel):
    model_config = ConfigDict(extra='forbid')
    effort: StrictStr | None = None
    summary: StrictStr | None = None
    generate_summary: StrictStr | None = None

    @model_validator(mode='after')
    def supported_summary(self):
        if self.summary is not None or self.generate_summary is not None:
            raise ValueError('Reasoning summaries are not integrated; local reasoning text is returned separately')
        return self


class ResponseText(BaseModel):
    model_config = ConfigDict(extra='forbid')
    format: dict | None = None
    verbosity: StrictStr | None = None

    @model_validator(mode='after')
    def supported_verbosity(self):
        if self.verbosity is not None:
            raise ValueError('text.verbosity is not integrated')
        return self


class ResponsesRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    model: StrictStr = Field(min_length=1)
    input: StrictStr | list[dict]
    instructions: StrictStr | None = None
    temperature: StrictFloat | None = None
    top_p: StrictFloat | None = None
    max_output_tokens: StrictInt | None = Field(default=None, ge=1)
    text: ResponseText | None = None
    reasoning: ResponseReasoning | None = None
    metadata: dict[StrictStr, StrictStr] | None = None
    store: StrictBool = False
    background: StrictBool = False
    previous_response_id: StrictStr | None = None
    conversation: StrictStr | dict | None = None
    truncation: Literal['auto', 'disabled'] = 'disabled'
    include: list[StrictStr] | None = None
    stream: StrictBool = False
    tools: list[dict] | None = None
    tool_choice: StrictStr | dict | None = None
    parallel_tool_calls: StrictBool | None = None

    @model_validator(mode='after')
    def stateless_only(self):
        if self.store or self.background or self.previous_response_id is not None or self.conversation is not None:
            raise ValueError('Only stateless Responses is supported: provide the history in input and use store=false')
        if self.truncation != 'disabled':
            raise ValueError('Automatic truncation is not integrated')
        if self.include:
            raise ValueError('Responses include extensions (including encrypted reasoning) are not integrated')
        if self.stream:
            raise ValueError('Responses streaming is not integrated yet')
        if self.tools or self.tool_choice not in (None, 'none', 'auto') or self.parallel_tool_calls is not None:
            raise ValueError('Responses function tools are not integrated yet')
        return self
