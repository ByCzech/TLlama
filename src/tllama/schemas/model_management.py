"""Explicit local model-definition operations, independent of inference options."""

from typing import Any, Annotated

from pydantic import BaseModel, ConfigDict, StrictBool, StrictStr, Field, field_validator, model_validator


class ModelReferenceRequest(BaseModel):
    # Keep ignored extension fields; each route owns its historical alias order.
    name: StrictStr | None = None
    model: StrictStr | None = None


class DeleteRequest(ModelReferenceRequest):
    remove_unused_helpers: StrictBool = False


class ShowRequest(ModelReferenceRequest):
    runner: StrictStr | None = None
    verbose: StrictBool | None = False


class PullRequest(ModelReferenceRequest):
    model_ext: StrictStr | None = None
    runner: StrictStr | None = None
    username: StrictStr | None = None
    password: StrictStr | None = None
    stream: StrictBool | None = True


class CopyRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    source: StrictStr = Field(min_length=1)
    destination: StrictStr = Field(min_length=1)
    force: StrictBool = False
    mmproj: StrictStr | None = Field(default=None, min_length=1)
    draft: StrictStr | None = Field(default=None, min_length=1)

    @field_validator('mmproj', 'draft')
    @classmethod
    def helper_reference(cls, value):
        # Omission preserves the source role; explicit null is not detach.
        if value is None:
            raise ValueError('A helper name must not be null; omit the field to preserve the source binding.')
        from tllama.helpers.model_toml import validate_definition_name
        validate_definition_name(value)
        return value


class UploadedFile(BaseModel):
    model_config = ConfigDict(extra='forbid')
    digest: StrictStr = Field(pattern=r'^sha256:[0-9a-f]{64}$')
    filename: StrictStr = Field(min_length=1, max_length=255)


class CreateRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    model: StrictStr = Field(min_length=1)
    definition: StrictStr = Field(min_length=1, max_length=2 * 1024 * 1024)
    uploads: dict[str, list[UploadedFile]] = Field(default_factory=dict)
    force: StrictBool = False
    dry_run: StrictBool = False

    parameters: dict[str, Any] = Field(default_factory=dict)


BlobDigest = Annotated[StrictStr, Field(pattern=r'^sha256:[0-9a-f]{64}$')]


class StructuredCreateRequest(BaseModel):
    """Supported Ollama subset. Unknown features never turn into no-ops."""
    model_config = ConfigDict(extra='forbid', populate_by_name=True)
    model: StrictStr = Field(min_length=1)
    from_: StrictStr | None = Field(default=None, alias='from', min_length=1)
    files: dict[str, BlobDigest] | None = None
    draft_files: dict[str, BlobDigest] | None = None
    adapters: dict[str, BlobDigest] | None = None
    parameters: dict[str, Any] | None = None
    system: StrictStr | None = None
    stream: StrictBool = True
    force: StrictBool = False

    @model_validator(mode='after')
    def require_source(self):
        if (self.from_ is None) == (not self.files):
            raise ValueError("Structured create requires exactly one source: local 'from' or GGUF 'files'.")
        if self.files is not None and not self.files:
            raise ValueError("files must not be empty.")
        if self.draft_files is not None and not self.draft_files:
            raise ValueError("draft_files must not be empty.")
        if self.adapters is not None and len(self.adapters) != 1:
            raise ValueError("Only one GGUF LoRA adapter is supported.")
        return self
