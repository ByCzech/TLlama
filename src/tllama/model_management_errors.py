"""Guidance for the existing, deliberately different model-management contracts."""

CREATE_HINT = (
    "TLlama /api/create accepts a TLlama TOML string in 'definition' with an "
    "optional 'uploads' map, or the supported Ollama structured create subset "
    "with a local 'from' or GGUF 'files' source. Modelfile text, registry imports "
    "and unsupported fields are not accepted. Use tllama create MODEL --file model.toml with a TLlama daemon."
)

PULL_HINT = (
    "TLlama /api/pull downloads Hugging Face GGUF files using "
    "'namespace/repository/path/to/file[.gguf]'; it does not pull Ollama registry "
    "tags or accept Hugging Face browser URLs. When using an Ollama daemon, "
    "use an Ollama registry model name instead."
)


def with_contract_hint(error, hint):
    message = str(error)
    return message if hint in message else f'{message} {hint}'


def with_contract_hint(message, hint):
    """Retain the specific failure and avoid repeating server-side guidance."""
    message = str(message)
    return message if hint in message else f'{message} {hint}'
