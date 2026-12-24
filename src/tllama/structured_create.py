"""Translate the supported Ollama create subset into the TLlama publication path."""

import re
import tomlkit

from tllama.helpers.draft_metadata import group_draft_kind
from tllama.helpers.model_toml import parse_model_toml
from tllama.model_definitions import create_definition, definition_path, prepare_upload_group
from tllama.repository_runtime import repository_operation
from tllama.schemas.model_management import UploadedFile


def _groups(files):
    """Group by shard name, then verify every group against GGUF metadata."""
    if len(files) > 6144:
        raise ValueError("Too many GGUF files.")
    groups = {}
    for filename, digest in sorted(files.items()):
        member = UploadedFile(filename=filename, digest=digest)
        match = re.fullmatch(r'(.+)-(\d{5})-of-(\d{5})\.gguf', filename)
        key = (match[1], match[3]) if match else (filename,)
        groups.setdefault(key, []).append(member)
    return groups.values()


def _role(group):
    raw = group.metadata[0].get('metadata_raw', {})
    if raw.get('general.type') == 'adapter' or 'adapter.type' in raw:
        raise ValueError("LoRA adapter belongs in 'adapters', not 'files'.")
    if all(item.get('is_projector') for item in group.metadata):
        return 'mmproj'
    if any(item.get('is_projector') for item in group.metadata):
        raise ValueError('Mixed GGUF roles in one group.')
    if group_draft_kind(group.metadata) is not None:
        return 'draft'
    return 'llm'


@repository_operation
def create_structured_definition(manager, request):
    target = definition_path(manager, request.model)
    if target.exists() and not request.force:
        raise FileExistsError('Destination already exists.')
    if request.from_ is not None:
        source = definition_path(manager, request.from_)
        try:
            with source.open('r', encoding='utf-8', newline='') as handle:
                text = handle.read(2 * 1024 * 1024 + 1)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Local TLlama model {request.from_!r} not found. "
                "'from' requires an existing local model; Ollama registry imports are not supported."
            ) from exc
        spec = parse_model_toml(text)
        if any(source is not None for _, _, source in spec.components):
            raise ValueError("Source must be an imported local model definition.")
        doc = spec.document
    else:
        doc = tomlkit.document()

    uploads, prepared = {}, {}
    for files, required_role in ((request.files or {}, None), (request.draft_files or {}, 'draft')):
        for members in _groups(files):
            group, existing = prepare_upload_group(manager, members)
            role = _role(group)
            if required_role is not None and role != required_role:
                raise ValueError(f'{required_role}_files must contain a supported {required_role} GGUF.')
            if role in uploads:
                raise ValueError(f'Multiple independent GGUF groups for [{role}].')
            uploads[role] = members
            prepared[role] = group, existing
            if role not in doc:
                doc[role] = {}
            doc[role].pop('model', None)
            doc[role]['from'] = members[0].filename

    if 'draft' in prepared and 'llm' in doc:
        kind = group_draft_kind(prepared['draft'][0].metadata)
        if kind not in ('mtp', 'dflash'):
            raise ValueError(f'Unsupported active draft kind: {kind}')
        if 'runtime' not in doc:
            doc['runtime'] = {}
        # The attached helper establishes the default strategy; explicit
        # create parameters can override it, including disabling speculation.
        doc['runtime']['spec_type'] = 'draft-' + kind

    adapter = None
    if request.adapters:
        if any(key in (request.parameters or {}) for key in ('lora_path', 'runtime.lora_path')):
            raise ValueError("Specify either adapters or lora_path, not both.")
        members, = _groups(request.adapters)
        adapter = prepare_upload_group(manager, members)
        raw = adapter[0].metadata[0].get('metadata_raw', {})
        if raw.get('general.type') == 'adapter' and 'adapter.type' not in raw:
            # Older metadata caches did not retain adapter.type. Inspect just
            # this verified group instead of invalidating the whole repository.
            from tllama.helpers.gguf_metadata import read_gguf_metadata
            raw = read_gguf_metadata(str(adapter[0].sources[0]))
        if raw.get('general.type') != 'adapter' or raw.get('adapter.type') != 'lora':
            raise ValueError('adapters requires a GGUF LoRA adapter.')

    if request.system is not None:
        if 'system' not in doc:
            doc['system'] = {}
        doc['system']['prompt'] = request.system
    return create_definition(manager, request.model, doc.as_string(), uploads,
                             force=request.force, parameters=request.parameters,
                             _prepared=prepared, _adapter=adapter)
