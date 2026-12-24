"""Publish model definitions while keeping shared weights and comments intact."""

from dataclasses import replace
from tllama.helpers.model_toml import parse_model_toml, write_model_toml
from tllama.repository_store import prepare_group
from tllama.repository_runtime import destination, require_data_reference, repository_operation
from tllama.model_uploads import blob_path, verified_blob
from tllama.helpers.gguf_import import shard_names
from tllama.helpers.metadata_cache import build_model_file_fingerprint
from tllama.repository_cleanup import remember_definition, collect_pending
from tllama.helpers.draft_metadata import group_draft_kind


def definition_path(manager, name):
    return destination(manager, name)


def validate_definition(manager, text):
    spec = parse_model_toml(text)
    for section, model, source in spec.components:
        if source is not None:
            raise ValueError(f'[{section}].from must be uploaded with create before publication.')
        if model is not None:
            path = require_data_reference(manager, model)
            if not path.is_file():
                raise FileNotFoundError(f'[{section}].model does not name an existing repository file: {model}')
    if 'lora_path' in spec.runtime:
        require_data_reference(manager, spec.runtime['lora_path'])
    return spec


def _attach_helpers(manager, text, helpers):
    spec = parse_model_toml(text)
    if spec.model_type != 'main':
        raise ValueError('Attaching helpers requires a main model source.')
    for role, name in helpers.items():
        helper_path = definition_path(manager, name)
        helper_text = helper_path.read_text(encoding='utf-8')
        helper = parse_model_toml(helper_text, source=str(helper_path))
        if helper.model_type != role:
            raise ValueError(f"'{name}' is a {helper.model_type} definition, not a {role} helper.")
        if helper.primary_model is None:
            raise ValueError(f"'{name}' has not been imported; create it before attachment.")
        if role not in spec.document:
            spec.document[role] = {}
        table = spec.document[role]
        table.pop('from', None)
        table['model'] = helper.primary_model
    changed = spec.document.as_string()
    if '\r\n' in text:
        changed = changed.replace('\r\n', '\n').replace('\n', '\r\n')
    final = validate_definition(manager, changed)
    # Check known roles without inventing target/draft compatibility from
    # filenames or guessed metadata. The native loader qualifies the pair.
    for role, model, source in final.components:
        if model is not None:
            path = manager.repository.root / model  # Validated managed reference above.
            metadata = manager._read_metadata_for_path(path)
            if bool(metadata.get('is_projector')) != (role == 'mmproj'):
                raise ValueError(f'[{role}].model points at incompatible projector/model weights.')
    return changed


@repository_operation
def copy_definition(manager, source, destination, *, force=False, mmproj=None, draft=None):
    source_path = definition_path(manager, source)
    target = definition_path(manager, destination)
    if source_path.resolve() == target.resolve():
        raise ValueError('Source and destination name the same definition.')
    with source_path.open('r', encoding='utf-8', newline='') as source_file:
        text = source_file.read()
    helpers = {role: name for role, name in (('mmproj', mmproj), ('draft', draft)) if name is not None}
    if helpers:
        text = _attach_helpers(manager, text, helpers)
    else:
        validate_definition(manager, text)
    warnings = remember_definition(manager.repository, target) if force else []
    write_model_toml(target, text, overwrite=force)
    manager._invalidate_metadata_cache_entry(destination)
    result = {'status': 'success', 'source': source, 'destination': destination}
    cleanup = collect_pending(manager.repository, warnings=warnings)
    if any(cleanup.values()):
        result['cleanup'] = cleanup
    return result


def prepare_upload_group(manager, files):
    """Prepare a verified complete group without publishing it."""
    from tllama.repository_blobs import published_group, verify_file
    if not 1 <= len(files) <= 2048:
        raise ValueError('An upload group requires 1..2048 files.')
    names = [item.filename for item in files]
    if any('/' in item or '\\' in item or any(ord(c) < 32 for c in item)
           or item in {'.', '..'} or not item.lower().endswith('.gguf') for item in names):
        raise ValueError('Upload filenames must be plain GGUF basenames.')
    staged = [blob_path(manager, item.digest) for item in files]
    group = published_group(manager.repository, [item.digest[7:] for item in files])
    if group is not None:
        if names != shard_names(names[0], {'split.count': len(files), 'split.no': 0}):
            raise ValueError('Import does not contain the complete ordered GGUF shard set.')
        group = replace(group, names=tuple(names))
        existing = True
    else:
        verified = [verify_file(manager.repository, path, item.digest[7:]) if path.is_file()
                    else verified_blob(manager, item.digest) for path, item in zip(staged, files)]
        blobs = [path for path, fingerprint in verified]
        fingerprints = [fingerprint for path, fingerprint in verified]
        group = prepare_group(blobs, names=names, cache_dir=manager.metadata_cache_dir,
                              repository=manager.repository)
        if fingerprints != [build_model_file_fingerprint(path, repository=manager.repository) for path in blobs]:
            raise ValueError('Uploaded files changed during header inspection.')
        existing = False
    if tuple(item.digest[7:] for item in files) != group.digests:
        raise ValueError('Uploaded content does not match its declared digests.')
    return group, existing


@repository_operation
def create_definition(manager, name, text, uploads, *, force=False, dry_run=False,
                      parameters=None, _prepared=None, _adapter=None):
    from tllama.repository_blobs import remove_published_uploads
    from tllama.create_parameters import apply_create_parameters
    if len(text.encode('utf-8')) > 2 * 1024 * 1024:
        raise ValueError('TOML definition exceeds the 2 MiB limit.')
    target = definition_path(manager, name)
    if target.exists() and not force:
        raise FileExistsError('Destination already exists.')
    if parameters:
        text = apply_create_parameters(text, parameters,
            default_strategy=manager.config.runtime_overrides.get('spec_type'))
    if len(text.encode('utf-8')) > 2 * 1024 * 1024:
        raise ValueError('TOML definition exceeds the 2 MiB limit.')
    spec = parse_model_toml(text)
    for section, model, source in spec.components:
        if source is None and model is not None:
            require_data_reference(manager, model)
    if 'lora_path' in spec.runtime and _adapter is None:
        require_data_reference(manager, spec.runtime['lora_path'])
    if dry_run:
        if uploads:
            raise ValueError('Preflight checks definition/name/existing references; do not supply uploads.')
        return {'status': 'ready', 'model': name}
    expected = {section for section, model, source in spec.components
                if source is not None}
    if set(uploads) != expected:
        raise ValueError('Uploads must match exactly the [llm]/[mmproj]/[draft] sections containing from.')
    groups = []
    existing_groups = []
    for section, files in uploads.items():
        group, existing = (_prepared or {}).get(section) or prepare_upload_group(manager, files)
        (existing_groups if existing else groups).append(group)
        # Only registered blobs are read. from is a client-side path and
        # must never grant an HTTP caller server filesystem access.
        table = spec.document[section]
        table['from'] = group.relative_paths[0].as_posix()
        table['model'] = table.pop('from')
        if section == 'llm' and group_draft_kind(group.metadata) is not None:
            if set(spec.document) != {'llm'}:
                raise ValueError('A standalone prediction helper requires [draft] without main-model settings')
            spec.document['draft'] = spec.document.pop('llm')
    if _adapter is not None:
        group, existing = _adapter
        if spec.model_type != 'main':
            raise ValueError('A LoRA adapter requires a main model.')
        if 'runtime' not in spec.document:
            spec.document['runtime'] = {}
        spec.document['runtime']['lora_path'] = group.relative_paths[0].as_posix()
        (existing_groups if existing else groups).append(group)
    if groups or existing_groups:
        text = spec.document.as_string()
        parse_model_toml(text)
    for group in groups:
        manager.repository.publish(group, link_owned=True)
    for group in existing_groups:
        manager.repository._check_sources(group)
        manager.repository.record_names(group.sources, group.names)
    validate_definition(manager, text)
    warnings = remember_definition(manager.repository, target) if force else []
    write_model_toml(target, text, overwrite=force)
    manager._invalidate_metadata_cache_entry(name)
    result = {'status': 'success', 'model': name}
    warnings.extend(remove_published_uploads(manager.repository))
    cleanup = collect_pending(manager.repository, warnings=warnings)
    if any(cleanup.values()):
        result['cleanup'] = cleanup
    return result
