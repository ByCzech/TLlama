"""Current repository format, definition transactions and HF publication."""

from dataclasses import replace
import json
import logging
import os
from pathlib import Path
import re
from functools import wraps
from hashlib import sha256

from tllama.config import ConfigError
from tllama.embedding_contract import dimension_declaration, embedding_contract
from tllama.helpers.gguf_import import shard_names
from tllama.helpers.gguf_metadata import read_gguf_metadata
from tllama.helpers.metadata_cache import load_metadata_cache, save_metadata_cache
from tllama.helpers.model_toml import parse_model_toml, render_model_toml, write_model_toml
from tllama.helpers.repository_files import repository_tempfile
from tllama.repository_layout import REPOSITORY_FORMAT
from tllama.repository_names import definition_path, check_portable_collisions
from tllama.repository_store import prepare_group, sync_directory
from tllama.repository_pins import temporary_directory
from tllama.repository_info import validate_group_files


MARKER = '.tllama/repository.json'
logger = logging.getLogger(__name__)
_MAX_EMBEDDING_CONFIG_BYTES = 256 * 1024


def read_format(store):
    marker = store.root / MARKER
    if marker.is_symlink():
        raise ConfigError('Repository format marker must not be a symlink.')
    if not marker.exists():
        return None
    try:
        value = json.loads(marker.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ConfigError(f'Cannot read repository format marker: {exc}') from exc
    if value != REPOSITORY_FORMAT:
        raise ConfigError('Unknown repository format; use the matching TLlama version.')
    return value


def write_json(store, relative, value):
    parent = Path(relative).parent.as_posix()
    directory = store._directory(parent)
    path = store.root / relative
    if path.is_symlink():
        raise ValueError(f'Repository metadata must not be a symlink: {relative}')
    fd, temporary = repository_tempfile(directory=directory, prefix='.repository-', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        sync_directory(directory)
    finally:
        temporary.unlink(missing_ok=True)


def ensure_format(store):
    """Initialize only an empty store. Never reinterpret legacy file names.

    A valid final marker is the offline converter's commit point: it is written
    only after all data/definition changes and cleanup. The private recovery
    journal need not be readable by the service account after an admin conversion.
    """
    with store.lock():
        if read_format(store) is None:
            if (store.root / '.tllama/migration-v2').exists():
                raise ConfigError('Repository conversion is incomplete. Keep daemons stopped and use '
                                  'tools/migrate-repository-v2.py REPOSITORY --resume.')
            for directory, directories, files in os.walk(store.root, followlinks=False):
                parent = Path(directory)
                for name in list(directories):
                    if (parent / name).is_symlink():
                        raise ConfigError('Unmarked repository has symlinked directories; inspect and convert it explicitly.')
                    if parent / name == store.root / '.tllama':
                        directories.remove(name)
                if files:
                    raise ConfigError('Legacy/nonempty repository has no format-2 marker. Stop daemons and run '
                                      'tools/migrate-repository-v2.py REPOSITORY, then --apply.')
            write_json(store, MARKER, REPOSITORY_FORMAT)
            sync_directory(store.root)
        for directory in ('Local', 'TLlama', 'HuggingFace', 'data', '.tllama/metadata-cache', '.tllama/pins'):
            store._directory(directory)
        from tllama.repository_cleanup import collect_pending
        collect_pending(store)


def repository_operation(function):
    @wraps(function)
    def operation(manager, *args, **kwargs):
        with manager.repository.lock():
            ensure_format(manager.repository)
            return function(manager, *args, **kwargs)
    return operation


def destination(manager, name):
    relative = definition_path(name)
    target = manager.models_dir / relative
    current = manager.models_dir
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError('Definition path must not contain a symlink.')
    if not target.resolve().is_relative_to(manager.repository.physical_root):
        raise ValueError('Definition must stay inside the repository.')
    paths = [path.relative_to(manager.models_dir).as_posix() for path in manager._iter_repository_toml_files()]
    check_portable_collisions([*paths, relative.as_posix()])
    return target


def require_data_reference(manager, value):
    """Public mutations only publish references to canonical managed data."""
    path = Path(value)
    if path.is_absolute() or '\\' in value or path.as_posix() != value:
        raise ValueError('Managed data references must be repository-relative POSIX paths.')
    parts = path.parts
    if (len(parts) != 3 or parts[0] != 'data' or not re.fullmatch('[0-9a-f]{64}', parts[1])
            or not re.fullmatch(r'weights(?:-00001-of-\d{5})?\.gguf', parts[2])):
        raise ValueError('Model files must reference the first file of a managed data/<sha256>/ group.')
    # Use the same resolved root as publication and origin registration.
    # A configured repository alias is valid; symlinks below it are not.
    result = manager.repository.root / path
    current = manager.repository.root
    for part in parts:
        current /= part
        if current.is_symlink():
            raise ValueError('Managed data paths must not contain symlinks.')
    if not result.resolve().is_relative_to(manager.repository.physical_root) or not result.is_file():
        raise FileNotFoundError(f'Managed data file does not exist: {value}')
    names = shard_names(result.name, read_gguf_metadata(str(result)))
    group = prepare_group([result.parent / name for name in names], cache_dir=manager.metadata_cache_dir, repository=manager.repository)
    validate_group_files(result.parent, names)
    if group.relative_paths[0].as_posix() != value:
        raise ValueError('Managed data group does not match its content address or complete file set.')
    return result


def origin_path(repo_id, filename):
    key = json.dumps([repo_id, filename], ensure_ascii=False, separators=(',', ':')).encode()
    return '.tllama/origins/' + sha256(key).hexdigest() + '.json'


def read_origin(manager, repo_id, filename):
    path = manager.repository.root / origin_path(repo_id, filename)
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError('Pull origin record must not be a symlink.')
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
        return value if isinstance(value, dict) and value.get('repo_id') == repo_id and value.get('filename') == filename else {}
    except (OSError, ValueError):
        return {}


def _hf_embedding_declaration(repo_id, files, group, directory, token, revision):
    """Optional same-directory config, pinned to the exact published weights.

    Do not guess from a model name, remote README or an unrelated base-model
    repository. Absence, lookup failure and ambiguous data leave support unknown.
    """
    try:
        contract = embedding_contract(group.metadata[0])
    except ValueError:
        # Only known pooled semantic embedding models need the extra lookup.
        return {}
    try:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi()
        commit = api.model_info(repo_id, revision=revision, token=token).sha
        if not isinstance(commit, str) or not re.fullmatch(r'[0-9a-f]{40}', commit):
            return {}
        config_name = (Path(files[0]).parent / 'config.json').as_posix()
        entries = {entry.path: entry for entry in api.get_paths_info(
            repo_id, [*files, config_name], revision=commit, token=token)}
        # A floating HF ref can change between download and lookup. Never
        # attach a declaration from a revision whose shards differ.
        if any(getattr(getattr(entries.get(name), 'lfs', None), 'sha256', None) != digest
               for name, digest in zip(files, group.digests)):
            return {}
        config = entries.get(config_name)
        size = getattr(config, 'size', None)
        if type(size) is not int or not 0 < size <= _MAX_EMBEDDING_CONFIG_BYTES or config_name in files:
            return {}
        path = Path(hf_hub_download(repo_id=repo_id, filename=config_name, revision=commit,
                                   token=token, local_dir=directory, tqdm_class=None))
        if (path.resolve() != (directory / config_name).resolve()
                or not path.resolve().is_relative_to(directory.resolve())
                or path.stat().st_size != size):
            return {}
        with path.open('rb') as handle:
            raw = handle.read(_MAX_EMBEDDING_CONFIG_BYTES + 1)
        if len(raw) != size:
            return {}
        value = json.loads(raw)
        if not isinstance(value, dict):
            return {}
        return dimension_declaration(value, full=contract.dimension)
    except Exception as exc:
        # Optional HF metadata must not turn a successfully downloaded GGUF
        # into a failed pull. In particular no positive capability is inferred
        # from a missing, invalid or inaccessible sidecar.
        logger.debug('HF embedding declaration unavailable for %s: %s', repo_id, type(exc).__name__)
        return {}


def _origin_embedding_declaration(index):
    try:
        value = index.get('embedding_declaration', {})
        return dimension_declaration(value) if isinstance(value, dict) else {}
    except ValueError:
        return {}


def _refresh_imported_embedding(spec, previous, current):
    # Treat a user-edited declaration as one unit. Do not retain a stale
    # automatic declaration on new weights, or overwrite a manual opinion.
    existing = {key: value for key, value in spec.embedding.items()
                if key != 'allow_unverified_dimensions'}
    if existing != previous or existing == current:
        return
    if 'embedding' not in spec.document:
        spec.document['embedding'] = {}
    table = spec.document['embedding']
    for key in previous:
        table.pop(key, None)
    for key, value in current.items():
        table[key] = value
    if not table:
        del spec.document['embedding']


def register_pull(manager, repo_id, filename, base, paths, metadata, digests, source_files,
                  *, embedding_declaration=None):
    """Called with the repository lock, after whole-group publication."""
    manager.repository.record_names(paths, [Path(remote).name for remote in source_files])
    relative = paths[0].relative_to(manager.repository.root).as_posix()
    index = read_origin(manager, repo_id, filename)
    warnings = []
    name = None
    from tllama.helpers.draft_metadata import group_draft_kind
    kind = group_draft_kind(metadata)
    metadata = metadata[0]
    # Role evidence covers the complete shard group, never only its head/tail.
    if kind is not None:
        model_type = 'draft'
    else:
        model_type = 'mmproj' if metadata.get('is_projector') else 'main'
    role = 'llm' if model_type == 'main' else model_type
    if len(paths) > 1:
        base = base.removesuffix(f'-00001-of-{len(paths):05d}')
    candidates = [base] + [base + f'_{number:02d}' for number in range(1, 100)]
    previous = index.get('model')
    if isinstance(previous, str) and previous in candidates:
        candidates.insert(0, previous)
    else:
        previous = None
    for candidate in dict.fromkeys(candidates):
        target = destination(manager, candidate)
        if not target.exists():
            text = (f'[{role}]\nmodel = {json.dumps(relative)}\n' if model_type != 'main'
                    else render_model_toml(relative, metadata=metadata,
                                           embedding_declaration=embedding_declaration))
            write_model_toml(target, text)
            name = candidate
            break
        spec = parse_model_toml(target.read_text(encoding='utf-8'), source=str(target))
        # The origin's still-owned binding keeps the user's manually selected
        # role, including an unrecognized helper or an old main definition.
        owned = candidate == previous and spec.primary_model == index.get('path')
        if owned:
            role = 'llm' if spec.model_type == 'main' else spec.model_type
        elif spec.model_type != model_type:
            continue
        if spec.primary_model == relative:
            name = candidate
            break
        if candidate == previous and spec.primary_model == index.get('path'):
            from tllama.repository_cleanup import remember_definition
            warnings = remember_definition(manager.repository, target)
            spec.document[role]['model'] = relative
            if role == 'llm':
                _refresh_imported_embedding(spec, _origin_embedding_declaration(index),
                                            embedding_declaration or {})
            write_model_toml(target, spec.document.as_string(), overwrite=True)
            name = candidate
            break
    if name is None:
        raise ValueError('Pull definition name and its numbered variants are already taken.')
    manager._invalidate_metadata_cache_entry(name)
    write_json(manager.repository, origin_path(repo_id, filename),
               {'repo_id': repo_id, 'filename': filename, 'model': name, 'path': relative,
                'digests': list(digests), 'files': source_files,
                **({'embedding_declaration': embedding_declaration} if embedding_declaration else {})})
    from tllama.repository_cleanup import collect_pending
    collect_pending(manager.repository, warnings=warnings)
    return {'path': str(paths[0]), 'model': name}


def pull_sync(manager, repo_id, filename, token=None, revision=None, progress=None, file_info=None,
              *, model_ext=None):
    """Stage downloads privately; publish/register under one repository lock."""
    ensure_format(manager.repository)
    from huggingface_hub import hf_hub_download
    from tllama.backend import _hf_tqdm_class_for
    from tllama.repository_names import encode_component
    parts = filename.split('/')
    if (len(repo_id.split('/')) != 2 or any(part in {'', '.', '..'} or '\\' in part
            for part in [*repo_id.split('/'), *parts])):
        raise ValueError('Invalid Hugging Face repository/file reference.')
    for part in [*repo_id.split('/'), *parts]:
        encode_component(part)
    gguf_basename = parts[-1]
    if model_ext is None:
        if not gguf_basename.lower().endswith('.gguf'):
            raise ValueError('Invalid Hugging Face repository/file reference.')
    elif gguf_basename.endswith(model_ext):
        gguf_basename = gguf_basename.removesuffix(model_ext) + '.gguf'
    else:
        raise ValueError('Hugging Face filename does not match the requested extension.')
    base = repo_id + '/' + gguf_basename[:-5]
    with manager.repository.lock():
        destination(manager, base)
    index = read_origin(manager, repo_id, filename)
    # Reuse only after checking every remote shard, not just the first one.
    if (revision is None and isinstance(index.get('files'), list) and index['files']
            and isinstance(index.get('digests'), list) and len(index['files']) == len(index['digests'])
            and all(isinstance(value, str) for value in index['files'] + index['digests'])):
        reusable = True
        for number, (remote, digest) in enumerate(zip(index['files'], index['digests'])):
            info = file_info if number == 0 and file_info is not None else manager._fetch_hf_file_info_sync(repo_id, remote, token)
            if info.status != 'found' or info.sha256 != digest:
                reusable = False
                break
        if reusable:
            with manager.repository.lock():
                group = None
                try:
                    first = require_data_reference(manager, index['path'])
                    header = read_gguf_metadata(str(first))
                    names = shard_names(first.name, header)
                    if model_ext is not None:
                        shard_names(gguf_basename, header)
                    group = prepare_group([first.parent / name for name in names], cache_dir=manager.metadata_cache_dir, repository=manager.repository)
                except (OSError, KeyError, ValueError, TypeError):
                    pass
                if group is not None and list(group.digests) == index['digests']:
                    # Preparation already inspected these headers. Enrich old
                    # optional summaries without invalidating unrelated caches.
                    for path, metadata, signature in zip(group.sources, group.metadata, group.signatures):
                        old = load_metadata_cache(manager.metadata_cache_dir, path, repository=manager.repository)
                        if metadata.get('_draft') is not None and (old or {}).get('_draft') is None:
                            save_metadata_cache(manager.metadata_cache_dir, str(path), path, metadata,
                                fingerprint={'path': path.relative_to(manager.repository.root).as_posix(),
                                             'size': signature[2], 'mtime_ns': signature[3]},
                                repository=manager.repository)
                    if progress is not None:
                        size = sum(path.stat().st_size for path in group.sources)
                        progress.set_total(size)
                        progress.add(size)
                    return register_pull(manager, repo_id, filename, base, group.sources, group.metadata,
                                         group.digests, index['files'],
                                         embedding_declaration=_origin_embedding_declaration(index))
    remote_parent = Path(filename).parent

    def remote_members(names):
        basenames = names if model_ext is None else [name[:-5] + model_ext for name in names]
        return [(remote_parent / name).as_posix() for name in basenames]

    files = [filename]
    totals = {filename: progress.snapshot()[1]} if progress is not None else {}

    def group_total():
        return sum(totals[remote] for remote in files) if all(totals.get(remote) for remote in files) else 0

    if progress is not None:
        split = re.fullmatch(r'.+-00001-of-(\d{5})\.gguf', gguf_basename)
        if split and 1 < int(split[1]) <= 2048:
            files = remote_members(shard_names(gguf_basename, {'split.count': int(split[1])}))
            progress.set_shard(1, len(files), 0)
            totals.update(manager._fetch_hf_file_sizes_sync(
                repo_id, [remote for remote in files if not totals.get(remote)], token, revision))

    class FileProgress:
        def __init__(self, remote):
            self.remote = remote

        def set_total(self, total):
            if total:
                totals[self.remote] = int(total)
                progress.set_total(group_total())

        def add(self, count):
            progress.add(count)

    with temporary_directory(manager.repository, parent='.tllama/downloads', prefix='pull-',
                             purpose='pull') as (directory, pin):
        def download(remote, number):
            if progress is not None:
                progress.set_shard(number, len(files), group_total())
            result = Path(hf_hub_download(repo_id=repo_id, filename=remote, revision=revision, token=token,
                                         local_dir=directory,
                                         tqdm_class=_hf_tqdm_class_for(FileProgress(remote)) if progress is not None else None))
            if result.resolve() != (directory / remote).resolve() or not result.resolve().is_relative_to(directory.resolve()):
                raise ValueError('HF downloader returned a path outside its owned staging directory.')
            if progress is not None:
                if not totals.get(remote):
                    totals[remote] = result.stat().st_size
                progress.set_total(group_total())
            return result
        first = download(filename, 1)
        names = shard_names(gguf_basename, read_gguf_metadata(str(first)))
        # Only the GGUF header determines which files may be published.
        files = remote_members(names)
        sources = [first] + [download(remote, number) for number, remote in enumerate(files[1:], 2)]
        if progress is not None:
            progress.set_shard(len(files), len(files), group_total())
        group = prepare_group(sources, names=names)
        # Validation uses conventional shard names. Record the literal remote
        # basenames when publishing the weights and their provenance.
        group = replace(group, names=tuple(Path(remote).name for remote in files))
        declaration = _hf_embedding_declaration(repo_id, files, group, directory, token, revision)
        with manager.repository.lock():
            pin.update(groups=[group.relative_paths[0].parts[1]])
            paths = manager.repository.publish(group, link_owned=True)
            return register_pull(manager, repo_id, filename, base, paths, group.metadata, group.digests, files,
                                 embedding_declaration=declaration)
