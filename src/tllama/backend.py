import time
import asyncio
import logging
import threading
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from concurrent.futures import Future
import itertools
import json
import errno

from dataclasses import dataclass, replace
import os
import stat
from pathlib import Path
from hashlib import sha256

from typing import Dict, Optional, Any, List, Mapping

from tllama.config import BackendConfig, ConfigError
from tllama.daemon_config import current_daemon_config, load_daemon_config
from tllama.helpers.common import normalize_keep_alive
from tllama.helpers.gguf_metadata import read_gguf_metadata, build_model_metadata_payload, read_gguf_show
from tllama.helpers.model_toml import (
    TomlModelError,
    VirtualModelSpec,
    parse_model_toml,
    resolve_repo_relative_path,
)
from tllama.helpers.runtime_params import coerce_runtime_overrides
from tllama.helpers.sampling_params import coerce_sampling_overrides
from tllama.native_config import resolve_worker_config
from tllama.native_params import freeze_values
from tllama.model_artifacts import ModelArtifacts, gguf_files
from tllama.repository_store import RepositoryStore
from tllama.repository_names import definition_path, definition_name, encode_component
from tllama.repository_runtime import destination, repository_operation
from tllama.model_identity import file_group_digest, helper_digest, model_digest, parameter_changes
from tllama.residency import NativeResidency, ModelDefinition, ResidencyClosed, _settle_owned
from tllama.worker import NativeWorker
from tllama.helpers.metadata_cache import (
    build_model_file_fingerprint,
    load_metadata_cache,
    save_metadata_cache,
    load_digest_cache,
    save_digest_cache,
)

__all__ = ('model_manager',)

logger = logging.getLogger(__name__)

# Read size used when hashing model files. Large enough to keep sequential
# reads efficient on multi-gigabyte GGUF files.
_CONTENT_HASH_CHUNK_SIZE = 8 * 1024 * 1024

# Outcome of asking HuggingFace about a file. MISSING and UNKNOWN must stay
# distinct: the first means the repository answered and has no such path, so
# the pull can be refused before anything touches the disk. The second means
# the question could not be asked, which is never a reason to refuse.
HF_LOOKUP_FOUND = "found"
HF_LOOKUP_MISSING = "missing"
HF_LOOKUP_UNKNOWN = "unknown"


@dataclass(frozen=True)
class HfFileLookup:
    status: str
    sha256: str | None = None
    size: int | None = None


class PullProgress:
    """Byte counters for a download in progress, updated from a worker thread.

    `hf_hub_download` runs off the event loop via `asyncio.to_thread`, so the
    streaming response reads this from the async side while
    `_HfTqdmProgressAdapter` writes to it from the download thread. A lock
    guards the pair of ints; nothing here ever blocks.
    """

    def __init__(self, total: int = 0):
        self._lock = threading.Lock()
        self._total = total
        self._completed = 0
        self._shard = None

    def set_total(self, total: int | None) -> None:
        if not total:
            return
        with self._lock:
            self._total = int(total)

    def add(self, n: int) -> None:
        if not n:
            return
        with self._lock:
            self._completed += int(n)

    def snapshot(self) -> tuple[int, int]:
        with self._lock:
            return self._completed, self._total


    def set_shard(self, number: int, count: int, total: int) -> None:
        with self._lock:
            self._shard = (number, count) if count > 1 else None
            self._total = total

    def event(self) -> dict:
        with self._lock:
            event = {"status": "downloading model", "completed": self._completed, "total": self._total}
            if self._shard is not None:
                event["shard"], event["shards"] = self._shard
            return event


def _hf_tqdm_class_for(progress: "PullProgress"):
    """Build a tqdm-compatible class that reports into `progress` instead of drawing a bar.

    HTTP and Xet update reconstructed file bytes through `update`. Xet can
    also report a separate network-byte stream and mutate the bar's total.
    Only reconstructed bytes belong in Ollama's completed/total counters;
    transfer bytes may differ through compression/deduplication.
    """

    class _HfTqdmProgressAdapter:
        def __init__(self, *args, total: int | None = None, initial: int = 0, **kwargs):
            self.n = initial
            self.total = total
            progress.add(initial)

        @property
        def total(self):
            return self._total

        @total.setter
        def total(self, value):
            self._total = value
            progress.set_total(value)

        def update(self, n: int = 1) -> None:
            self.n += n
            progress.add(n)

        def update_transfer(self, n: int = 1) -> None:
            # Declaring this hook routes both Xet streams into this one bar.
            # Network bytes must not be added to reconstructed file bytes.
            pass

        def set_postfix_str(self, s: str = "", refresh: bool = True) -> None:
            pass  # Speed/formatting belongs to the client displaying progress.

        def set_transfer_postfix_str(self, s: str = "", refresh: bool = True) -> None:
            pass

        def refresh(self) -> None:
            pass

        def close(self) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            self.close()
            return False

    return _HfTqdmProgressAdapter


@dataclass(frozen=True)
class CachedMetadataEntry:
    fingerprint: str
    cached_at_monotonic: float
    value: Dict[str, Any]


class ModelManager:
    def __init__(self, config: BackendConfig | None = None, *, native_worker_factory=NativeWorker,
                 native_launch_options: Mapping[str, Any] | None = None):
        self.config = config or load_daemon_config(False, discover=False).backend

        self._metadata_lock = asyncio.Lock()
        # Shared by synchronous listing/admission workers and async metadata
        # requests (which also perform their file I/O in worker threads).
        self._metadata_flights_lock = threading.Lock()
        self._metadata_flights: dict[tuple[str, int, int], Future] = {}

        self.repository = RepositoryStore(self.config.models_dir)
        self.models_dir = self.repository.root
        self.metadata_cache_dir = self.repository.cache_dir
        self.config = replace(self.config, models_dir=str(self.models_dir))

        self._janitor_task: asyncio.Task | None = None

        self._metadata_cache: Dict[str, CachedMetadataEntry] = {}
        # Request-local parsed definitions, propagated into owned I/O threads.
        # This is not a manager-lifetime cache: edits remain visible between
        # requests and are checked before every reuse within a request.
        self._definition_reads = ContextVar('tllama_definition_reads', default=None)

        # Validate global cache types at startup without loading a model.
        self._validate_global_kv_cache_types()

        # Validated using the native contract here rather than in the raw
        # environment collector, and before load time so an
        # unknown parameter or an unusable value stops the server instead
        # of surfacing on the first request that needs a model.
        coerce_runtime_overrides(
            self.config.runtime_overrides
        )

        # Validate sampling configuration before any request admits a worker.
        coerce_sampling_overrides(
            self.config.sampling_overrides
        )

        self.hf_models_dir = self.models_dir / "HuggingFace"
        self.local_models_dir = self.models_dir / "Local"
        self.tllama_models_dir = self.models_dir / "TLlama"

        self._stopping = False
        self._shutdown_task: asyncio.Task | None = None
        self._native_factory = native_worker_factory
        options = dict(native_launch_options or {})
        unknown = set(options) - {"environment", "executable", "load_timeout", "request_timeout"}
        if unknown:
            raise ConfigError(f"Unknown native supervisor options: {', '.join(sorted(unknown))}")
        self._native_launch_options = freeze_values(options)
        self._native_generation_numbers = itertools.count(1)
        self._native = self._new_native_residency()

    def _new_native_residency(self):
        return NativeResidency(self._resolve_protected_native_definition,
                               max_loaded_models=self.config.max_loaded_models,
                               device_limits=self.config.device_limits,
                               worker_factory=self._native_factory,
                               generation_numbers=self._native_generation_numbers)

    def _check_running(self):
        if self._stopping:
            raise ResidencyClosed("ModelManager is shutting down")

    async def _resolve_native_definition(self, model_name, num_ctx, *, runtime_overrides=None):
        # Definition/path/header work is independent of the residency lock.
        return await _settle_owned(asyncio.create_task(asyncio.to_thread(
            self._resolve_native_definition_sync, model_name, num_ctx, runtime_overrides=runtime_overrides)))

    async def _resolve_protected_native_definition(self, model_name, num_ctx, *, runtime_overrides=None):
        from tllama.repository_pins import Reservation
        from tllama.repository_runtime import read_format
        from tllama.repository_workers import launch_groups
        # Isolated legacy/physical diagnostic inputs outside data cannot be
        # reclaimed by managed GC. Do not create control files alongside them.
        if await _settle_owned(asyncio.create_task(asyncio.to_thread(read_format, self.repository))) is None:
            return await self._resolve_native_definition(model_name, num_ctx, runtime_overrides=runtime_overrides)
        pin = Reservation(self.repository, 'worker', all_data=True, retain_on_crash=os.name != 'posix')
        transferred = False
        try:
            await _settle_owned(asyncio.create_task(asyncio.to_thread(pin.acquire)))
            definition = await self._resolve_native_definition(model_name, num_ctx, runtime_overrides=runtime_overrides)
            groups = await _settle_owned(asyncio.create_task(asyncio.to_thread(
                launch_groups, definition.resolved.launch)))
            if any(root != self.repository.physical_root for root in groups):
                raise RuntimeError('Resolved data groups no longer belong to the reserved repository')
            await _settle_owned(asyncio.create_task(asyncio.to_thread(
                pin.update, groups=groups.get(self.repository.physical_root, ()), all_data=False)))
            result = replace(definition, protection=pin)
            transferred = True
            return result
        finally:
            if not transferred:
                await _settle_owned(asyncio.create_task(asyncio.to_thread(pin.close)))

    def _resolve_native_definition_sync(self, model_name, num_ctx, *, runtime_overrides=None):
        for _ in range(3):
            before = self._toml_fingerprint_for_reference(model_name)
            spec = self._resolve_virtual_model_spec(model_name)
            if spec is not None and spec.model_type != 'main':
                raise ValueError(f"Model '{model_name}' is a {spec.model_type} helper; "
                                 "attach it to a main model before inference")
            if spec is None or spec.llm_model is None:
                raise FileNotFoundError(f"Model '{model_name}' is not registered/imported in {self.models_dir}")
            model = resolve_repo_relative_path(spec.llm_model, self.models_dir, repository=self.repository)
            if not model.is_file():
                raise FileNotFoundError(f"Model '{model_name}' does not point at an existing GGUF")
            mmproj = self.resolve_mmproj_path(spec, model_name)
            draft = self.resolve_draft_path(spec, model_name)
            draft_files = gguf_files(draft, self._read_metadata_for_path, self.models_dir, repository=self.repository) if draft else ()
            draft_before = tuple(build_model_file_fingerprint(path, repository=self.repository) for path in draft_files)
            file_before = {"model": build_model_file_fingerprint(model, repository=self.repository),
                           "projector": build_model_file_fingerprint(mmproj, repository=self.repository) if mmproj else None}
            info = self._build_model_file_info_from_path(model)
            if info is None:
                raise FileNotFoundError(f"Model '{model_name}' does not point at an existing GGUF")
            try:
                metadata = self._load_metadata_for_path(model, model_name) or {}
            except Exception as exc:
                # The native loader remains authoritative for model validity.
                # Missing optional header recommendations must not invent defaults.
                logger.warning("Native metadata scan failed for %s: %s", model_name, exc)
                metadata = {}
            # Reject incompatible load settings before reading large files
            # merely to compute their public identity.
            draft_metadata = {}
            if draft is not None:
                try:
                    draft_metadata = self._read_metadata_for_path(draft)
                except (ValueError, OSError) as exc:
                    # Optional evidence cannot replace the native loader.
                    # Complete shard validation above remains mandatory.
                    logger.warning("Native draft metadata scan failed for %s: %s", model_name, exc)
            resolved = resolve_worker_config(self.config, model.resolve(), spec, num_ctx=num_ctx,
                                             mmproj=mmproj.resolve() if mmproj else None,
                                             draft=draft.resolve() if draft else None,
                                             metadata=metadata, draft_metadata=draft_metadata,
                                             runtime_overrides=runtime_overrides,
                                             **self._native_launch_options)
            artifacts = self._model_artifacts(spec, model, model_name, metadata=metadata)
            identity_before = tuple(build_model_file_fingerprint(path, repository=self.repository) for path in artifacts.files)
            info['model_digest'] = self._artifact_digest(spec, artifacts, metadata)
            info['content_sha256'] = (load_digest_cache(self.metadata_cache_dir, model, repository=self.repository) or {}).get('content_sha256', '')
            after = self._toml_fingerprint_for_reference(model_name)
            file_after = {"model": build_model_file_fingerprint(model, repository=self.repository),
                          "projector": build_model_file_fingerprint(mmproj, repository=self.repository) if mmproj else None}
            identity_after = tuple(build_model_file_fingerprint(path, repository=self.repository) for path in artifacts.files)
            draft_after = tuple(build_model_file_fingerprint(path, repository=self.repository) for path in draft_files)
            if (before != after or file_before != file_after or identity_before != identity_after
                    or draft_before != draft_after):
                continue
            fingerprint = {"toml": after, **file_after}
            if resolved.launch.draft is not None:
                fingerprint['draft'] = draft_after
            return ModelDefinition(model_name, resolved, fingerprint, info, metadata)
        raise RuntimeError(f"Model definition '{model_name}' kept changing while it was resolved")

    @asynccontextmanager
    async def acquire_native_model(self, model_name: str, num_ctx: int | None = None,
                                   keep_alive: str | int | float | None = None, *, operation: str | None = None, runtime_overrides=None):
        """Hold one resolved worker generation through slot wait and inference."""
        self._check_running()
        self._ensure_janitor_running()
        seconds = self.resolve_keep_alive(keep_alive)
        async with self._native.lease(model_name, num_ctx=num_ctx, keep_alive_seconds=seconds,
                                      operation=operation, runtime_overrides=runtime_overrides) as lease:
            yield lease

    async def preload_native_model(self, model_name: str, num_ctx: int | None = None,
                                   keep_alive: str | int | float | None = None, *, runtime_overrides=None):
        self._check_running()
        self._ensure_janitor_running()
        return await self._native.preload(model_name, num_ctx=num_ctx,
                                          keep_alive_seconds=self.resolve_keep_alive(keep_alive), runtime_overrides=runtime_overrides)

    async def unload_native_model(self, model_name: str):
        self._check_running()
        return await self._native.unload(model_name)

    async def wait_native_closed(self, generation: int):
        await self._native.wait_closed(generation)

    def native_snapshot(self):
        """Internal lifecycle diagnostics; not the public /api/ps memory shape."""
        return self._native.snapshot()

    def native_reporting_snapshot(self, *, detailed=True):
        """Public reporting reads native ownership without touching inference."""
        return self._native.reporting_snapshot(detailed=detailed)


    def ensure_storage(self) -> None:
        """Create the model store layout.

        Kept out of the constructor deliberately. A ModelManager is built at
        import time, so doing this there meant that merely importing the
        package created directories under the configured models path, by
        default somewhere in /var/lib. That fired for anything that imports
        the module without intending to run a server: a test, a documentation
        build, a one-off script. It also needed write access to that path
        before the process had done anything.

        Called from start(); empty stores initialize in the current format,
        while legacy repositories require the explicit offline converter.
        """
        from tllama.repository_runtime import ensure_format
        ensure_format(self.repository)


    def resolve_keep_alive(self, keep_alive: str | int | float | None) -> int | None:
        """Resolve a request-level keep_alive to seconds.

        None means the caller did not ask for anything, in which case the
        configured TLLAMA_KEEP_ALIVE applies. Any other value overrides it,
        which is how Ollama treats OLLAMA_KEEP_ALIVE.

        Public because the HTTP layer needs the very same answer to decide
        whether a request means "unload now". Computing it in two places is
        what let the two drift apart.
        """
        if keep_alive is None:
            keep_alive = self.config.keep_alive

        return normalize_keep_alive(keep_alive)

    def _build_model_file_info_from_path(self, file_path: Path) -> Optional[Dict[str, Any]]:
        if not file_path.exists():
            return None

        fingerprint = build_model_file_fingerprint(file_path, repository=self.repository)
        # This is a change key, not the public content digest. Canonical
        # weights share a basename; include their path and exact ns timestamp.
        hash_sha256 = sha256(json.dumps(fingerprint, sort_keys=True).encode('utf-8'))

        return {
            "id": file_path.stem,
            "filename": file_path.name,
            "path": str(file_path),
            "size": fingerprint['size'],
            "mtime": int(fingerprint['mtime_ns'] / 1_000_000_000),
            "sha256": hash_sha256.hexdigest(),
        }

    def _toml_path_for_reference(self, model_ref: str) -> Optional[Path]:
        """Where a virtual model's .toml would live for this reference, if any.

        One segment names Local, two name TLlama and three name HuggingFace.
        Weight files are resolved separately from the definition contents.

        Returns None for a reference with more than 3 segments -- a .toml
        never sits deeper than that, so there is nowhere to look.
        """
        if isinstance(model_ref, str) and len(model_ref.split('/')) > 3:
            return None
        return self.models_dir / definition_path(model_ref)

    def _resolve_virtual_model_spec(self, model_ref: str) -> Optional[VirtualModelSpec]:
        """Parse the .toml for model_ref, if one exists at its fixed depth.

        Unlike the listing scan (_list_local_models_sync), which silently
        skips a broken .toml so one bad file cannot take down the whole
        listing, a name actively requested here is a single, specific ask:
        TomlModelError propagates rather than being swallowed, so a typo in
        the file surfaces clearly instead of looking identical to the model
        simply not existing.
        """
        toml_path = self._toml_path_for_reference(model_ref)
        if toml_path is None:
            return None
        try:
            file_stat = toml_path.stat()
        except OSError as exc:
            # Preserve Path.is_file()'s missing/invalid-target treatment while
            # sharing its stat result with the request-local revision check.
            if exc.errno in {errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP}:
                return None
            raise
        if not stat.S_ISREG(file_stat.st_mode):
            return None
        return self._read_virtual_model_spec(toml_path, file_stat=file_stat)

    @contextmanager
    def _definition_read_scope(self):
        """Share parses in one request, including its joined I/O work."""
        if self._definition_reads.get() is not None:
            yield
            return
        token = self._definition_reads.set({})
        try:
            yield
        finally:
            self._definition_reads.reset(token)

    def _read_virtual_model_spec(self, toml_path, *, file_stat=None):
        reads = self._definition_reads.get()
        if reads is None:
            return parse_model_toml(toml_path.read_text(encoding='utf-8'), source=str(toml_path))

        def signature(value=None):
            value = toml_path.stat() if value is None else value
            return (value.st_dev, value.st_ino, value.st_size,
                    value.st_mtime_ns, value.st_ctime_ns)

        for attempt in range(3):
            before = signature(file_stat if attempt == 0 else None)
            cached = reads.get(toml_path)
            if cached is not None and cached[0] == before:
                return cached[1]
            spec = parse_model_toml(toml_path.read_text(encoding='utf-8'), source=str(toml_path))
            if before == signature():
                reads[toml_path] = (before, spec)
                return spec
        raise TomlModelError(f'{toml_path}: definition kept changing while it was read')

    def _toml_fingerprint_for_reference(self, model_ref: str) -> Optional[Dict[str, Any]]:
        """Identify the revision of the .toml a model would be built from.

        Deliberately the same fingerprint the metadata cache already uses
        for .gguf files -- repo-relative path, size, mtime_ns -- rather than a
        second idiom for the same job. Timestamp alone would do; size comes
        free from the one stat() and costs nothing to compare.

        A content hash was considered and rejected: `touch model.toml` as a
        way to force a reload is a wanted property, and hashing would
        silently ignore it.

        None when there is no .toml, which for a resident model means the
        definition has been deleted.
        """
        toml_path = self._toml_path_for_reference(model_ref)
        if toml_path is None:
            return None

        try:
            return build_model_file_fingerprint(toml_path, repository=self.repository)
        except OSError:
            return None

    def read_model_definition(self, model_ref: str) -> Optional[str]:
        """The raw text of a model's .toml, exactly as it sits on disk.

        Returned unparsed and unformatted on purpose. It is what
        `ollama show --modelfile` reports, and the workflow that makes
        that useful is fetching it, editing it and putting it back: a
        round trip through a parser would drop the comments a person
        wrote, which is the very thing the format was chosen to keep.

        None when there is no file or it cannot be read. A malformed one
        is still returned -- showing someone the broken file is how they
        find out what is wrong with it.
        """
        toml_path = self._toml_path_for_reference(model_ref)
        if toml_path is None or not toml_path.is_file():
            return None

        try:
            return toml_path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not read %s: %s", toml_path, exc)
            return None

    def _build_model_file_info(self, model_name: str) -> Optional[Dict[str, Any]]:
        try:
            virtual_spec = self._resolve_virtual_model_spec(model_name)
        except TomlModelError:
            # A broken .toml is a real problem worth surfacing, not the
            # same as the reference simply not existing -- let it propagate.
            raise
        except ValueError:
            # An invalid reference (empty, "..", etc.) is not a model,
            # same as before .toml existed.
            return None

        if virtual_spec is not None:
            if virtual_spec.primary_model is None:
                # 'from =' has not been imported into the repo yet (spec
                # §5): there is no physical file inside the repo to report
                # on until that happens.
                return None

            target = resolve_repo_relative_path(virtual_spec.primary_model, self.models_dir, repository=self.repository)

            # Raised, not skipped: a name asked for by hand is a single
            # specific request, and reporting what is wrong with it beats
            # reporting that it does not exist.
            self.resolve_mmproj_path(virtual_spec, model_name)

            info = self._build_model_file_info_from_path(target)
            if info is not None:
                info['model_definition'] = self._definition_details(virtual_spec)
            return info

        # No .toml names this reference at all. Per the strict policy (spec
        # §3) that applies to loading exactly as it does to listing: a bare
        # file nothing points at is not a model, so there is nothing left
        # to fall back to here.
        return None


    def _get_cached_metadata_entry(self, model_name: str, fingerprint: str) -> Optional[Dict[str, Any]]:
        entry = self._metadata_cache.get(model_name)
        if entry is None:
            return None

        if entry.fingerprint != fingerprint:
            return None

        age_seconds = time.monotonic() - entry.cached_at_monotonic
        if age_seconds > self.config.metadata_cache_ttl_seconds:
            return None

        return entry.value

    def _set_cached_metadata_entry(self, model_name: str, fingerprint: str, value: Dict[str, Any]) -> None:
        self._metadata_cache[model_name] = CachedMetadataEntry(
            fingerprint=fingerprint,
            cached_at_monotonic=time.monotonic(),
            value=value,
        )

    def _invalidate_metadata_cache_entry(self, model_name: str) -> None:
        self._metadata_cache.pop(model_name, None)


    def _ensure_janitor_running(self) -> None:
        if self._janitor_task is None or self._janitor_task.done():
            self._janitor_task = asyncio.create_task(
                self._janitor_loop(),
                name="tllama-model-janitor",
            )


    def _compute_content_sha256(self, file_path: str | Path) -> str:
        """
        Hash the full contents of a model file.

        This is the portable identity of the model: the same bytes yield the
        same digest regardless of where the file lives, how it got there or
        when it was written. It is deliberately not derived from path, name
        or mtime.
        """
        digest = sha256()

        with open(file_path, "rb", buffering=0) as handle:
            while True:
                chunk = handle.read(_CONTENT_HASH_CHUNK_SIZE)
                if not chunk:
                    break
                digest.update(chunk)

        return digest.hexdigest()

    def _build_model_digest_sync(self, model_path: str | Path) -> Dict[str, Any]:
        started = time.monotonic()
        logger.info("Computing model SHA-256: %s", model_path)
        digest = self._compute_content_sha256(model_path)
        logger.info("Model SHA-256 ready: %s (%.2f s)", model_path, time.monotonic() - started)
        return {"content_sha256": digest, "source": "local"}

    async def get_model_digest(self, model_path: str | Path) -> Optional[Dict[str, Any]]:
        """
        Return the content digest of a model file, computing it when missing.

        Takes a filesystem path rather than a model reference on purpose: the
        digest is a property of the bytes on disk and must not depend on name
        resolution or on the GGUF header being parseable.

        The cost of the full read is paid once. The result is stored next to
        the metadata cache in its own document, which invalidates on
        size + mtime_ns, so a changed file is rehashed and an unchanged one
        is never hashed twice.

        Returns None only when the file itself cannot be read.
        """
        return await asyncio.to_thread(self._get_content_digest_sync, Path(model_path))

    def _get_content_digest_sync(self, file_path):
        try:
            for _ in range(3):
                before = build_model_file_fingerprint(file_path, repository=self.repository)
                cached = load_digest_cache(self.metadata_cache_dir, file_path, repository=self.repository)
                if cached is not None:
                    return cached
                digest = self._build_model_digest_sync(file_path)
                if before != build_model_file_fingerprint(file_path, repository=self.repository):
                    continue
                name = str(file_path)
                save_digest_cache(self.metadata_cache_dir, name, file_path, digest,
                                  fingerprint=before, repository=self.repository)
                return digest
        except Exception as exc:
            logger.warning('Digest computation failed for %s: %s', file_path, exc)
        return None

    def _artifact_digest(self, spec, artifacts, metadata):
        files = artifacts.files
        digests = {path: (self._get_content_digest_sync(path) or {}).get('content_sha256', '')
                   for path in files}
        # Hard links still have separate roles, but need only one file hash.
        def group(paths):
            values = []
            for path in paths:
                if path not in digests:
                    same = next((item for item in files if item.samefile(path)), None)
                    if same is None:
                        raise TomlModelError('Artifact aliases changed during identity computation')
                    digests[path] = digests[same]
                values.append(digests[path])
            return file_group_digest(values)
        llm = group(artifacts.llm)
        projector = group(artifacts.projector) if artifacts.projector else ''
        adapter = group(artifacts.adapter) if artifacts.adapter else None
        draft = group(artifacts.draft) if artifacts.draft else ''
        if spec.model_type != 'main':
            return helper_digest(spec.model_type, projector if spec.model_type == 'mmproj' else draft)
        if ((artifacts.projector and not projector) or (artifacts.adapter and not adapter)
                or (artifacts.draft and not draft)):
            return ''
        draft_metadata = None
        if (artifacts.draft and spec.runtime.get('spec_type') == 'draft-mtp'
                and any(key.startswith('draft_') and key != 'draft_n_max' for key in spec.runtime)):
            draft_metadata = self._read_metadata_for_path(artifacts.draft[0])
        return model_digest(llm, projector, parameter_changes(spec, metadata, adapter_digest=adapter,
                            draft_metadata=draft_metadata),
                            draft=draft)

    def _listing_identity(self, model_name):
        for _ in range(3):
            before = self._toml_fingerprint_for_reference(model_name)
            spec = self._resolve_virtual_model_spec(model_name)
            if spec is None or spec.primary_model is None:
                raise TomlModelError(f'{model_name}: model is not imported')
            path = resolve_repo_relative_path(spec.primary_model, self.models_dir, repository=self.repository)
            artifacts = self._model_artifacts(spec, path, model_name)
            files_before = tuple(build_model_file_fingerprint(file, repository=self.repository) for file in artifacts.files)
            try:
                metadata = self._read_metadata_for_path(path)
            except (ValueError, OSError):
                metadata = {}
            digest = self._artifact_digest(spec, artifacts, metadata)
            if (before == self._toml_fingerprint_for_reference(model_name)
                    and files_before == tuple(build_model_file_fingerprint(file, repository=self.repository) for file in artifacts.files)):
                return digest, artifacts.size
        raise TomlModelError(f'{model_name}: definition changed during identity computation')

    def _get_model_metadata_sync(self, model_path: str) -> Optional[Dict[str, Any]]:
        started = time.monotonic()
        logger.info("Reading GGUF metadata: %s", model_path)
        meta = read_gguf_metadata(model_path)
        metadata = build_model_metadata_payload(meta)
        logger.info("GGUF metadata ready: %s (%.2f s)", model_path, time.monotonic() - started)
        return metadata

    async def get_model_metadata(
        self,
        model_name: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Get model metadata without loading the full model into inference memory.

        The GGUF-derived metadata is cached (TTL in-memory, persistent on
        disk) exactly as before. A virtual model's [template]/[system]/
        [sampling] overrides, if any, are applied fresh on top of that on
        every call rather than baked into the cached value -- editing a
        .toml takes effect immediately without needing the underlying
        .gguf to also change, which is what would otherwise be needed to
        bust a cache keyed by the .gguf's own fingerprint.

        default_system_prompt is deliberately not called "system_prompt":
        it is a fallback a caller applies only when neither the request nor
        the messages it was given already carry one (client always wins),
        never a value to send outright.
        """
        with self._definition_read_scope():
            metadata = await self._get_raw_model_metadata(model_name)
            if metadata is None:
                return None

            overrides = await _settle_owned(asyncio.create_task(asyncio.to_thread(
                self._model_metadata_overrides, model_name)))
            result = {**metadata, **overrides}
            # Per-definition provenance is transient: never mutate or persist
            # it in the GGUF cache shared by aliases of these weights.
            result['_template_source'] = ('tllama_toml' if overrides.get('template') else
                                          'gguf_chat_template' if metadata.get('template') else 'unknown')
            return result


    def _model_metadata_overrides(self, model_name):
        """Read fresh TOML/projector data in the caller's owned I/O thread."""
        try:
            virtual_spec = self._resolve_virtual_model_spec(model_name)
        except TomlModelError:
            raise
        except ValueError:
            virtual_spec = None

        if virtual_spec is not None:
            definition = self._definition_details(virtual_spec)
            if virtual_spec.model_type != 'main':
                # Global inference defaults and a helper's raw template do
                # not turn an independently registered artifact into a worker.
                return {'model_definition': definition,
                        'template': '', 'tool_template': '',
                        'embedding_configured': False, 'has_projector': False,
                        'vision_configured': False, 'projector_info': {}}
            overrides = {}
            overrides['model_definition'] = definition
            global_runtime = coerce_runtime_overrides(self.config.runtime_overrides)
            # Same precedence as resolve_worker_config, before per-request
            # overrides. Zero is automatic fit/trained context, not a known
            # configured serving limit. n_ctx is per slot, not the total.
            context = virtual_spec.runtime.get('n_ctx', self.config.context_length)
            if isinstance(context, int) and not isinstance(context, bool) and context > 0:
                overrides['serving_context_length'] = int(context)
            overrides["embedding_configured"] = virtual_spec.runtime.get("embedding", global_runtime.get("embedding", False))
            overrides["embedding_pooling_type"] = int(virtual_spec.runtime.get("pooling_type", global_runtime.get("pooling_type", -1)))
            if virtual_spec.template:
                overrides["template"] = virtual_spec.template
                # A nonempty override replaces both GGUF variants. Empty
                # overrides retain the model fallback, including provenance.
                overrides["tool_template"] = virtual_spec.template
            if virtual_spec.system_prompt is not None:
                overrides["default_system_prompt"] = virtual_spec.system_prompt
            if virtual_spec.sampling:
                overrides["sampling_defaults"] = virtual_spec.sampling
            if virtual_spec.stop:
                overrides["stop_defaults"] = virtual_spec.stop

            # Whether this model can see, answerable without loading it.
            # model_has_projector() asks the loaded model, which is the
            # right question when an image is already in hand; a client
            # asking what a model can do has not loaded anything and
            # should not have to.
            #
            # resolve_mmproj_path checks the file is really a projector,
            # so this says the capability is usable rather than merely
            # named. A [mmproj] with an unimported 'from' returns None and
            # is correctly not claimed yet.
            projector, projector_info = self._resolve_mmproj_component(virtual_spec, model_name)
            overrides["has_projector"] = projector is not None
            has_encoder = (projector_info or {}).get('metadata_raw', {}).get('clip.has_vision_encoder')
            overrides['vision_configured'] = projector is not None and has_encoder is not False
            overrides['projector_info'] = (projector_info or {}).get('metadata_raw') or {}

            return overrides

        return {}

    async def _get_raw_model_metadata(
        self,
        model_name: str,
    ) -> Optional[Dict[str, Any]]:
        """
        The GGUF header's own metadata, unaffected by any .toml override.
        Runs off the event loop and uses a lightweight TTL cache.
        """
        model_info = await _settle_owned(asyncio.create_task(asyncio.to_thread(
            self._build_model_file_info, model_name)))
        if not model_info:
            return None

        fingerprint = model_info["sha256"]

        async with self._metadata_lock:
            cached_value = self._get_cached_metadata_entry(model_name, fingerprint)
            if cached_value is not None:
                return cached_value

        try:
            metadata = await _settle_owned(asyncio.create_task(asyncio.to_thread(
                self._load_metadata_for_path, Path(model_info["path"]), model_name)))
        except Exception as exc:
            logger.warning("Metadata scan failed for model %s: %s", model_name, exc)
            return None

        if metadata is None:
            return None

        async with self._metadata_lock:
            self._set_cached_metadata_entry(model_name, fingerprint, metadata)

        return metadata

    def _definition_details(self, spec):
        return {'type': spec.model_type, 'artifacts': {
            role: resolve_repo_relative_path(model, self.models_dir, repository=self.repository).relative_to(self.repository.root).as_posix()
            for role, model, source in spec.components if model is not None}}

    async def model_component_files(self, artifacts):
        """Expand the declared GGUF components for show, using validated order."""
        def inspect():
            result = {}
            for role, relative in artifacts.items():
                path = resolve_repo_relative_path(relative, self.models_dir, repository=self.repository)
                try:
                    files = gguf_files(path, self._read_metadata_for_path, self.models_dir,
                                       repository=self.repository)
                except (ValueError, OSError) as exc:
                    raise TomlModelError(f'{role}: {exc}') from exc
                result[role] = [file.relative_to(self.repository.root).as_posix() for file in files]
            return result
        return await _settle_owned(asyncio.create_task(asyncio.to_thread(inspect)))

    async def show_resident_voices(self, model_name, definition, artifact_files):
        """Report native voices only for a matching, already-loaded definition."""
        if definition is None or not artifact_files.get('llm'):
            return None
        def fingerprints():
            current = {'toml': self._toml_fingerprint_for_reference(model_name)}
            if current['toml'] != definition:
                return None
            for role, key in (('llm', 'model'), ('mmproj', 'projector')):
                files = artifact_files.get(role)
                path = (resolve_repo_relative_path(files[0], self.models_dir, repository=self.repository)
                        if files else None)
                current[key] = (build_model_file_fingerprint(path, repository=self.repository)
                                if path is not None else None)
            return current
        try:
            current = await _settle_owned(asyncio.create_task(asyncio.to_thread(fingerprints)))
        except (ValueError, OSError):
            # The definition/artifact may have disappeared while show ran.
            return None
        return self._native.resident_voices(model_name, current) if current is not None else None

    async def show_draft_license(self, artifact_files):
        """Use the already registered draft header, not a network license lookup."""
        def inspect():
            path = resolve_repo_relative_path(artifact_files['draft'][0], self.models_dir,
                                              repository=self.repository)
            try:
                return (self._read_metadata_for_path(path).get('metadata_raw') or {}).get('general.license')
            except Exception as exc:
                logger.warning('Draft GGUF license inspection failed: %s', exc)
                return None
        return await _settle_owned(asyncio.create_task(asyncio.to_thread(inspect)))

    async def verbose_show_metadata(self, artifact_files, primary_role):
        """Read optional show-only data off the event loop, without a worker."""
        def inspect():
            result = {}
            for role, key in ((primary_role, 'model_info'), ('mmproj', 'projector_info')):
                if role not in artifact_files or (key == 'projector_info' and role == primary_role):
                    continue
                paths = [resolve_repo_relative_path(relative, self.models_dir, repository=self.repository)
                         for relative in artifact_files[role]]
                try:
                    metadata, tensors = read_gguf_show(paths, tensors=key == 'model_info')
                except Exception as exc:
                    # Preserve the nonverbose metadata fallback. Never report a
                    # prefix of a failed shard inventory as a complete list.
                    logger.warning('Verbose GGUF inspection failed for %s: %s', role, exc)
                    continue
                result[key] = metadata
                if key == 'model_info':
                    result['tensors'] = tensors
            return result
        return await _settle_owned(asyncio.create_task(asyncio.to_thread(inspect)))

    def _model_artifacts(self, spec, target_path, source, *, metadata=None):
        projector = self.resolve_mmproj_path(spec, str(source))
        draft = self.resolve_draft_path(spec, source)
        adapter = ()
        if 'lora_path' in spec.runtime:
            path = Path(spec.runtime['lora_path'])
            if not path.is_absolute():
                path = self.models_dir / path
            if not path.resolve().is_relative_to(self.repository.physical_root) or not path.is_file():
                raise TomlModelError(f'{source}: lora_path must name a file inside the model store')
            adapter = (path,)
        def read(path):
            return metadata if metadata is not None and path == target_path else self._read_metadata_for_path(path)
        return ModelArtifacts(
            gguf_files(target_path, read, self.models_dir, repository=self.repository) if spec.model_type == 'main' else (),
            gguf_files(projector, self._read_metadata_for_path, self.models_dir, repository=self.repository) if projector else (),
            adapter,
            gguf_files(draft, self._read_metadata_for_path, self.models_dir, repository=self.repository) if draft else (),
        )

    def _list_local_models_sync(self, model_type='main') -> List[Dict[str, Any]]:
        """
        Scan all known repositories for virtual model .toml files.

        A .gguf/mmproj with no .toml naming it is not a model as far as
        this listing is concerned (spec doc §3: .toml is the only source of
        truth for what shows up here). One broken .toml must not break the
        whole listing.
        """
        if model_type not in {'main', 'mmproj', 'draft', 'all'}:
            raise ValueError('Model type must be main, mmproj, draft or all.')
        model_list: List[Dict[str, Any]] = []

        for toml_path in self._iter_repository_toml_files():
            try:
                spec = self._read_virtual_model_spec(toml_path)

                if model_type != 'all' and spec.model_type != model_type:
                    continue

                target_path = self._resolve_virtual_model_target_path(spec, toml_path)
                if target_path is None:
                    continue

                model_info = self._build_model_file_info_from_path(target_path)
                if model_info is None:
                    continue

                model_info['size'] = self._model_artifacts(spec, target_path, toml_path).size

                model_info["id"] = self._build_virtual_model_ref_from_toml_path(toml_path)

                if toml_path.is_relative_to(self.hf_models_dir):
                    model_info["repository"] = "HuggingFace"
                elif toml_path.is_relative_to(self.local_models_dir):
                    model_info["repository"] = "Local"
                elif toml_path.is_relative_to(self.tllama_models_dir):
                    model_info["repository"] = "TLlama"
                else:
                    continue

                model_list.append({
                    "id": model_info["id"],
                    "filename": model_info["filename"],
                    "path": model_info["path"],
                    "size": model_info["size"],
                    "mtime": model_info["mtime"],
                    "sha256": model_info["sha256"],
                    "repository": model_info["repository"],
                    "model_definition": {'type': spec.model_type},
                })
            except TomlModelError as e:
                logger.warning("Ignoring %s: %s", toml_path, e)
            except Exception as e:
                logger.warning("Failed to inspect virtual model file %s: %s", toml_path, e)

        return model_list

    async def list_local_models(self, model_type='main') -> List[Dict[str, Any]]:
        if model_type == 'main':
            work = asyncio.create_task(asyncio.to_thread(self._list_local_models_sync))
        else:
            work = asyncio.create_task(asyncio.to_thread(self._list_local_models_sync, model_type))
        return await _settle_owned(work)

    async def list_local_models_with_metadata(self, model_type='main') -> List[Dict[str, Any]]:
        """
        Return local models enriched with GGUF metadata and content digest.

        The single place that needs both together: previously /api/tags
        fetched metadata and digest itself in an inline loop, duplicating
        this. A failure scanning one model's metadata or hashing one
        model's content is isolated to that model, not the whole listing.

        That isolation has to be enforced here as well as in the scan.
        Inventory, metadata and identity share a parsed definition only while
        its file revision is unchanged. Every reuse checks file attributes;
        edits are reparsed, and a malformed definition is dropped just as in
        the initial scan. Request scopes are independent, including across
        concurrent requests and cancellation.
        """
        with self._definition_read_scope():
            models = (await self.list_local_models() if model_type == 'main'
                      else await self.list_local_models(model_type))
            enriched: List[Dict[str, Any]] = []

            for model in models:
                item = dict(model)

                try:
                    metadata = await self.get_model_metadata(model["id"])
                except TomlModelError as e:
                    logger.warning("Ignoring %s: %s", model["id"], e)
                    continue

                if metadata:
                    item.update(metadata)

                # A definition can change role between the scan and metadata read.
                if model_type != 'all' and item.get('model_definition', {}).get('type', 'main') != model_type:
                    continue

                try:
                    item['digest'], item['size'] = await _settle_owned(asyncio.create_task(
                        asyncio.to_thread(self._listing_identity, model['id'])))
                except (TomlModelError, OSError, ValueError) as exc:
                    logger.warning('Ignoring %s: %s', model['id'], exc)
                    continue

                enriched.append(item)

            return enriched


    def _validate_global_kv_cache_types(self) -> None:
        from tllama.native_params import kv_type_name

        for variable, value in (
            ("TLLAMA_KV_CACHE_TYPE", self.config.kv_cache_type),
            ("TLLAMA_K_CACHE_TYPE", self.config.k_cache_type),
            ("TLLAMA_V_CACHE_TYPE", self.config.v_cache_type),
        ):
            if value is not None:
                try:
                    kv_type_name(value)
                except ValueError as exc:
                    raise ConfigError(f"Unsupported {variable} value: {value}. {exc}") from exc

    async def start(self):
        if self._shutdown_task is not None:
            await _settle_owned(self._shutdown_task)
            self._shutdown_task = None
        if self._native.closed:
            self._native = self._new_native_residency()
        self._stopping = False
        self.ensure_storage()
        self._ensure_janitor_running()

    async def shutdown(self):
        self._stopping = True
        if self._shutdown_task is None:
            self._shutdown_task = asyncio.create_task(self._shutdown_impl())
        await _settle_owned(self._shutdown_task)

    async def _shutdown_impl(self):
        janitor_task, self._janitor_task = self._janitor_task, None
        try:
            if janitor_task is not None:
                janitor_task.cancel()
                try:
                    await janitor_task
                except asyncio.CancelledError:
                    pass
        finally:
            await self._native.shutdown()

    async def _janitor_loop(self):
        while True:
            await asyncio.sleep(self.config.janitor_interval_seconds)
            await self._native.expire()

    def _split_model_reference(self, model_ref: str) -> List[str]:
        if not isinstance(model_ref, str) or not model_ref or model_ref != model_ref.strip():
            raise ValueError("Invalid model reference")
        parts = model_ref.split('/')
        for part in parts:
            encode_component(part)
        return parts

    def resolve_hf_pull_target(self, model_ref: str, *, model_ext: str | None = None) -> Dict[str, Any]:
        parts = self._split_model_reference(model_ref)

        if len(parts) < 3:
            raise ValueError(
                "Expected HuggingFace pull reference in format 'namespace/repo/filename' "
                "or 'namespace/repo/path/to/file[.gguf]'"
            )

        namespace = parts[0]
        repo = parts[1]
        filename_parts = parts[2:]

        basename = filename_parts[-1]
        if model_ext is None:
            filename_parts[-1] = self._normalize_pull_filename(basename)
            basename = self._strip_gguf_suffix(filename_parts[-1])
        else:
            if model_ext and not model_ext.startswith('.'):
                raise ValueError('Hugging Face model extension must start with a dot or be empty.')
            filename_parts[-1] = basename + model_ext
            encode_component(filename_parts[-1])
        filename = "/".join(filename_parts)

        return {
            "model_ref": "/".join(parts), "namespace": namespace, "repo": repo,
            "repo_id": f"{namespace}/{repo}", "filename": filename,
            "definition_name": f"{namespace}/{repo}/{basename}",
        }

    def _pull_hf_file_sync(self, repo_id, filename, token=None, revision=None, progress=None, file_info=None,
                           *, include_model=False, model_ext=None):
        from tllama.repository_runtime import pull_sync
        try:
            result = pull_sync(self, repo_id, filename, token, revision, progress, file_info, model_ext=model_ext)
            return result if include_model else result['path']
        except ImportError as exc:
            raise RuntimeError("huggingface_hub is not installed. Install it to enable HuggingFace pulls.") from exc
        except ValueError as exc:
            if "Xet storage" in str(exc):
                raise RuntimeError(f"{exc} Set HF_HUB_DISABLE_XET=1 if the installed hf_xet cannot be imported.") from exc
            raise

    async def pull_hf_file(self, repo_id, filename, token=None, revision=None, progress=None, file_info=None,
                           *, include_model=False, model_ext=None):
        return await _settle_owned(asyncio.create_task(asyncio.to_thread(
            self._pull_hf_file_sync, repo_id, filename, token, revision, progress, file_info,
            include_model=include_model, model_ext=model_ext)))

    def _fetch_hf_file_info_sync(
        self,
        repo_id: str,
        filename: str,
        token: str | None = None,
        revision: str | None = None,
    ) -> "HfFileLookup":
        """
        Look up the published sha256 and size of a file on HuggingFace.

        The LFS oid is the sha256 of the file contents and is still published
        for Xet-backed repositories, where the Xet hash is an additional field
        rather than a replacement. These claims can avoid a repeat download
        when they match an already locally verified, complete data group.

        Only an empty answer from a repository that did reply is reported as
        MISSING. Anything else, including every error, is UNKNOWN, so a
        network or credential problem can never be mistaken for a bad model
        reference.
        """
        try:
            from huggingface_hub import HfApi
        except ImportError:
            return HfFileLookup(HF_LOOKUP_UNKNOWN)

        try:
            entries = HfApi().get_paths_info(
                repo_id,
                [filename],
                revision=revision,
                token=token,
            )
        except Exception as exc:
            logger.debug("HuggingFace file info lookup failed for %s/%s: %s", repo_id, filename, exc)
            return HfFileLookup(HF_LOOKUP_UNKNOWN)

        if not entries:
            return HfFileLookup(HF_LOOKUP_MISSING)

        for entry in entries:
            lfs = getattr(entry, "lfs", None)
            if lfs is None:
                continue

            try:
                return HfFileLookup(HF_LOOKUP_FOUND, str(lfs.sha256), int(lfs.size))
            except (AttributeError, TypeError, ValueError):
                continue

        # The path exists but carries no usable LFS metadata, for instance a
        # directory or a small non-LFS file. Not a reason to refuse the pull.
        return HfFileLookup(HF_LOOKUP_UNKNOWN)

    def _fetch_hf_file_sizes_sync(self, repo_id, filenames, token=None, revision=None):
        """Get sizes in bounded batches. Missing metadata leaves the total unknown."""
        sizes = {}
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            for offset in range(0, len(filenames), 100):
                entries = api.get_paths_info(repo_id, filenames[offset:offset + 100],
                                             revision=revision, token=token)
                for entry in entries:
                    size = getattr(entry, "size", None)
                    if type(size) is int and size > 0:
                        sizes[entry.path] = size
        except Exception as exc:
            logger.debug("HuggingFace shard size lookup failed for %s: %s", repo_id, exc)
        return sizes

    async def fetch_hf_file_info(
        self,
        repo_id: str,
        filename: str,
        token: str | None = None,
        revision: str | None = None,
    ) -> "HfFileLookup":
        return await asyncio.to_thread(
            self._fetch_hf_file_info_sync,
            repo_id,
            filename,
            token,
            revision,
        )

    def _normalize_pull_filename(self, filename: str) -> str:
        cleaned = (filename or "").strip()
        if not cleaned:
            raise ValueError("Missing filename in model reference")

        if cleaned.lower().endswith(".gguf"):
            return cleaned

        return f"{cleaned}.gguf"

    def _remove_empty_parents(self, start_dir: Path, stop_dir: Path) -> None:
        current = start_dir

        while True:
            try:
                if current == stop_dir or stop_dir not in current.parents:
                    break

                current.rmdir()
            except OSError:
                # Directory is not empty or cannot be removed; stop quietly.
                break

            current = current.parent

    @repository_operation
    def delete_model_definition(self, model_ref: str, *, remove_unused_helpers=False) -> Dict[str, Any]:
        """Remove a definition and reclaim only its unused managed groups.

        Other definitions and cross-daemon reservations protect whole groups.
        Broken definitions remain removable; incomplete protection information
        skips physical cleanup and is reported separately from model removal.
        """
        from tllama.repository_cleanup import remember_definition, collect_pending, unused_helper_definitions
        if type(remove_unused_helpers) is not bool:
            raise ValueError('remove_unused_helpers must be boolean.')
        toml_path = destination(self, model_ref)

        if not toml_path.is_file():
            raise FileNotFoundError(f"Model not found: {model_ref}")

        kept_file: Optional[str] = None
        spec = None
        try:
            spec = parse_model_toml(
                toml_path.read_text(encoding="utf-8"), source=str(toml_path)
            )
            kept_file = spec.primary_model
        except (TomlModelError, OSError):
            # Deleting a definition that will not parse is exactly when
            # someone most wants to be able to delete it.
            pass

        unused, removable, ambiguous = [], [], []
        warnings = []
        try:
            unused, removable, ambiguous = unused_helper_definitions(self.repository, toml_path, spec)
        except (OSError, ValueError) as exc:
            warnings.append(f'Helper cleanup skipped: {exc}')
        warnings.extend(remember_definition(self.repository, toml_path))
        toml_path.unlink(missing_ok=True)
        from tllama.repository_store import sync_directory
        sync_directory(toml_path.parent)
        self._invalidate_metadata_cache_entry(model_ref)

        repo_root = self._get_repo_root_for_path(toml_path)
        self._remove_empty_parents(toml_path.parent, repo_root)

        removed_helpers = []
        if remove_unused_helpers:
            if ambiguous:
                warnings.append('Ambiguous helper aliases kept; remove explicitly: ' + ', '.join(ambiguous))
            for name in removable:
                try:
                    helper_path = destination(self, name)
                    scheduling = remember_definition(self.repository, helper_path)
                    warnings.extend(scheduling)
                    if scheduling:
                        continue
                    helper_path.unlink()
                except (OSError, ValueError) as exc:
                    warnings.append(f"Helper '{name}' was kept: {exc}")
                    continue
                removed_helpers.append(name)
                self._invalidate_metadata_cache_entry(name)
                try:
                    sync_directory(helper_path.parent)
                    self._remove_empty_parents(helper_path.parent, self._get_repo_root_for_path(helper_path))
                except OSError as exc:
                    warnings.append(f"Helper '{name}' removed but directory sync failed: {exc}")
        cleanup = collect_pending(self.repository, warnings=warnings)
        cleanup['removed_helpers'] = removed_helpers
        cleanup['unused_helpers'] = sorted(set(unused) - set(removed_helpers))
        if kept_file is not None and not (self.models_dir / kept_file).is_file():
            kept_file = None
        return {
            "model_ref": model_ref,
            "deleted_path": str(toml_path),
            "kept_model_file": kept_file,
            "cleanup": cleanup,
        }

    async def delete_model(self, model_ref: str, *, remove_unused_helpers=False) -> Dict[str, Any]:
        if type(remove_unused_helpers) is not bool:
            raise ValueError('remove_unused_helpers must be boolean.')
        async def retire_and_delete():
            await self._native.unload(model_ref)
            try:
                controls = {'remove_unused_helpers': True} if remove_unused_helpers else {}
                return await asyncio.to_thread(self.delete_model_definition, model_ref, **controls)
            finally:
                # Cover acquisitions overlapping definition deletion as well.
                await self._native.unload(model_ref)
        # Do not let caller cancellation leave a late file deletion with a
        # freshly selectable native generation after its first retirement.
        return await _settle_owned(asyncio.create_task(retire_and_delete()))

    def _strip_gguf_suffix(self, value: str) -> str:
        return value[:-5] if value.lower().endswith(".gguf") else value

    def _iter_repository_toml_files(self):
        """Yield .toml files that name a virtual model.

        Fixed depth per category (spec doc TLlama_virtual_models_spec.md
        §5): exactly 1 for Local, exactly 2 for TLlama, exactly 3 for
        HuggingFace. This constrains definition names, independently of
        the depth of their referenced GGUF/projector files.
        """
        repositories = (
            (self.local_models_dir, 1),
            (self.tllama_models_dir, 2),
            (self.hf_models_dir, 3),
        )

        for repo_dir, depth in repositories:
            if not repo_dir.exists():
                continue

            pattern = "/".join(["*"] * (depth - 1) + ["*.toml"])
            for file_path in sorted(repo_dir.glob(pattern)):
                if file_path.is_file():
                    yield file_path

    def _build_virtual_model_ref_from_toml_path(self, toml_path: Path) -> str:
        return definition_name(toml_path.relative_to(self.models_dir).as_posix())

    def _load_metadata_for_path(self, file_path: Path, model_name: str | None = None) -> Optional[Dict[str, Any]]:
        """Share one cache lookup/scan per canonical file revision.

        Do not hold the flight registry lock during I/O. Publish the result
        to waiters before writing the disk cache: a caller may already hold
        the repository transaction lock that cache publication needs. Keep
        the flight registered through publication so another caller cannot
        start a second scan in that interval.
        """
        for _ in range(3):
            fingerprint = build_model_file_fingerprint(file_path, repository=self.repository)
            key = (fingerprint["path"], fingerprint["size"], fingerprint["mtime_ns"])
            with self._metadata_flights_lock:
                flight = self._metadata_flights.get(key)
                owner = flight is None
                if owner:
                    flight = Future()
                    self._metadata_flights[key] = flight

            if owner:
                try:
                    metadata = load_metadata_cache(self.metadata_cache_dir, file_path,
                                                   repository=self.repository)
                    scanned = metadata is None
                    if scanned:
                        metadata = self._get_model_metadata_sync(str(file_path))
                    flight.set_result(metadata)
                    if (scanned and metadata is not None and fingerprint ==
                            build_model_file_fingerprint(file_path, repository=self.repository)):
                        save_metadata_cache(
                            self.metadata_cache_dir,
                            model_name if model_name is not None else self._strip_gguf_suffix(file_path.name),
                            file_path, metadata, fingerprint=fingerprint,
                            repository=self.repository,
                        )
                except BaseException as exc:
                    if not flight.done():
                        flight.set_exception(exc)
                    raise
                finally:
                    with self._metadata_flights_lock:
                        del self._metadata_flights[key]
            else:
                metadata = flight.result()

            # A replacement during the scan must not be returned or stamped
            # as metadata for the new file revision. Retry with its own key.
            if fingerprint == build_model_file_fingerprint(file_path, repository=self.repository):
                return metadata

        raise OSError(f"GGUF changed repeatedly during metadata read: {file_path}")

    def _read_metadata_for_path(self, file_path: Path) -> Dict[str, Any]:
        """Cached GGUF header for listing, shard and helper inspection."""
        return self._load_metadata_for_path(file_path) or {}

    def resolve_draft_path(self, spec: VirtualModelSpec, source: str) -> Optional[Path]:
        """Resolve the declared artifact; activation is a separate runtime choice."""
        if spec.draft_from is not None:
            raise TomlModelError(f'{source}: [draft].from has not been imported')
        if spec.draft_model is None:
            return None
        path = resolve_repo_relative_path(spec.draft_model, self.models_dir, repository=self.repository)
        if not path.is_file():
            raise TomlModelError(f'{source}: [draft].model does not name an existing file')
        return path

    def resolve_mmproj_path(self, spec: VirtualModelSpec, source: str) -> Optional[Path]:
        """The projector a virtual model names, checked to actually be one.

        Checked rather than trusted because the failure it prevents is
        silent and late: a path that points at an ordinary model, or at
        nothing, produces a model that lists and loads perfectly and then
        cannot see. Saying so while someone still has the file they just
        edited open is worth the header read.

        None when there is no [mmproj] section, or when it holds a 'from'
        that has not been imported yet -- the same transient state [llm]
        allows.
        """
        return self._resolve_mmproj_component(spec, source)[0]

    def _resolve_mmproj_component(self, spec, source):
        """Return the validated projector and the metadata used to validate it."""
        if spec.mmproj_model is None:
            return None, {}

        path = resolve_repo_relative_path(spec.mmproj_model, self.models_dir, repository=self.repository)

        if not path.is_file():
            raise TomlModelError(
                f"{source}: [mmproj] model = {spec.mmproj_model!r} does not "
                "point at an existing file."
            )

        metadata = self._read_metadata_for_path(path)

        if metadata and not metadata.get("is_projector"):
            raise TomlModelError(
                f"{source}: [mmproj] model = {spec.mmproj_model!r} is not a "
                f"projector (its architecture is {metadata.get('arch', 'unknown')!r}; "
                "a projector reports 'clip')."
            )

        return path, metadata

    def _resolve_virtual_model_target_path(
        self, spec: VirtualModelSpec, toml_path: Path
    ) -> Optional[Path]:
        """Resolve a definition's primary component to a physical file.

        Returns None (never raises) when the .toml isn't ready to be listed
        yet -- 'from =' with no matching import performed, a 'model =' that
        escapes the repo, or one that simply doesn't exist -- since a single
        bad .toml must not break the rest of the listing (matches
        _list_local_models_sync's existing per-file isolation).
        """
        if spec.primary_model is None:
            # 'from =' is only ever meant to be transient (spec §5): it
            # gets rewritten to 'model =' once an import runs. Until that
            # happens there is no physical file inside the repo yet.
            logger.warning(
                "Ignoring %s: 'from' has not been imported into the repo yet "
                "(no 'model =' to load).",
                toml_path,
            )
            return None

        try:
            target = resolve_repo_relative_path(spec.primary_model, self.models_dir, repository=self.repository)
        except TomlModelError as exc:
            logger.warning("Ignoring %s: %s", toml_path, exc)
            return None

        if not target.is_file():
            logger.warning(
                "Ignoring %s: model = %r does not point at an existing file",
                toml_path, spec.primary_model,
            )
            return None

        try:
            self.resolve_mmproj_path(spec, str(toml_path))
        except TomlModelError as exc:
            # Same treatment as a broken [llm]: a definition that names a
            # projector it cannot use is not usable, and hiding that until
            # someone sends an image would be worse than saying so now.
            logger.warning("Ignoring %s: %s", toml_path, exc)
            return None

        return target

    def _get_repo_root_for_path(self, file_path: Path) -> Path:
        if file_path.is_relative_to(self.hf_models_dir):
            return self.hf_models_dir
        if file_path.is_relative_to(self.local_models_dir):
            return self.local_models_dir
        if file_path.is_relative_to(self.tllama_models_dir):
            return self.tllama_models_dir
        raise ValueError(f"File path is outside known model repositories: {file_path}")

model_manager = ModelManager(current_daemon_config().backend)

