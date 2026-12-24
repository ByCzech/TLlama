"""Model policy over owned native worker generations, independent of routes."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
import itertools
import logging
import math
import time
from datetime import datetime, timezone, timedelta
from typing import Any, Mapping, Callable, Awaitable

from tllama.native_config import ResolvedWorkerConfig, _plain
from tllama.embedding_contract import embedding_contract
from tllama.helpers.common import never_expires_at, NEVER_EXPIRES_SECONDS
from tllama.native_params import freeze_values
from tllama.worker import NativeWorker, WorkerError, WorkerExited
from tllama.automatic_worker import AutomaticWorker
from tllama.device_limits import capacity_config, worker_devices


logger = logging.getLogger(__name__)


class ResidencyClosed(WorkerError):
    pass


class ModelUnloaded(WorkerError):
    pass


class ModelCapacityError(WorkerError):
    pass


class ModelCleanupError(WorkerError):
    pass


@dataclass(frozen=True)
class ModelDefinition:
    name: str
    resolved: ResolvedWorkerConfig
    fingerprint: Any = None
    file_info: Mapping = field(default_factory=dict)
    metadata: Mapping = field(default_factory=dict)
    protection: Any = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("A model definition needs a public model name")
        object.__setattr__(self, "fingerprint", freeze_values(self.fingerprint))
        object.__setattr__(self, "file_info", freeze_values(self.file_info))
        object.__setattr__(self, "metadata", freeze_values(self.metadata))

    def same_version(self, other: ModelDefinition) -> bool:
        return (self.name == other.name and self.resolved == other.resolved
                and self.fingerprint == other.fingerprint)


@dataclass(frozen=True)
class ModelLease:
    """A definition snapshot and worker protected until its context exits."""

    generation: int
    definition: ModelDefinition
    worker: NativeWorker

    @property
    def resolved(self):
        return self.definition.resolved


@dataclass(eq=False)
class _Generation:
    number: int
    definition: ModelDefinition
    worker: NativeWorker
    refs: int = 0
    state: str = "loading"
    loaded: bool = False
    retired: bool = False
    reason: str | None = None
    error: BaseException | None = None
    keep_alive: float | None = 300
    expires_at: float | None = None
    load_task: asyncio.Task | None = None
    close_task: asyncio.Task | None = None
    watch_task: asyncio.Task | None = None
    exit_recorded: bool = False
    devices: frozenset[str] = field(default_factory=frozenset)
    last_used: float = 0
    slot_overrides: dict = field(default_factory=dict)


@dataclass(eq=False)
class _Intent:
    name: str
    aborted: bool = False
    entry: _Generation | None = None
    load_failure: tuple[ModelDefinition, BaseException] | None = None


async def _settle_owned(task):
    """Let an owned cleanup finish even when its caller is cancelled."""
    cancelled = False
    while True:
        try:
            result = await asyncio.shield(task)
            break
        except asyncio.CancelledError:
            if task.done():
                raise
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError
    return result


class NativeResidency:
    """One current version per virtual name; retired versions still use capacity.

    References are reserved before awaiting a shared load and retained while
    the caller waits on the worker's single transport slot. There is no second
    inference queue here. Call expire() from the owner's janitor.
    """

    def __init__(self, resolver: Callable[[str, int | None], Awaitable[ModelDefinition]], *,
                 max_loaded_models: int | None = None, device_limits=(), worker_factory=NativeWorker, clock=time.monotonic,
                 generation_numbers=None):
        max_loaded_models, limits = capacity_config(max_loaded_models, device_limits)
        self._resolve = resolver
        self._factory = worker_factory
        self._clock = clock
        self.max_loaded_models = max_loaded_models
        self._device_mode = max_loaded_models == 0
        self._device_limits = {row.name: row.max_loaded_models for row in limits}
        self._unavailable_warned = set()
        self._condition = asyncio.Condition()
        self._numbers = generation_numbers if generation_numbers is not None else itertools.count(1)
        self._entries: dict[int, _Generation] = {}
        self._current: dict[str, _Generation] = {}
        self._intents: set[_Intent] = set()
        self._slot_changes: dict[str, _Intent] = {}
        self._closing = False
        self._shutdown_task: asyncio.Task | None = None
        self._tasks: set[asyncio.Task] = set()
        self.failures = deque(maxlen=32)

    @property
    def closed(self):
        return self._closing

    @property
    def occupied(self):
        return len(self._entries)

    def _owned(self, coroutine):
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)

        def finished(done):
            self._tasks.discard(done)
            if not done.cancelled():
                done.exception()  # Still re-raised for callers awaiting this task.

        task.add_done_callback(finished)
        return task

    def _ensure_open(self):
        if self._closing:
            raise ResidencyClosed("Native model manager is shutting down")

    async def _close_protection(self, definition):
        if definition is not None and definition.protection is not None:
            await _settle_owned(self._owned(asyncio.to_thread(definition.protection.close)))

    def _forget_current(self, entry):
        if self._current.get(entry.definition.name) is entry:
            del self._current[entry.definition.name]

    def _record_failure(self, entry, phase, error):
        self.failures.append({"generation": entry.number, "model": entry.definition.name,
                              "phase": phase, "error": str(error)[:8192]})
        logger.error("Native model %s generation %s %s: %s", entry.definition.name, entry.number, phase, error)

    def _finish_closed(self, entry):
        entry.state = "closed"
        self._forget_current(entry)
        self._entries.pop(entry.number, None)
        self._condition.notify_all()

    def _schedule_close(self, entry):
        if entry.close_task is None:
            entry.state = "closing"
            entry.close_task = self._owned(self._close_entry(entry))

    def _retire(self, entry, reason, *, force=False):
        entry.retired = True
        entry.reason = entry.reason or reason
        entry.expires_at = None
        self._forget_current(entry)
        if entry.state not in ("closing", "cleanup_failed", "closed"):
            entry.state = "draining"
        if not entry.loaded:
            # Replacements let already-admitted callers finish loading their
            # snapshot. Explicit unload/shutdown cancels all loading waiters.
            if force or not entry.refs:
                entry.error = ModelUnloaded(f"Model {entry.definition.name!r} was retired during load ({reason})")
                if entry.load_task is not None and not entry.load_task.done():
                    entry.load_task.cancel()
                self._schedule_close(entry)  # Also handles cancellation before the load task starts.
        elif force or not entry.refs:
            self._schedule_close(entry)
        self._condition.notify_all()

    def _expire_locked(self):
        now = self._clock()
        for entry in list(self._entries.values()):
            if (not entry.retired and entry.loaded and not entry.refs
                    and entry.expires_at is not None and entry.expires_at <= now):
                self._retire(entry, "TTL expired")

    def _device_admission_locked(self, devices, *, exclude=None):
        entries = [entry for entry in self._entries.values() if entry is not exclude]
        blocked = {name for name in devices
                   if (limit := self._device_limits.get(name, self._device_limits.get(None, 1))) > 0
                   and sum(name in entry.devices for entry in entries) >= limit}
        if not blocked:
            return True
        logger.debug('Waiting for device capacity: %s', sorted(blocked))
        affected = [entry for entry in entries if blocked.intersection(entry.devices)]
        if any(entry.state == 'cleanup_failed' for entry in affected):
            raise ModelCleanupError(f'Device capacity {sorted(blocked)} is held by failed cleanup')
        # A close/load already in progress can free capacity. Never retire
        # extra workers while waiting for that owned transition to settle.
        if not any(entry.retired or not entry.loaded for entry in affected):
            idle = [entry for entry in affected if not entry.refs]
            victim = min(idle or affected, key=lambda entry: (entry.last_used, entry.number))
            logger.info('Device capacity %s: replacing model %s generation %s; leases=%s',
                        sorted(blocked), victim.definition.name, victim.number, victim.refs)
            self._retire(victim, 'device capacity replacement')
        return False

    async def _reserve_candidate(self, entry, candidate):
        """AutomaticWorker calls only before spawn, after old child cleanup."""
        devices = worker_devices(candidate)
        async with self._condition:
            # The preceding attempt is reaped before this transfer. A failed
            # cleanup never reaches here and keeps its old reservation.
            entry.devices = frozenset()
            self._condition.notify_all()
            while True:
                self._ensure_open()
                if entry.error is not None or entry.close_task is not None:
                    raise ModelUnloaded('Generation retired while waiting for device capacity')
                if self._device_admission_locked(devices, exclude=entry):
                    entry.devices = devices
                    logger.info('Device capacity reserved for %s generation %s: %s',
                                entry.definition.name, entry.number, sorted(devices))
                    return
                await self._condition.wait()

    def _observe_devices(self, selectors):
        # Only called after an existing, successful complete discovery. No
        # config-time hardware probe or assumption after a failed discovery.
        available = set(selectors) | {'CPU'}
        for name in self._device_limits:
            if name is not None and name not in available and name not in self._unavailable_warned:
                self._unavailable_warned.add(name)
                logger.warning('Configured device %s is unavailable in this worker discovery; '
                               'its capacity setting is retained', name)

    async def _load_entry(self, entry):
        try:
            await entry.worker.start()
        except BaseException as exc:
            failure = entry.error or exc
            try:
                await entry.worker.close()
                await self._close_protection(entry.definition)
            except BaseException as cleanup:
                async with self._condition:
                    self._forget_current(entry)
                    entry.retired, entry.state, entry.error = True, "cleanup_failed", cleanup
                    self._record_failure(entry, "cleanup", cleanup)
                    self._condition.notify_all()
                raise ModelCleanupError(f"Could not clean failed generation {entry.number}: {cleanup}") from cleanup
            async with self._condition:
                entry.error = failure
                self._finish_closed(entry)
                if not isinstance(failure, (asyncio.CancelledError, ModelUnloaded)):
                    self._record_failure(entry, "load", failure)
                    # Also notify callers whose definition I/O started before
                    # this load failed but has not reached admission yet.
                    for intent in self._intents:
                        if intent.name == entry.definition.name and intent.entry is None:
                            intent.load_failure = (entry.definition, failure)
            if isinstance(failure, asyncio.CancelledError):
                raise ModelUnloaded(f"Model {entry.definition.name!r} load was cancelled") from exc
            raise failure
        async with self._condition:
            entry.loaded = True
            entry.state = "draining" if entry.retired else "ready"
            entry.watch_task = self._owned(self._watch_exit(entry))
            if not entry.refs:
                if entry.retired or self._closing or entry.keep_alive == 0:
                    self._retire(entry, entry.reason or "zero keep_alive")
                else:
                    entry.expires_at = None if entry.keep_alive is None else self._clock() + entry.keep_alive
            self._condition.notify_all()
        return entry

    async def _watch_exit(self, entry):
        code = await entry.worker.wait_for_exit()
        async with self._condition:
            if entry.state not in ("closed", "closing", "cleanup_failed"):
                entry.error = WorkerExited(code, entry.worker.diagnostics)
                if not entry.exit_recorded:
                    self._record_failure(entry, "exit", entry.error)
                    entry.exit_recorded = True
                self._retire(entry, "worker exited", force=True)
            self._condition.notify_all()

    async def _close_entry(self, entry):
        try:
            if entry.load_task is not None and not entry.load_task.done():
                await asyncio.gather(entry.load_task, return_exceptions=True)
            await entry.worker.close()
            await self._close_protection(entry.definition)
        except BaseException as exc:
            async with self._condition:
                entry.state, entry.error = "cleanup_failed", exc
                self._record_failure(entry, "cleanup", exc)
                self._condition.notify_all()
            raise ModelCleanupError(f"Could not clean generation {entry.number}: {exc}") from exc
        async with self._condition:
            self._finish_closed(entry)

    async def _release(self, entry):
        async with self._condition:
            entry.refs -= 1
            assert entry.refs >= 0
            if not entry.refs and entry.number in self._entries:
                entry.last_used = self._clock()
                if entry.retired:
                    if entry.state not in ("closing", "cleanup_failed"):
                        self._retire(entry, entry.reason or "retired")
                elif entry.loaded:
                    if entry.keep_alive == 0:
                        self._retire(entry, "zero keep_alive")
                    else:
                        entry.expires_at = None if entry.keep_alive is None else self._clock() + entry.keep_alive
            self._condition.notify_all()

    async def _claim(self, name, num_ctx, keep_alive, operation, runtime_overrides):
        intent = _Intent(name)
        claimed = None
        async with self._condition:
            self._ensure_open()
            self._intents.add(intent)
        try:
            claimed = await self._claim_intent(intent, num_ctx, keep_alive, operation, runtime_overrides)
            return claimed
        finally:
            try:
                await _settle_owned(self._owned(self._forget_intent(intent)))
            except BaseException:
                # Cancellation after admission but before lease delivery must
                # release the reference which the caller never received.
                if claimed is not None:
                    await _settle_owned(self._owned(self._release(claimed)))
                raise

    async def _forget_intent(self, intent):
        async with self._condition:
            self._intents.discard(intent)
            if self._slot_changes.get(intent.name) is intent:
                del self._slot_changes[intent.name]
                self._condition.notify_all()

    async def _claim_intent(self, intent, num_ctx, keep_alive, operation, runtime_overrides):
        name = intent.name
        explicit_slots = "parallel" in runtime_overrides
        ignored_resident = retiring_resident = None
        pinned_error = None
        while True:
            async with self._condition:
                self._ensure_open()
                if intent.aborted:
                    raise ModelUnloaded(f"Model {name!r} was unloaded before admission")
                if self._slot_changes.get(name, intent) is not intent:
                    await self._condition.wait()
                    continue
                self._expire_locked()
                resident = self._current.get(name) or retiring_resident
                pinned = (resident.slot_overrides if resident is not None
                          and resident is not ignored_resident and not explicit_slots else {})
            overrides = {**pinned, **runtime_overrides}
            if num_ctx is not None and "n_ctx" not in runtime_overrides:
                overrides.pop("n_ctx", None)
            definition, entry = None, None
            transferred, admitted = False, False
            try:
                try:
                    try:
                        definition = await self._resolve(
                            name, num_ctx, **({"runtime_overrides": overrides} if overrides else {}))
                    except Exception as exc:
                        if pinned:
                            # Recheck the stored definition without the pin if
                            # a changed model/config may have invalidated it.
                            ignored_resident, pinned_error = resident, exc
                            continue
                        if not runtime_overrides:
                            await self.unload(name)
                        raise
                    if definition.name != name:
                        raise ValueError("Resolver returned a different public model name")
                    expected_mode = {"text_embedding": "embedding", "asr": "generation", "tts": "generation"}.get(operation, operation)
                    if operation is not None and definition.resolved.launch.mode != expected_mode:
                        raise ValueError(f"Model {name!r} is not configured for {operation}")
                    if operation in ('asr', 'tts') and definition.resolved.launch.mmproj is None:
                        purpose = 'transcription' if operation == 'asr' else 'speech synthesis'
                        raise ValueError(f"Model {name!r} requires an audio projector for {purpose}")
                    if operation == 'text_embedding':
                        embedding_contract(definition.metadata, definition.resolved.launch.pooling_type)
                    async with self._condition:
                        self._ensure_open()
                        if intent.aborted:
                            raise ModelUnloaded(f"Model {name!r} was unloaded before admission")
                        if self._slot_changes.get(name, intent) is not intent:
                            continue
                        if intent.load_failure is not None and intent.load_failure[0].same_version(definition):
                            raise intent.load_failure[1]
                        self._expire_locked()
                        entry = self._current.get(name)
                        # A concurrent preload can publish an override while the
                        # definition is being resolved outside the residency lock.
                        pin_owner = entry or retiring_resident
                        current_pin = (pin_owner.slot_overrides if pin_owner is not None
                                       and pin_owner is not ignored_resident and not explicit_slots else {})
                        if current_pin != pinned or (pinned and pin_owner is not resident):
                            continue
                        if pinned and definition.fingerprint != resident.definition.fingerprint:
                            ignored_resident = resident
                            continue
                        if (pinned_error is not None and pin_owner is not None and pin_owner is ignored_resident
                                and definition.fingerprint == pin_owner.definition.fingerprint):
                            raise pinned_error
                        launch = definition.resolved.launch
                        if entry is not None and not entry.definition.same_version(definition):
                            if pinned or explicit_slots or entry.definition.resolved.launch.parallel != launch.parallel:
                                self._slot_changes[name] = intent
                                retiring_resident = entry
                            self._retire(entry, "definition changed")
                            entry = None
                        if entry is not None and entry.loaded and entry.worker.state != "ready":
                            entry.error = self._worker_failure(entry)
                            if not entry.exit_recorded:
                                self._record_failure(entry, "exit", entry.error)
                                entry.exit_recorded = True
                            if pinned:
                                self._slot_changes[name] = intent
                                retiring_resident = entry
                            self._retire(entry, "worker exited", force=True)
                            entry = None
                        if entry is None:
                            predecessors = [previous for previous in self._entries.values()
                                            if previous.definition.name == name and
                                            previous.definition.resolved.launch.parallel != launch.parallel]
                            if predecessors:
                                if any(previous.state == "cleanup_failed" for previous in predecessors):
                                    raise ModelCleanupError(f"Could not replace the previous worker for {name!r}")
                                # Keep later callers from starting a competing
                                # generation during this slot-count change.
                                self._slot_changes[name] = intent
                                await self._condition.wait()
                                continue
                            devices = (worker_devices(launch) if self._device_mode and launch.device is not None
                                       else frozenset())
                            if self._device_mode and devices and not self._device_admission_locked(devices):
                                await self._condition.wait()
                                continue
                            if not self._device_mode and len(self._entries) >= self.max_loaded_models:
                                if any(e.state == "cleanup_failed" for e in self._entries.values()):
                                    raise ModelCleanupError("Native capacity is held by a generation whose cleanup failed")
                                if self.max_loaded_models == 1:
                                    for other in list(self._entries.values()):
                                        if not other.retired:
                                            self._retire(other, "single-model replacement")
                                if any(e.retired or not e.loaded for e in self._entries.values()):
                                    await self._condition.wait()
                                    continue
                                raise ModelCapacityError(
                                    f"Loaded model limit reached ({self.max_loaded_models}). "
                                    "Unload a model first or increase TLLAMA_MAX_LOADED_MODELS."
                                )
                            if definition.protection is not None:
                                launch = replace(launch, resource_fds=tuple(dict.fromkeys(
                                    (*launch.resource_fds, *definition.protection.inherited_fds))))
                            worker = (AutomaticWorker(launch, worker_factory=self._factory,
                                      **({'before_attempt': lambda candidate: self._reserve_candidate(entry, candidate),
                                          'inventory_observer': self._observe_devices} if self._device_mode else {}))
                                      if launch.device is None else self._factory(launch))
                            entry = _Generation(next(self._numbers), definition, worker, slot_overrides=pinned)
                            entry.devices, entry.last_used = devices, self._clock()
                            self._entries[entry.number] = entry
                            self._current[name] = entry
                            entry.load_task = self._owned(self._load_entry(entry))
                            transferred = True
                        if explicit_slots:
                            entry.slot_overrides = {"parallel": launch.parallel}
                            if "n_ctx" in runtime_overrides or num_ctx is not None:
                                entry.slot_overrides["n_ctx"] = launch.n_ctx
                        if self._slot_changes.get(name) is intent:
                            del self._slot_changes[name]
                            self._condition.notify_all()
                        entry.refs += 1
                        admitted = True
                        intent.entry = entry
                        entry.keep_alive = keep_alive  # Latest admitted request sets policy.
                        entry.expires_at = None
                finally:
                    # A reused generation already owns its original snapshot.
                    # Validation failures, retries and unused resolutions must
                    # release their temporary pin outside the residency lock.
                    if not transferred:
                        await self._close_protection(definition)
                try:
                    await asyncio.shield(entry.load_task)
                except asyncio.CancelledError:
                    if entry.load_task.cancelled() and entry.error is not None:
                        raise entry.error
                    raise
                async with self._condition:
                    self._ensure_open()
                    if entry.error is not None:
                        raise entry.error
                    if entry.worker.state != "ready":
                        raise self._worker_failure(entry)
                return entry
            except BaseException:
                # This also covers cancellation during unused-pin cleanup,
                # after a reference was admitted but before load delivery.
                if admitted:
                    await _settle_owned(self._owned(self._release(entry)))
                raise

    @asynccontextmanager
    async def lease(self, name: str, *, num_ctx: int | None = None, keep_alive_seconds: float | None = 300,
                    operation: str | None = None, runtime_overrides=None):
        if operation not in (None, "generation", "embedding", "text_embedding", "decision", "asr", "tts"):
            raise ValueError("operation must be generation, embedding, text_embedding, decision, asr, tts or unset for load control")
        if keep_alive_seconds is not None and (
            isinstance(keep_alive_seconds, bool) or not isinstance(keep_alive_seconds, (int, float))
            or not math.isfinite(keep_alive_seconds) or keep_alive_seconds < 0
        ):
            raise ValueError("keep_alive_seconds must be nonnegative and finite, or None for pinned")
        entry = await self._claim(name, num_ctx, keep_alive_seconds, operation, freeze_values(runtime_overrides or {}))
        try:
            yield ModelLease(entry.number, entry.definition, entry.worker)
        finally:
            await _settle_owned(self._owned(self._release(entry)))

    async def preload(self, name: str, *, num_ctx=None, keep_alive_seconds=300, runtime_overrides=None):
        if keep_alive_seconds == 0 and not isinstance(keep_alive_seconds, bool):
            await self.unload(name)
            return None
        async with self.lease(name, num_ctx=num_ctx, keep_alive_seconds=keep_alive_seconds, runtime_overrides=runtime_overrides) as lease:
            return lease.generation

    def _worker_failure(self, entry):
        code = entry.worker.process.returncode if entry.worker.process is not None else None
        if code is not None:
            return WorkerExited(code, entry.worker.diagnostics)
        return WorkerError(f"Native generation {entry.number} is unavailable ({entry.worker.state})")

    async def unload(self, name: str) -> bool:
        async with self._condition:
            entries = [e for e in self._entries.values() if e.definition.name == name]
            intents = [i for i in self._intents if i.name == name and i.entry is None]
            for intent in intents:
                intent.aborted = True
            for entry in entries:
                self._retire(entry, "explicit unload", force=not entry.loaded)
            self._condition.notify_all()
            return bool(entries or intents)

    async def expire(self):
        async with self._condition:
            if not self._closing:
                self._expire_locked()

    async def wait_closed(self, generation: int):
        async with self._condition:
            while generation in self._entries:
                entry = self._entries[generation]
                if entry.state == "cleanup_failed":
                    raise ModelCleanupError(f"Generation {generation} cleanup failed: {entry.error}")
                await self._condition.wait()

    def snapshot(self) -> list[dict]:
        now = self._clock()
        return [{"generation": e.number, "model": e.definition.name, "state": e.state,
                 "leases": e.refs, "pid": e.worker.pid,
                 "retirement_reason": e.reason, "keep_alive": e.keep_alive,
                 "ttl_remaining": None if e.expires_at is None else max(0, e.expires_at - now),
                 "requested_context": e.definition.resolved.launch.n_ctx,
                 "effective_context": (e.worker.props or {}).get("default_generation_settings", {}).get("n_ctx") if e.loaded else None,
                 "error": str(e.error) if e.error is not None else None} for e in self._entries.values()]

    def resident_voices(self, name, fingerprint):
        """Use only the currently admitted worker's native /props evidence.

        This is a read of owned state, not a lease or a readiness probe. A
        draining or replaced worker must not advertise stale voice names.
        """
        for entry in self._entries.values():
            worker = entry.worker
            if (entry.definition.name != name or entry.state != 'ready' or entry.retired
                    or not entry.loaded or worker.state != 'ready'
                    or worker.process is None or worker.process.returncode is not None):
                continue
            stored = entry.definition.fingerprint
            if not isinstance(stored, Mapping) or any(stored.get(k) != v for k, v in fingerprint.items()):
                continue
            voices = (worker.props or {}).get('voices')
            if (isinstance(voices, list) and voices and
                    all(isinstance(voice, str) and voice.strip() and '\0' not in voice for voice in voices)):
                return list(dict.fromkeys(voices))
        return None

    def reporting_snapshot(self, *, detailed=True) -> list[dict]:
        """Copy owned generations without a lease, I/O, or changes to TTL.

        Metadata belongs to the admitted definition even when files change or
        disappear. Closing/draining generations remain visible until reaped.
        """
        now = self._clock()
        wall = datetime.now(timezone.utc)
        result = []
        for entry in self._entries.values():
            worker = entry.worker
            process = worker.process
            # A dead child has no buffers, even before the exit observer runs.
            if process is not None and process.returncode is not None:
                continue
            if entry.retired:
                expires = wall.isoformat()
            elif entry.expires_at is not None:
                expires = (wall + timedelta(seconds=min(NEVER_EXPIRES_SECONDS, max(0, entry.expires_at - now)))).isoformat()
            elif entry.keep_alive is None:
                expires = never_expires_at()
            else:
                expires = (wall + timedelta(seconds=min(NEVER_EXPIRES_SECONDS, entry.keep_alive))).isoformat()
            result.append({
                'generation':entry.number, 'model':entry.definition.name, 'state':entry.state,
                'pid':worker.pid, 'leases':entry.refs, 'expires_at':expires,
                'retirement_reason':entry.reason, 'file_info':_plain(entry.definition.file_info),
                'metadata':_plain(entry.definition.metadata) if detailed else {
                    key: entry.definition.metadata[key] for key in ('arch', 'parameter_size', 'params', 'bits')
                    if key in entry.definition.metadata},
                'context_length':(worker.props or {}).get('default_generation_settings', {}).get('n_ctx') if entry.loaded else None,
                **({'memory': worker.memory_snapshot(),
                    'expires_never': not entry.retired and entry.keep_alive is None,
                    'slots': {
                        'configured': entry.definition.resolved.launch.parallel,
                        'effective': (worker.props or {}).get('total_slots') if entry.loaded else None,
                        'active': getattr(worker, 'active_requests', None),
                        'waiting': getattr(worker, 'waiting_requests', None),
                        'requested_context': entry.definition.resolved.launch.n_ctx,
                    }}
                   if detailed else {'memory_sizes': worker.memory_sizes()}),
            })
        return result

    async def shutdown(self):
        self._closing = True
        if self._shutdown_task is None:
            self._shutdown_task = asyncio.create_task(self._shutdown())
        await _settle_owned(self._shutdown_task)

    async def _shutdown(self):
        async with self._condition:
            entries = list(self._entries.values())
            for entry in entries:
                self._retire(entry, "shutdown", force=True)
            tasks = [task for e in entries for task in (e.load_task, e.close_task) if task is not None]
            self._condition.notify_all()
        await asyncio.gather(*tasks, return_exceptions=True)
        # Worker close owns reaping; observers must not outlive shutdown even
        # when an OS cleanup failure kept a generation quarantined.
        for entry in entries:
            if entry.watch_task is not None and not entry.watch_task.done():
                entry.watch_task.cancel()
        await asyncio.gather(*(e.watch_task for e in entries if e.watch_task is not None), return_exceptions=True)
        async with self._condition:
            if self._entries:
                raise ModelCleanupError("Native shutdown could not clean every owned generation")
