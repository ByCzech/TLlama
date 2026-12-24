"""One GGUF header scan per file revision, shared by all metadata callers."""

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
import json
from pathlib import Path
import threading

import pytest

from tllama import backend
from tllama.helpers.metadata_cache import get_metadata_cache_path, load_metadata_cache
from tllama.model_definitions import create_definition
from tllama.repository_store import prepare_group
from test_model_create import gguf_file


def cold_model(manager, tmp_path, name, *, arch='llama'):
    path, = manager.repository.publish(prepare_group([
        gguf_file(tmp_path / (name + '.gguf'), arch=arch)]))
    definition = '[llm]\nmodel=' + json.dumps(manager.repository.relative_path(path).as_posix())
    create_definition(manager, name, definition, {})
    get_metadata_cache_path(manager.metadata_cache_dir, path).unlink()
    return path, definition


def observe_waiters(monkeypatch, count):
    """Wait for actual joins rather than depending on scheduler timing."""
    joined = threading.Event()
    lock = threading.Lock()
    calls = []

    class ObservedFuture(Future):
        def result(self, timeout=None):
            with lock:
                calls.append(self)
                if len(calls) == count:
                    joined.set()
            return super().result(timeout)

    monkeypatch.setattr(backend, 'Future', ObservedFuture)
    return joined, calls


async def wait_event(event):
    assert await asyncio.to_thread(event.wait, 5), 'metadata operation did not reach expected stage'


async def test_concurrent_listings_alias_and_admission_share_one_scan_and_save(manager, tmp_path, monkeypatch):
    weights, definition = cold_model(manager, tmp_path, 'model')
    create_definition(manager, 'alias', definition + '\n[system]\nprompt="alias override"\n', {})
    entered, release = threading.Event(), threading.Event()
    joined, joins = observe_waiters(monkeypatch, 7)
    reads, saves = [], []
    original_read = manager._get_model_metadata_sync
    original_save = backend.save_metadata_cache

    def scan(path):
        reads.append(Path(path))
        entered.set()
        assert release.wait(5)
        return original_read(path)

    def save(*args, **kwargs):
        saves.append(args[2])
        return original_save(*args, **kwargs)

    monkeypatch.setattr(manager, '_get_model_metadata_sync', scan)
    monkeypatch.setattr(backend, 'save_metadata_cache', save)
    owner = asyncio.create_task(manager.list_local_models_with_metadata())
    waiters = []
    try:
        await wait_event(entered)
        waiters = [asyncio.create_task(manager.list_local_models_with_metadata()) for _ in range(5)]
        waiters.append(asyncio.create_task(manager.get_model_metadata('alias')))
        # Exercise admission up to the worker boundary, without spawning it.
        waiters.append(asyncio.create_task(asyncio.to_thread(
            manager._resolve_native_definition_sync, 'model', 2048)))
        await wait_event(joined)
        assert len(set(joins)) == 1 and reads == [weights]
    finally:
        release.set()
        values = await asyncio.gather(owner, *waiters, return_exceptions=True)
    for result in values[:-2]:
        assert {item['id'] for item in result} == {'model', 'alias'}
        assert {item['id']: item.get('default_system_prompt') for item in result} == {
            'model': None, 'alias': 'alias override'}
    assert values[-2]['default_system_prompt'] == 'alias override'
    assert values[-1].metadata['arch'] == 'llama'
    assert reads == [weights] and saves == [weights]
    assert load_metadata_cache(manager.metadata_cache_dir, weights)['arch'] == 'llama'
    assert manager._metadata_flights == {}


async def test_cancelled_async_reader_does_not_cancel_shared_scan(manager, tmp_path, monkeypatch):
    weights, _ = cold_model(manager, tmp_path, 'model')
    entered, release = threading.Event(), threading.Event()
    joined, _ = observe_waiters(monkeypatch, 1)
    original_read = manager._get_model_metadata_sync
    reads = []

    def scan(path):
        reads.append(Path(path))
        entered.set()
        assert release.wait(5)
        return original_read(path)

    monkeypatch.setattr(manager, '_get_model_metadata_sync', scan)
    owner = asyncio.create_task(manager.get_model_metadata('model'))
    waiter = None
    try:
        await wait_event(entered)
        waiter = asyncio.create_task(asyncio.to_thread(manager._read_metadata_for_path, weights))
        await wait_event(joined)
        owner.cancel()
        await asyncio.sleep(0)
        assert not waiter.done()
    finally:
        release.set()
        result = await asyncio.gather(owner, *([waiter] if waiter is not None else []),
                                      return_exceptions=True)
    assert isinstance(result[0], asyncio.CancelledError)
    assert result[1]['arch'] == 'llama'
    assert reads == [weights] and not manager._metadata_flights
    assert (await manager.get_model_metadata('model'))['arch'] == 'llama'
    assert reads == [weights]


def test_repository_transaction_can_join_before_cache_publication(manager, tmp_path, monkeypatch):
    weights, _ = cold_model(manager, tmp_path, 'model')
    entered, release = threading.Event(), threading.Event()
    joined, _ = observe_waiters(monkeypatch, 1)
    original_read = manager._get_model_metadata_sync
    reads = []

    def scan(path):
        reads.append(Path(path))
        entered.set()
        assert release.wait(5)
        return original_read(path)

    def transaction():
        # copy/helper attachment already holds this lock when it reads.
        with manager.repository.lock(timeout=5):
            return manager._read_metadata_for_path(weights)

    monkeypatch.setattr(manager, '_get_model_metadata_sync', scan)
    with ThreadPoolExecutor(max_workers=2) as pool:
        owner = pool.submit(manager._read_metadata_for_path, weights)
        try:
            assert entered.wait(5)
            reader = pool.submit(transaction)
            assert joined.wait(5)
        finally:
            release.set()
        assert reader.result(timeout=5) == owner.result(timeout=5)
    assert reads == [weights]
    assert load_metadata_cache(manager.metadata_cache_dir, weights)['arch'] == 'llama'
    assert not manager._metadata_flights


def test_independent_gguf_reads_are_not_serialized(manager, tmp_path, monkeypatch):
    first, _ = cold_model(manager, tmp_path, 'first')
    second, _ = cold_model(manager, tmp_path, 'second', arch='bert')
    barrier = threading.Barrier(2)
    original = manager._get_model_metadata_sync

    def scan(path):
        barrier.wait(timeout=5)
        return original(path)

    monkeypatch.setattr(manager, '_get_model_metadata_sync', scan)
    with ThreadPoolExecutor(max_workers=2) as pool:
        values = list(pool.map(manager._read_metadata_for_path, [first, second]))
    assert [value['arch'] for value in values] == ['llama', 'bert']


def test_shared_failed_scan_is_retryable(manager, tmp_path, monkeypatch):
    weights, _ = cold_model(manager, tmp_path, 'model')
    entered, release = threading.Event(), threading.Event()
    joined, _ = observe_waiters(monkeypatch, 1)
    original = manager._get_model_metadata_sync
    reads = []

    def scan(path):
        reads.append(Path(path))
        if len(reads) == 1:
            entered.set()
            assert release.wait(5)
            raise OSError('temporary header error')
        return original(path)

    monkeypatch.setattr(manager, '_get_model_metadata_sync', scan)
    with ThreadPoolExecutor(max_workers=2) as pool:
        owner = pool.submit(manager._read_metadata_for_path, weights)
        try:
            assert entered.wait(5)
            waiter = pool.submit(manager._read_metadata_for_path, weights)
            assert joined.wait(5)
        finally:
            release.set()
        for request in (owner, waiter):
            with pytest.raises(OSError, match='temporary header error'):
                request.result(timeout=5)
    assert reads == [weights] and not manager._metadata_flights
    assert load_metadata_cache(manager.metadata_cache_dir, weights) is None
    assert manager._read_metadata_for_path(weights)['arch'] == 'llama'
    assert reads == [weights, weights]


def test_changed_file_does_not_publish_stale_header(manager, tmp_path, monkeypatch):
    # A legacy, test-owned local filename can be updated in place.
    path = gguf_file(manager.local_models_dir / 'mutable.gguf', arch='llama')
    original = manager._get_model_metadata_sync
    reads, saves = [], []
    original_save = backend.save_metadata_cache

    def scan(source):
        value = original(source)
        reads.append(value['arch'])
        if len(reads) == 1:
            replacement = gguf_file(tmp_path / 'replacement.gguf', arch='bert')
            replacement.replace(path)
        return value

    def save(*args, **kwargs):
        saves.append(args[3]['arch'])
        return original_save(*args, **kwargs)

    monkeypatch.setattr(manager, '_get_model_metadata_sync', scan)
    monkeypatch.setattr(backend, 'save_metadata_cache', save)
    assert manager._read_metadata_for_path(path)['arch'] == 'bert'
    assert reads == ['llama', 'bert'] and saves == ['bert']
    assert load_metadata_cache(manager.metadata_cache_dir, path)['arch'] == 'bert'
