"""Offline show metadata from real GGUF files, without loading model weights."""

import gguf
import numpy as np
import pytest

from tllama.helpers.metadata_cache import load_metadata_cache
from tllama.routers import ollama


def write_header(path, arch='llama', *, shard=None, count=2):
    writer = gguf.GGUFWriter(str(path), arch=arch)
    if shard is not None:
        writer.add_uint16('split.no', shard)
        writer.add_uint16('split.count', count)
    writer.add_uint32(f'{arch}.context_length', 4096)
    writer.add_uint8('custom.uint8', 42)
    writer.add_float32('custom.nonfinite', float('nan'))
    writer.add_string('general.author', 'Actual author')
    writer.add_array('custom.singleton', [7])
    writer.add_array('tokenizer.ggml.tokens', ['first', 'second'])
    writer.add_array('custom.flags', [True, False])
    writer.add_tensor(f'blk.{shard or 0}.weight', np.zeros((2, 3), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


@pytest.fixture
def show_model(manager, monkeypatch, client):
    monkeypatch.setattr(ollama, 'model_manager', manager)
    main = [write_header(manager.local_models_dir / f'm-0000{i+1}-of-00002.gguf', shard=i)
            for i in range(2)]
    projector = write_header(manager.local_models_dir / 'p.gguf', 'clip')
    model = manager.local_models_dir / 'm.toml'
    model.write_text(f'[llm]\nmodel="Local/{main[0].name}"\n[mmproj]\nmodel="Local/{projector.name}"\n')
    return manager, client, main, projector, model


@pytest.mark.parametrize('verbose', [False, True])
def test_show_full_scalar_metadata_and_opt_in_arrays_tensors(show_model, verbose):
    manager, client, main, projector, _ = show_model
    response = client.post('/api/show', json={'model': 'm', 'verbose': verbose})
    assert response.status_code == 200, response.text
    data = response.json()
    for key in ('model_info', 'projector_info'):
        info = data[key]
        assert info['general.author'] == 'Actual author'
        assert info['custom.uint8'] == 42
        assert info['custom.nonfinite'] is None
        assert 'GGUF.version' not in info
        if verbose:
            assert info['custom.singleton'] == [7]
            assert info['custom.flags'] == [True, False]
            assert info['tokenizer.ggml.tokens'] == ['first', 'second']
        else:
            assert 'custom.singleton' not in info and 'tokenizer.ggml.tokens' not in info
    if verbose:
        assert data['tensors'] == [
            {'name': f'blk.{i}.weight', 'type': 'F32', 'shape': [3, 2]} for i in range(2)]
    else:
        assert 'tensors' not in data
    for path in (main[0], projector):
        cached = load_metadata_cache(manager.metadata_cache_dir, path, repository=manager.repository)
        assert 'custom.singleton' not in cached['metadata_raw']
        assert 'tokenizer.ggml.tokens' not in cached['metadata_raw']
        assert 'tensors' not in cached
    assert not manager.native_snapshot()


def test_verbose_helper_reports_its_own_tensor_inventory(show_model):
    manager, client, _, projector, _ = show_model
    (manager.local_models_dir / 'helper.toml').write_text('[mmproj]\nmodel="Local/p.gguf"\n')
    data = client.post('/api/show', json={'model': 'helper', 'verbose': True}).json()
    assert data['model_info']['general.architecture'] == 'clip'
    assert data['projector_info'] == {}
    assert data['tensors'] == [{'name': 'blk.0.weight', 'type': 'F32', 'shape': [3, 2]}]
    assert not manager.native_snapshot()


def test_verbose_do_not_publish_incomplete_inventory(show_model, monkeypatch):
    from tllama import backend
    manager, client, main, _, _ = show_model
    original = backend.read_gguf_show
    def fail_primary(paths, *, tensors):
        if tensors:
            raise ValueError('incomplete tensor header')
        return original(paths, tensors=tensors)
    monkeypatch.setattr(backend, 'read_gguf_show', fail_primary)
    response = client.post('/api/show', json={'model': 'm', 'verbose': True})
    assert response.status_code == 200
    data = response.json()
    assert 'tensors' not in data
    assert data['model_info']['general.author'] == 'Actual author'
    assert data['projector_info']['custom.singleton'] == [7]


@pytest.mark.parametrize('server, local, expected', [
    (0, None, None), (8192, None, 8192), (2048, 1024, 1024), (8192, 0, None),
])
def test_show_context_is_explicit_per_slot_not_trained_or_total(show_model, server, local, expected):
    from dataclasses import replace
    manager, client, _, _, definition = show_model
    manager.config = replace(manager.config, context_length=server)
    definition.write_text(definition.read_text() + '[runtime]\nparallel=4\n' +
                          (f'n_ctx={local}\n' if local is not None else ''))
    response = client.post('/api/show', json={'model': 'm'})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data.get('serving_context_length') == expected
    assert data['model_info']['llama.context_length'] == 4096
    assert not manager.native_snapshot()


def test_show_voices_only_for_matching_live_generation(show_model):
    from types import SimpleNamespace
    from tllama.helpers.metadata_cache import build_model_file_fingerprint
    manager, client, main, projector, definition = show_model
    body = {'model': 'm'}
    assert 'voices' not in client.post('/api/show', json=body).json()
    fingerprint = {'toml': manager._toml_fingerprint_for_reference('m'),
                   'model': build_model_file_fingerprint(main[0], repository=manager.repository),
                   'projector': build_model_file_fingerprint(projector, repository=manager.repository)}
    worker = SimpleNamespace(props={'voices': ['female', 'male']}, state='ready',
                             process=SimpleNamespace(returncode=None))
    entry = SimpleNamespace(definition=SimpleNamespace(name='m', fingerprint=fingerprint),
                            worker=worker, loaded=True, retired=False, state='ready')
    manager._native._entries[1] = entry
    try:
        assert client.post('/api/show', json=body).json()['voices'] == ['female', 'male']
        worker.props['voices'] = ['female', 1]
        assert 'voices' not in client.post('/api/show', json=body).json()
        worker.props['voices'] = ['female', 'male']
        entry.retired = True
        assert 'voices' not in client.post('/api/show', json=body).json()
        entry.retired = False
        worker.process.returncode = 1
        assert 'voices' not in client.post('/api/show', json=body).json()
        worker.process.returncode = None
        definition.write_text(definition.read_text() + '# new revision\n')
        assert 'voices' not in client.post('/api/show', json=body).json()
    finally:
        manager._native._entries.clear()
