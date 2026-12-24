from hashlib import sha256
import json

import gguf
import httpx
import pytest

from tllama.main import app
from tllama.routers import ollama
from tllama.helpers.model_toml import parse_model_toml
from tllama.model_definitions import create_definition
from tllama.repository_store import prepare_group
from test_model_create import gguf_file


@pytest.fixture
async def api(manager, monkeypatch):
    monkeypatch.setattr(ollama, 'model_manager', manager)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        yield client


async def stage(api, path):
    content = path.read_bytes()
    digest = 'sha256:' + sha256(content).hexdigest()
    result = await api.post('/api/blobs/' + digest, content=content,
                            headers={'Content-Type': 'application/octet-stream'})
    assert result.status_code == 201
    return digest


def spec(manager, name):
    return parse_model_toml((manager.local_models_dir / (name + '.toml')).read_text())


@pytest.fixture
def base(manager, tmp_path):
    path, = manager.repository.publish(prepare_group([gguf_file(tmp_path / 'base.gguf')]))
    text = '# base comment\n[llm]\nmodel=' + json.dumps(path.relative_to(manager.models_dir).as_posix()) + '\n'
    text += '[sampling]\ntemperature=0.4\n[system]\nprompt="base"\n'
    create_definition(manager, 'base', text, {})
    return path


async def test_local_source_shares_data_and_preserves_defaults(api, manager, base):
    original = base.stat()
    response = await api.post('/api/create', json={
        'model': 'different', 'from': 'base', 'stream': False,
        'system': 'new', 'parameters': {'num_ctx': 16384, 'type_kv': 'q8_0', 'runtime.parallel': 2},
    })
    assert response.status_code == 200, response.text
    assert response.json()['status'] == 'success'
    model = spec(manager, 'different')
    assert model.llm_model == spec(manager, 'base').llm_model
    assert model.sampling == {'temperature': .4} and model.system_prompt == 'new'
    assert model.runtime == {'n_ctx': 16384, 'type_kv': 'q8_0', 'parallel': 2}
    assert '# base comment' in model.document.as_string()
    assert spec(manager, 'base').system_prompt == 'base'
    assert base.stat().st_ino == original.st_ino
    assert (await api.post('/api/create', json={'model': 'different', 'from': 'base'})).status_code == 409


async def test_files_shards_and_projector_are_grouped_without_filename_role_guess(api, manager, tmp_path):
    paths = [gguf_file(tmp_path / f'model-{i+1:05d}-of-00002.gguf', shard=i, count=2) for i in range(2)]
    paths.append(gguf_file(tmp_path / 'unusual.gguf', arch='clip'))
    files = {path.name: await stage(api, path) for path in reversed(paths)}
    response = await api.post('/api/create', json={'model': 'multi', 'files': files,
                                                     'parameters': {'num_ctx': 2048}})
    assert response.status_code == 200, response.text
    assert response.headers['content-type'].startswith('application/x-ndjson')
    assert [json.loads(line)['status'] for line in response.text.splitlines()] == ['success']
    model = spec(manager, 'multi')
    assert model.llm_model.endswith('weights-00001-of-00002.gguf')
    assert model.mmproj_model.endswith('weights.gguf')
    assert (manager.models_dir / model.llm_model).read_bytes() == paths[0].read_bytes()
    assert (manager.models_dir / model.mmproj_model).read_bytes() == paths[2].read_bytes()
    # Published blobs can be reused even after upload aliases have been removed.
    assert (await api.post('/api/create', json={'model': 'reuse', 'files': files})).status_code == 200
    assert spec(manager, 'reuse').llm_model == model.llm_model


async def test_single_lora_adapter_uses_existing_canonical_runtime_reference(api, manager, base, tmp_path):
    path = tmp_path / 'adapter.gguf'
    writer = gguf.GGUFWriter(str(path), arch='llama')
    writer.add_string('general.type', 'adapter')
    writer.add_string('adapter.type', 'lora')
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()
    digest = await stage(api, path)
    response = await api.post('/api/create', json={'model': 'lora', 'from': 'base',
        'adapters': {path.name: digest}, 'parameters': {'lora_scale': .5}, 'stream': False})
    assert response.status_code == 200, response.text
    runtime = spec(manager, 'lora').runtime
    assert runtime['lora_scale'] == .5
    assert (manager.models_dir / runtime['lora_path']).read_bytes() == path.read_bytes()
    assert 'lora_path' not in spec(manager, 'base').runtime


@pytest.mark.parametrize('bad,expected', [
    ({'from': '/etc/passwd'}, 400),
    ({'from': 'missing'}, 404),
    ({'from': 'base', 'template': '{{ .Prompt }}'}, 400),
    ({'from': 'base', 'messages': []}, 400),
    ({'from': 'base', 'parameters': {'invalid': 1}}, 400),
    ({'files': {'else.gguf': 'sha256:' + '1'*64}}, 404),
    ({'files': {'../model.gguf': 'sha256:' + '1'*64}}, 400),
    ({'from': 'base', 'adapters': {'a.gguf': 'sha256:' + '1'*64, 'b.gguf': 'sha256:' + '2'*64}}, 400),
])
async def test_invalid_structured_create_has_no_definition(api, manager, base, bad, expected):
    response = await api.post('/api/create', json={'model': 'invalid', **bad})
    assert response.status_code == expected, response.text
    assert not (manager.local_models_dir / 'invalid.toml').exists()



@pytest.mark.parametrize('stream', [False, True])
async def test_missing_local_source_returns_actionable_404(api, manager, stream):
    response = await api.post('/api/create', json={
        'model': 'new', 'from': 'qwen3:8b', 'stream': stream,
    })
    assert response.status_code == 404
    error = response.json()['error']
    assert 'qwen3:8b' in error and 'existing local model' in error and 'Ollama registry' in error
    assert str(manager.models_dir) not in error
    assert not (manager.local_models_dir / 'new.toml').exists()


@pytest.mark.parametrize('stream', [False, True])
async def test_ollama_sdk_creates_from_local_model(api, manager, base, monkeypatch, stream):
    from contextlib import aclosing
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
        monkeypatch.delenv(key, raising=False)
    sdk = pytest.importorskip('ollama')
    client = sdk.AsyncClient(host='http://test', transport=httpx.ASGITransport(app=app), trust_env=False)
    try:
        response = await client.create(model='sdk-derived', from_='base', stream=stream,
                                       parameters={'num_ctx': 8192, 'type_kv': 'q8_0', 'runtime.parallel': 2})
        if stream:
            async with aclosing(response):
                statuses = [event.status async for event in response]
            assert statuses == ['success']
        else:
            assert response.status == 'success'
    finally:
        await client._client.aclose()
    model = spec(manager, 'sdk-derived')
    assert model.llm_model == spec(manager, 'base').llm_model
    assert model.runtime == {'n_ctx': 8192, 'type_kv': 'q8_0', 'parallel': 2}

async def test_native_definition_parameters_apply_during_preflight_and_publication(api, manager, base):
    text = (manager.local_models_dir / 'base.toml').read_text()
    payload = {'model': 'custom', 'definition': text, 'parameters': {'num_ctx': 2048}}
    response = await api.post('/api/create', json={**payload, 'dry_run': True})
    assert response.json()['status'] == 'ready'
    assert not (manager.local_models_dir / 'custom.toml').exists()
    response = await api.post('/api/create', json=payload)
    assert response.status_code == 200, response.text
    assert spec(manager, 'custom').runtime == {'n_ctx': 2048}


async def test_external_draft_attachment_uses_its_kind(api, manager, base, tmp_path):
    path = gguf_file(tmp_path / 'draft.gguf', arch='gemma4-assistant')
    digest = await stage(api, path)
    response = await api.post('/api/create', json={'model': 'with-draft', 'from': 'base',
        'draft_files': {path.name: digest}, 'parameters': {'draft_num_predict': 4}})
    assert response.status_code == 200, response.text
    model = spec(manager, 'with-draft')
    assert model.runtime == {'spec_type': 'draft-mtp', 'draft_n_max': 4}
    assert (manager.models_dir / model.draft_model).read_bytes() == path.read_bytes()


async def test_client_create_from_model_and_file_parameter_preflight(api, manager, base, tmp_path):
    from tllama.client import TLlamaClient, ClientError
    from tllama.client_import import create_from_file
    definition = tmp_path / 'base.toml'
    definition.write_text((manager.local_models_dir / 'base.toml').read_text())
    async with TLlamaClient('http://test', transport=httpx.ASGITransport(app=app)) as client:
        await client.create_from_model('alias', 'base', parameters={'num_ctx': 16384})
        await create_from_file(client, 'file', definition, as_json=True, parameters={'runtime.n_ctx': 8192})
        with pytest.raises(ClientError, match='Unknown create parameter'):
            await create_from_file(client, 'broken', definition, as_json=True, parameters={'typo': 1})
    assert spec(manager, 'alias').runtime == {'n_ctx': 16384}
    assert spec(manager, 'file').runtime == {'n_ctx': 8192}
    assert not (manager.local_models_dir / 'broken.toml').exists()


def test_create_cli_from_parameters(monkeypatch, capsys):
    from tllama.cli import main
    from tllama.client import TLlamaClient

    async def create(self, model, source, *, parameters, force):
        assert (model, source, force) == ('test', 'base', True)
        assert parameters == {'num_ctx': 2048, 'type_kv': 'q8_0', 'runtime.seed': 2}
        return {'status': 'success'}
    monkeypatch.setattr(TLlamaClient, 'create_from_model', create)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    assert main(['create', 'test', '--from', 'base', '--force', '--parameter', 'num_ctx=2048',
                 '--option', 'type_kv="q8_0"', '--parameter', 'runtime.seed=2']) == 0
    assert 'created: test' in capsys.readouterr().out
