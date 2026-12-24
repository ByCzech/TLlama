"""HF capability evidence must belong to the exact imported weights."""

import json
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace

import gguf
import pytest

from tllama.helpers.model_toml import parse_model_toml
from tllama.repository_names import definition_path
from test_repository_runtime import hf


def add_embedding_weights(hf, tmp_path, *, revision=1):
    path = tmp_path / 'embedding.gguf'
    writer = gguf.GGUFWriter(str(path), arch='bert')
    writer.add_uint32('bert.pooling_type', 1)
    writer.add_uint32('bert.embedding_length', 8)
    writer.add_uint32('bert.context_length', revision * 8)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()
    hf.files['ns/repo', 'nested/embedding.gguf'] = path.read_bytes()


def install_hf_metadata_api(monkeypatch, hf, *, mismatch=False):
    revision = 'a' * 40

    class Api:
        def model_info(self, repo_id, *, revision=None, token=None):
            return SimpleNamespace(sha='a' * 40)

        def get_paths_info(self, repo_id, names, *, revision=None, token=None):
            assert revision == 'a' * 40
            return [SimpleNamespace(path=name, size=len(raw),
                        lfs=SimpleNamespace(sha256='b' * 64 if mismatch else sha256(raw).hexdigest()))
                    for name in names if isinstance(raw := hf.files.get((repo_id, name)), bytes)]

    def download(**kwargs):
        if kwargs['filename'].endswith('config.json'):
            assert kwargs['revision'] == revision
        return hf.download(**kwargs)

    monkeypatch.setattr(sys.modules['huggingface_hub'], 'HfApi', Api, raising=False)
    monkeypatch.setattr(sys.modules['huggingface_hub'], 'hf_hub_download', download)


@pytest.mark.parametrize('config,mismatch,expected', [
    ({'matryoshka_dimensions': [4, 2]}, False, {'matryoshka_dimensions': [2, 4]}),
    ({'is_matryoshka': True}, False, {'is_matryoshka': True}),
    ({'is_matryoshka': False}, False, {'is_matryoshka': False}),
    ({'hidden_size': 8}, False, {}),
    ({'matryoshka_dimensions': [16]}, False, {}),
    ({'is_matryoshka': True}, True, {}),
    (None, False, {}),
])
def test_hf_pull_only_imports_explicit_matryoshka_declarations(manager, hf, tmp_path, monkeypatch,
                                                               config, mismatch, expected):
    add_embedding_weights(hf, tmp_path)
    if config is not None:
        hf.files['ns/repo', 'nested/config.json'] = json.dumps(config).encode()
    install_hf_metadata_api(monkeypatch, hf, mismatch=mismatch)
    result = manager._pull_hf_file_sync('ns/repo', 'nested/embedding.gguf', include_model=True)
    file = manager.models_dir / definition_path(result['model'])
    assert parse_model_toml(file.read_text()).embedding == expected
    assert 'allow_unverified_dimensions' not in file.read_text()
    assert manager._pull_hf_file_sync('ns/repo', 'nested/embedding.gguf', include_model=True) == result
    assert parse_model_toml(file.read_text()).embedding == expected


@pytest.mark.parametrize('manually_edited', [False, True])
def test_hf_changed_weights_remove_only_stale_automatic_declaration(manager, hf, tmp_path, monkeypatch,
                                                              manually_edited):
    add_embedding_weights(hf, tmp_path)
    hf.files['ns/repo', 'nested/config.json'] = b'{"is_matryoshka":true}'
    install_hf_metadata_api(monkeypatch, hf)
    result = manager._pull_hf_file_sync('ns/repo', 'nested/embedding.gguf', include_model=True)
    file = manager.models_dir / definition_path(result['model'])
    text = file.read_text()
    if manually_edited:
        text = text.replace('is_matryoshka = true', 'matryoshka_dimensions = [2]')
    file.write_text(text + 'allow_unverified_dimensions = false\n')
    add_embedding_weights(hf, tmp_path, revision=2)
    del hf.files['ns/repo', 'nested/config.json']
    changed = manager._pull_hf_file_sync('ns/repo', 'nested/embedding.gguf', include_model=True)
    assert changed['model'] == result['model'] and changed['path'] != result['path']
    assert parse_model_toml(file.read_text()).embedding == {
        'allow_unverified_dimensions': False, **({'matryoshka_dimensions': [2]} if manually_edited else {})}
