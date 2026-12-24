from pathlib import Path

import pytest

from tllama.config import BackendConfig
from tllama.create_parameters import apply_create_parameters
from tllama.helpers.model_toml import parse_model_toml
from tllama.native_config import resolve_worker_config, build_native_sampling
from tllama.model_identity import parameter_changes

TEXT = '# original\n[llm]\nmodel="data/model.gguf"\n'


def mapped(parameters, text=TEXT, **kwargs):
    return parse_model_toml(apply_create_parameters(text, parameters, **kwargs))


def resolve(spec, **runtime):
    return resolve_worker_config(BackendConfig(runtime_overrides=runtime), Path('/models/model.gguf'), spec)


def test_sampling_runtime_aliases_and_native_settings():
    spec = mapped({
        "temperature": .3, "top_p": .9, "top_k": 12, "min_p": .1,
        "typical_p": .8, "presence_penalty": .2, "frequency_penalty": .1,
        "repeat_penalty": 1.2, "repeat_last_n": 12, "seed": 0,
        "runtime.seed": 42, "stop": "END", "mirostat": 2, "mirostat_tau": 4,
        "mirostat_eta": .2, "num_ctx": 8192, "num_batch": 128, "num_thread": 4,
        "num_gpu": 8, "main_gpu": 0, "use_mmap": False, "use_mlock": True,
        "numa": True, "device": "Vulkan0", "type_kv": "q8_0", "parallel": 2,
        "system.prompt": "Czech", "template.jinja": "{{ messages }}",
    })
    assert spec.runtime == dict(n_ctx=8192, n_batch=128, n_ubatch=128, n_threads=4,
        n_threads_batch=4, n_gpu_layers=8, main_gpu=0, use_mmap=False,
        use_mlock=True, numa=True, device='Vulkan0', type_kv='q8_0', parallel=2,
        seed=42, last_n_tokens_size=12)
    assert spec.stop == ['END'] and spec.sampling['seed'] == 0
    assert spec.sampling['mirostat_mode'] == 2 and spec.sampling['temperature'] == .3
    assert spec.system_prompt == 'Czech' and spec.template == '{{ messages }}'
    assert '# original' in spec.document.as_string()


@pytest.mark.parametrize('reverse', [False, True])
def test_native_precedence_is_independent_of_order(reverse):
    items = [('num_ctx', 1024), ('n_ctx', 2048), ('runtime.n_ctx', 4096),
             ('num_predict', -2), ('max_tokens', 5), ('num_gpu', 0),
             ('n_gpu_layers', 7), ('device', 'Vulkan0')]
    spec = mapped(dict(reversed(items) if reverse else items))
    assert spec.runtime == {'n_ctx': 4096, 'n_gpu_layers': 7, 'device': 'Vulkan0'}
    assert spec.sampling == {'max_tokens': 5}


@pytest.mark.parametrize('public,stored,expected', [(-1, 'auto', None), (0, 0, 0), (12, 12, 12)])
def test_gpu_placement(public, stored, expected):
    spec = mapped({'num_gpu': public})
    assert spec.runtime['n_gpu_layers'] == stored
    cfg = resolve(spec, n_gpu_layers=4, device='Vulkan0')
    assert cfg.launch.n_gpu_layers == expected
    if public == 0:
        assert cfg.launch.device == 'none'
        assert cfg.runtime['offload_kqv'] is cfg.runtime['op_offload'] is False
    if public == -1:
        assert cfg.launch.fit is True
        assert 'runtime.n_gpu_layers' not in parameter_changes(spec, {})


@pytest.mark.parametrize('limit,expected,shift', [(0, 0, True), (-1, -1, True), (-2, -1, False), (20, 20, True)])
def test_stored_generation_controls(limit, expected, shift):
    spec = mapped({'num_keep': 3, 'num_predict': limit, 'num_thread': 0})
    cfg = resolve(spec, n_threads=8, n_threads_batch=16)
    assert cfg.runtime['context_shift'] is shift
    assert 'n_threads' not in cfg.runtime and 'n_threads_batch' not in cfg.runtime
    body = build_native_sampling({}, resolved=cfg)
    assert body['n_predict'] == expected and body['n_keep'] == 3
    assert build_native_sampling({'num_keep': 1}, resolved=cfg)['n_keep'] == 1
    assert parameter_changes(spec, {})['sampling.n_keep'] == 3


def test_draft_strategy_mapping():
    assert mapped({'draft_num_predict': 4}).runtime == {'spec_type': 'draft-mtp', 'draft_n_max': 4}
    text = TEXT + '[runtime]\nspec_type="draft-dflash"\ndraft_n_max=3\n'
    assert mapped({'draft_num_predict': 5}, text).runtime == {'spec_type': 'draft-dflash', 'draft_n_max': 5}
    assert mapped({'draft_num_predict': 0}, text).runtime['spec_type'] == 'none'
    assert mapped({'draft_num_predict': 4}, default_strategy='draft-dflash').runtime['spec_type'] == 'draft-dflash'
    assert mapped({'draft_num_predict': 4, 'spec_type': 'none'}).runtime == {'spec_type': 'none'}


@pytest.mark.parametrize('params', [
    {'n_gpu_layers': 'bogus'}, {'num_gpu': 'auto'}, {'num_gpu': True},
    {'num_keep': -2}, {'num_predict': 1.5}, {'num_batch': 0},
    {'temperature': True}, {'sampling.n_keep': True}, {'num_ctx': None},
    {'runtime.model_path': '/etc/passwd'}, {'llm.model': 'x'},
    {'tfs_z': 1.0}, {'no_such_key': 1}, {'stop': [1]},
])
def test_invalid_parameters(params):
    with pytest.raises(ValueError):
        mapped(params)


def test_persistent_keep_rejects_unsupported_projector_shift():
    text = TEXT + '[mmproj]\nmodel="data/projector.gguf"\n'
    with pytest.raises(ValueError, match='multimodal runtime'):
        mapped({'num_keep': 3}, text)
    spec = mapped({'num_keep': 3, 'num_predict': -2}, text)
    assert spec.runtime['context_shift'] is False
