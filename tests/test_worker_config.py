"""Launch contracts isolate native settings and preserve requested placement."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tllama.worker_config import WorkerLaunchSpec


def spec(**kwargs):
    return WorkerLaunchSpec(model=Path("/models/m.gguf"), device="none", **kwargs)


def options(launch):
    return launch.command(Path("/private/key"))


@pytest.mark.parametrize('limit', [0, 1, 4096])
def test_tensor_diagnostics_are_explicit_and_disabled_by_default(limit):
    args = options(spec(memory_tensor_diagnostics=limit))
    assert ('--memory-tensor-diagnostics' in args) == bool(limit)
    if limit:
        assert args[args.index('--memory-tensor-diagnostics') + 1] == str(limit)
    inherited = {'LLAMA_ARG_MEMORY_TENSOR_DIAGNOSTICS': '4096'}
    assert spec().child_environment(inherited) == {}
    assert '--memory-tensor-diagnostics' not in options(spec())


@pytest.mark.parametrize('limit', [-1, 4097, True, False, 1.0, '1', None])
def test_invalid_tensor_diagnostic_limit_is_rejected(limit):
    with pytest.raises(ValueError, match='memory_tensor_diagnostics'):
        spec(memory_tensor_diagnostics=limit)


def test_worker_can_inherit_llama_args_without_setting_them_on_device_discovery(tmp_path):
    from tllama.daemon_config import load_daemon_config
    from tllama.native_config import resolve_worker_config

    config = tmp_path / "server.toml"
    config.write_text("[engine]\ninherit_llama_args = true\n")
    daemon = load_daemon_config(config_path=config, environ={}, discover=False)
    launch = resolve_worker_config(daemon.backend, Path("/models/m.gguf"), None).launch
    inherited = {"LLAMA_ARG_THINK_BUDGET": "256", "LLAMA_API_KEY": "private", "PATH": "/bin"}
    assert launch.child_environment(inherited) == {"LLAMA_ARG_THINK_BUDGET": "256", "PATH": "/bin"}
    assert launch.child_environment(inherited, discovery=True) == {"PATH": "/bin"}
    assert spec().child_environment(inherited) == {"PATH": "/bin"}


def test_engine_args_are_literal_and_precede_generated_worker_arguments(tmp_path):
    from dataclasses import replace
    from tllama.daemon_config import load_daemon_config
    from tllama.native_config import resolve_worker_config

    config = tmp_path / "server.toml"
    config.write_text('[engine]\nargs = ["--reasoning-budget-message", "one argument", "--ctx-size", "512"]\n')
    daemon = load_daemon_config(config_path=config, environ={}, discover=False)
    launch = resolve_worker_config(daemon.backend, Path("/models/m.gguf"), None, num_ctx=2048).launch
    args = options(replace(launch, device="none"))
    assert args[1:5] == ("--reasoning-budget-message", "one argument", "--ctx-size", "512")
    assert args[args.index("--ctx-size", 5) + 1] == "2048"
    assert not spec().extra_args


def test_cpu_disables_all_offload_including_the_projector():
    args = options(spec(mmproj=Path("/models/mmproj.gguf")))
    assert args[args.index("--device") + 1] == "none"
    assert args[args.index("--n-gpu-layers") + 1] == "0"
    assert "--no-op-offload" in args
    assert "--no-mmproj-offload" in args


@pytest.mark.parametrize("device", ["CUDA0", "ROCm0", "Vulkan0", "SYCL0", "CUDA0,CUDA1"])
@pytest.mark.parametrize("layers,expected", [(None, "all"), (-1, "all"), (20, "20")])
def test_device_selection_is_configurable_and_minus_one_means_all(device, layers, expected):
    args = options(WorkerLaunchSpec(model=Path("/models/m.gguf"), device=device, n_gpu_layers=layers))
    assert args[args.index("--device") + 1] == device
    assert args[args.index("--n-gpu-layers") + 1] == expected
    assert "--no-op-offload" not in args


def test_separate_kv_and_flash_attention_reach_the_command():
    args = options(spec(type_k="q8_0", type_v="q4_0", flash_attn=True, n_ctx=4096))
    assert args[args.index("--cache-type-k") + 1] == "q8_0"
    assert args[args.index("--cache-type-v") + 1] == "q4_0"
    assert args[args.index("--flash-attn") + 1] == "on"
    assert args[args.index("--ctx-size") + 1] == "4096"
    assert args[args.index("--parallel") + 1] == "1"
    assert args[args.index("--fit") + 1] == "off"


def test_paths_are_passed_as_single_arguments_without_a_shell():
    launch = WorkerLaunchSpec(model=Path("/models/file $(literal).gguf"), device="none")
    args = options(launch)
    assert args[args.index("--model") + 1] == "/models/file $(literal).gguf"


def test_worker_environments_are_independent_and_do_not_mutate_the_parent():
    inherited = {"PATH": "/bin", "LLAMA_ARG_CTX_SIZE": "broken", "LLAMA_ARG_NO_JINJA": "1",
                 "GGML_BACKEND_PATH": "/foreign/plugin", "MTMD_BACKEND_DEVICE": "ROCm0",
                 "AIP_HTTP_PORT": "9999", "CUDA_VISIBLE_DEVICES": "7",
                 "GGML_VK_ENABLE_SHORT_CONV_FUSION": "0", "GGML_VK_SHORT_CONV_HISTORY": "off",
                 "LLAMA_INKLING2_DECODE_VIEWS": "0"}
    original = dict(inherited)
    supplied = {"CUDA_VISIBLE_DEVICES": "2", "GGML_VK_VISIBLE_DEVICES": "0"}
    one = spec(environment=supplied)
    two = spec(environment={"CUDA_VISIBLE_DEVICES": "5"})
    supplied["CUDA_VISIBLE_DEVICES"] = "99"
    assert one.child_environment(inherited) == {
        "PATH": "/bin", "CUDA_VISIBLE_DEVICES": "2", "GGML_VK_VISIBLE_DEVICES": "0",
        "GGML_VK_ENABLE_SHORT_CONV_FUSION": "0", "GGML_VK_SHORT_CONV_HISTORY": "off",
        "LLAMA_INKLING2_DECODE_VIEWS": "0",
    }
    assert two.child_environment(inherited)["CUDA_VISIBLE_DEVICES"] == "5"
    assert inherited == original


@pytest.mark.parametrize("kwargs", [
    {"model": "relative.gguf"}, {"executable": "relative"}, {"mmproj": "relative"},
    {"n_ctx": -1}, {"n_ctx": True}, {"port": 65536}, {"port": -1},
    {"n_gpu_layers": 3}, {"n_gpu_layers": -2}, {"flash_attn": "on"},
    {"load_timeout": 0}, {"request_timeout": float("nan")},
    {"terminate_timeout": float("inf")}, {"kill_timeout": True},
    {"environment": {"LLAMA_ARG_HOST": "0.0.0.0"}},
    {"environment": {"GGML_BACKEND_PATH": "/override"}},
    {"environment": {"MTMD_BACKEND_DEVICE": "Vulkan0"}},
    {"environment": {"BAD=NAME": "x"}}, {"environment": {"X": "a\0b"}},
    {"device": "none,Vulkan0"}, {"device": ""}, {"alias": "one,two"},
    {"transport": "remote"}, {"transport": "uds", "port": 1234},
])
def test_invalid_launch_configuration_is_rejected(kwargs):
    values = {"model": Path("/models/m.gguf"), "device": "none", **kwargs}
    with pytest.raises(ValueError):
        WorkerLaunchSpec(**values)


def test_launch_module_does_not_import_inference_bindings():
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    subprocess.run([sys.executable, "-c", "import sys; import tllama.worker_config; "
                    "assert 'llama_cpp' not in sys.modules"], env=env, check=True)


def test_default_command_uses_a_private_socket_and_explicit_tcp_keeps_loopback():
    args = spec().command(Path('/private/key'), socket_file=Path('/private/worker.sock'))
    assert args[args.index('--host') + 1] == '/private/worker.sock'
    assert args[args.index('--api-key-file') + 1] == '/private/key'
    args = options(spec(transport='tcp', port=1234))
    assert args[args.index('--host') + 1] == '127.0.0.1'
    assert args[args.index('--port') + 1] == '1234'


@pytest.mark.parametrize('path', [Path('relative.sock'), Path('/private/no-extension'), Path('/private/a\0.sock')])
def test_socket_paths_must_be_absolute_and_use_the_native_sock_suffix(path):
    with pytest.raises(ValueError, match='socket_file'):
        spec().command(Path('/private/key'), socket_file=path)


@pytest.mark.parametrize('count', [1, 2, 4, 6])
def test_native_context_is_sized_per_slot(count):
    args = options(spec(parallel=count, n_ctx=4096))
    assert args[args.index('--parallel') + 1] == str(count)
    assert args[args.index('--ctx-size') + 1] == str(count * 4096)


def test_native_context_auto_preserves_fit_and_scales_cpu_context():
    common = dict(model=Path('/models/m.gguf'), parallel=4, n_ctx=0, trained_context=4096)
    fitted = options(WorkerLaunchSpec(device='Vulkan0', fit=True, **common))
    cpu = options(WorkerLaunchSpec(device='none', fit=False, **common))
    assert fitted[fitted.index('--ctx-size') + 1] == '0'
    assert cpu[cpu.index('--ctx-size') + 1] == '16384'
    with pytest.raises(ValueError, match='Set n_ctx explicitly'):
        options(spec(parallel=2, n_ctx=0))


@pytest.mark.parametrize('count', [0, -1, True, 2.0, '2', 2**31])
def test_invalid_parallel_count(count):
    with pytest.raises(ValueError, match='parallel'):
        spec(parallel=count)


def test_total_native_context_must_fit_the_cli():
    with pytest.raises(ValueError, match='int32 context'):
        spec(n_ctx=2**30, parallel=2)
