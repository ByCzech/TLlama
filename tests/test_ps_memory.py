from copy import deepcopy

import pytest

from tllama.ps_memory import inference_memory
from test_native_memory_api import payload
from test_native_memory_locality import extended
from test_native_weight_reporting import full, model
from test_native_weight_storage import weights


def test_inference_summary_keeps_compatibility_and_tied_output(full):
    result = model(full)
    assert (result['size'], result['size_vram']) == (486, 486)
    detail = result['memory']['inference']
    assert detail['status'] == 'known'
    assert (detail['size_bytes'], detail['accelerator_bytes'], detail['cpu_bytes']) == (486, 486, 0)
    assert detail['host_extra_bytes'] == 24
    assert detail['host_extra_components']['input_weights'] == 4
    assert [device['id'] for device in detail['devices']] == ['gpu0', 'gpu1']


def test_inference_uses_mixed_weights_and_keeps_staging_separate(weights):
    raw = deepcopy(weights)
    result = model(raw)
    detail = result['memory']['inference']
    assert (detail['cpu_bytes'], detail['accelerator_bytes']) == (8, 478)
    assert detail['host_extra_bytes'] == 24
    assert {device['id'] for device in detail['devices']} == {'cpu', 'gpu0', 'gpu1'}
    assert (result['size'], result['size_vram']) == (510, 478)
    assert raw == weights


@pytest.mark.parametrize('source', [None, 'native_load_log'])
def test_inference_without_validated_native_ranges_is_unknown(source):
    detail = inference_memory({'source': source, 'status': 'known'})
    assert detail['status'] == 'unavailable'
    assert detail['size_bytes'] is None
    assert detail['host_extra_bytes'] is None


def test_ps_text_shows_spill_and_raw_residency_separately():
    from tllama.cli_output import processes_text

    data = {'models': [{'name': 'example/long-model', 'digest': '123456789012a',
                       'context_length': 1048576, 'size': 41, 'size_vram': 41, 'runner': 'llamacpp',
                       'memory': {'inference': {'status': 'known', 'size_bytes': 3600,
                                               'cpu_bytes': 0, 'accelerator_bytes': 3600,
                                               'host_extra_bytes': 1200, 'host_extra_components': {'input_weights': 1200},
                                               'devices': [{'id': 'd2', 'type': 'gpu', 'name': 'Vulkan0'}]},
                                  'residency': {'source': 'linux_drm_fdinfo',
                                                'devices': [{'pci': '0000:03:00.0', 'driver': 'amdgpu',
                                                             'resident_bytes': {'vram': 3200, 'gtt': 450}}],
                                                'inference': {'status': 'estimated', 'gtt_spill_bytes': 400}}}}]}
    summary = processes_text(data)
    assert summary.startswith('NAME: example/long-model  ID: 123456789012\n')
    assert '~89%/11% GPU/GTT' in summary and 'HOST EXTRA' in summary and 'Vulkan0' in summary
    assert '450 B' not in summary
    detailed = processes_text(data, detailed=True)
    assert 'gtt 450 B' in detailed and 'GTT SPILL (estimate): 400 B' in detailed
    assert 'HOST EXTRA input_weights' in detailed


def test_ps_forever_uses_explicit_state_even_with_compatibility_timestamp():
    from tllama.cli_locale import timestamp_text
    from tllama.cli_output import processes_text

    row = {'name': 'demo', 'expires_at': '2319-04-04T22:20:00+00:00'}
    assert 'forever' in processes_text({'models': [{**row, 'expires_never': True}]})
    assert timestamp_text(row['expires_at']) in processes_text({'models': [{**row, 'expires_never': False}]})
    assert timestamp_text(row['expires_at']) in processes_text({'models': [row]})



def test_ps_detailed_displays_worker_slot_capacity():
    from tllama.cli_output import processes_text

    model = {'name': 'demo', 'slots': {'configured': 4, 'effective': 4, 'active': 4, 'waiting': 1,
                                      'requested_context': 4096}, 'context_length': 4096}
    data = {'models': [model]}
    assert '4 effective / 4 configured, 4 active, 1 waiting' in processes_text(data, detailed=True)
    assert 'SLOTS:' not in processes_text(data)
    model['slots']['effective'] = None
    assert 'unknown effective / 4 configured' in processes_text(data, detailed=True)
