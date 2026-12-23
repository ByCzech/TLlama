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
