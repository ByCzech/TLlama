"""Inference placement uses qualified allocations, never allocation totals."""

from copy import deepcopy

import pytest

from tllama.cli_output import processes_text
from tllama.native_reporting import ollama_processes
from test_native_memory_api import payload
from test_native_memory_reporting import selected
from test_native_weight_storage import interval, relationship


@pytest.fixture
def direct(payload):
    # Production-shaped CUDA inventory (P100): the weight payload ranges
    # are synthetic; the buffer sizes follow the reported allocations.
    payload['devices'] = payload['devices'][:2]
    payload['devices'][1].update(backend='CUDA', name='CUDA0', type='gpu')
    payload['placement']['layer_groups'] = []
    sizes = [13641097728, 1665597440, 2785280, 71047680, 677925504, 4202496, 409993216]
    components = ['model_weights', 'kv_cache', 'recurrent_state', 'kv_cache',
                  'compute', 'recurrent_state', 'compute']
    buffers = []
    for i, (size, component) in enumerate(zip(sizes, components)):
        owners = [{'owner_id': 'model' if i == 0 else 'context', 'component': component}]
        if i == 4:
            owners.append({'owner_id': 'mtp', 'component': component})
        buffers.append(dict(id=f'b{i}', owners=owners, device_ids=['gpu0'],
                            buffer_type='CUDA0', memory_kind='device',
                            backing='allocated', size_bytes=size))
    buffers.extend([
        dict(id='input', owners=[{'owner_id': 'model', 'component': 'model_weights'}],
             device_ids=['cpu'], buffer_type='CPU_Mapped', memory_kind='host',
             backing='mmap', size_bytes=417177600),
        dict(id='staging', owners=[{'owner_id': 'context', 'component': 'output'}],
             device_ids=['gpu0'], buffer_type='CUDA_Host', memory_kind='host_pinned',
             backing='allocated', size_bytes=226773124),
    ])
    payload['buffers'] = buffers
    payload['weight_storage'] = dict(scope='model_weights', deduplication='buffer_ranges',
        status='known', missing_components=[], intervals=[
            interval('gpu-weights', 'b0', 64, sizes[0]-128,
                     relationship('repeating_layers', 0)),
            interval('cpu-input', 'input', 0, 417177600,
                     relationship('input_weights'), devices=('cpu',)),
        ])
    payload['allocation_locality'] = dict(
        scope='backend_buffer_allocations', physical_aliasing='unknown', status='partial',
        missing_components=[{'buffer_id': 'input', 'reason': 'unsupported_backend'}],
        allocations=[
            dict(id=f'a{i}', device_ids=['gpu0'], kind='device', origin='allocated',
                 native_api='cudaMalloc', size_bytes=size, locality='device_local',
                 native_properties={'cuda.device_integrated': 0})
            for i, size in enumerate(sizes)
        ] + [dict(id='host', device_ids=['gpu0'], kind='host_pinned', origin='allocated',
                  native_api='cudaMallocHost', size_bytes=226773124, locality='unknown',
                  native_properties={})],
        bindings=[
            dict(buffer_id=f'b{i}', allocation_id=f'a{i}', buffer_offset_bytes=0,
                 allocation_offset_bytes=0, size_bytes=size)
            for i, size in enumerate(sizes)
        ] + [dict(buffer_id='staging', allocation_id='host', buffer_offset_bytes=0,
                  allocation_offset_bytes=0, size_bytes=226773124)])
    return payload


def result(raw, report=None):
    entry = dict(metadata={}, file_info={}, memory=selected(raw), model='demo', generation=1,
                 context_length=4096, expires_at=None, state='ready', pid=123, leases=0,
                 retirement_reason=None)
    return ollama_processes([entry], detailed=True, residency={123: report})


def observation(vram=0, gtt=0, *, status='observed', driver='nvidia', requested=None):
    return dict(source='linux_drm_fdinfo', scope='process_drm_clients', status=status,
                devices=[] if status == 'unavailable' else [
                    dict(driver=driver, pci='0000:03:00.0', resident_bytes={'vram': vram, 'gtt': gtt},
                         clients=[dict(id='1', resident_bytes={'vram': vram, 'gtt': gtt},
                                       requested_bytes=requested or {})])])


def change_backend(raw, backend, api, prop):
    raw['devices'][1].update(backend=backend, name=backend+'0')
    for allocation in raw['allocation_locality']['allocations'][:-1]:
        allocation.update(native_api=api, native_properties={prop: 0})


@pytest.mark.parametrize('backend,api,prop', [
    ('CUDA', 'cudaMalloc', 'cuda.device_integrated'),
    ('HIP', 'hipMalloc', 'hip.device_integrated'),
    ('ROCm', 'hipMalloc', 'hip.device_integrated'),
    ('SYCL', 'sycl::malloc_device', 'level_zero.device_integrated'),
    ('SYCL', 'zeMemAllocDevice', 'level_zero.device_integrated'),
])
def test_direct_discrete_allocations_without_drm(direct, backend, api, prop):
    change_backend(direct, backend, api, prop)
    data = result(direct, observation(status='unavailable'))
    row = data['models'][0]
    memory = row['memory']
    size = 16472649344 - 128
    assert memory['inference']['accelerator_bytes'] == size
    assert memory['inference']['cpu_bytes'] == 0
    assert memory['inference']['host_extra_bytes'] == 417177600 + 226773124
    assert memory['residency']['status'] == 'unavailable'
    assert memory['residency']['devices'] == []
    assert memory['physical_residency_bytes'] is None
    assert memory['residency']['inference'] == {
        'status': 'local', 'gtt_spill_bytes': 0, 'source': 'native_allocation_locality'}
    assert memory['allocation_locality'] == direct['allocation_locality']
    assert '100% GPU' in processes_text(data)
    assert 'PLACEMENT SOURCE: native device-local allocations (not physical residency)' in processes_text(data, detailed=True)
    no_proof = deepcopy(direct)
    del no_proof['allocation_locality']
    other = result(no_proof)['models'][0]
    assert (row['size'], row['size_vram']) == (other['size'], other['size_vram'])


def test_positive_runtime_overhead_is_not_a_spill(direct):
    size = 16472649344 - 128
    report = observation(vram=size+size//10)
    data = result(direct, report)
    assert '100% GPU' in processes_text(data)
    assert data['models'][0]['memory']['residency']['devices'] == report['devices']


@pytest.mark.parametrize('failure', ['unknown', 'managed', 'shared', 'imported',
    'integrated', 'no_attribute', 'wrong_device', 'missing_range', 'missing_marker',
    'global_missing', 'gap', 'overlap', 'unknown_offset', 'vulkan', 'wrong_backend'])
def test_unqualified_inference_bytes_do_not_get_local_label(direct, failure):
    locality = direct['allocation_locality']
    alloc, binding = locality['allocations'][0], locality['bindings'][0]
    if failure == 'unknown':
        alloc['locality'] = 'unknown'
    elif failure in {'managed', 'shared'}:
        alloc['kind'] = failure
    elif failure == 'imported':
        alloc['origin'] = failure
    elif failure == 'integrated':
        alloc['native_properties']['cuda.device_integrated'] = 1
    elif failure == 'no_attribute':
        alloc['native_properties'] = {}
    elif failure == 'wrong_device':
        alloc['device_ids'] = []
    elif failure == 'missing_range':
        locality['bindings'].pop(0)
    elif failure in {'missing_marker', 'global_missing'}:
        locality['missing_components'].append(dict(
            buffer_id='b0' if failure == 'missing_marker' else None, reason='unsupported_backend'))
    elif failure == 'gap':
        binding['size_bytes'] -= 129
    elif failure == 'overlap':
        locality['bindings'].append(dict(binding, buffer_offset_bytes=64, size_bytes=128))
    elif failure == 'unknown_offset':
        binding['allocation_offset_bytes'] = None
    elif failure == 'vulkan':
        change_backend(direct, 'Vulkan', 'vkAllocateMemory', 'vulkan.heap_index')
    elif failure == 'wrong_backend':
        direct['devices'][1]['backend'] = 'ROCm'
    report = observation(status='unavailable')
    data = result(direct, report)
    assert data['models'][0]['memory']['residency']['inference']['status'] == 'unknown'
    assert 'GPU offload, VRAM ?' in processes_text(data)


def test_weight_capacity_padding_does_not_require_inference_coverage(direct):
    binding = direct['allocation_locality']['bindings'][0]
    binding.update(buffer_offset_bytes=64, allocation_offset_bytes=64,
                   size_bytes=binding['size_bytes']-128)
    assert '100% GPU' in processes_text(result(direct))


def test_cpu_compute_is_not_reclassified(direct):
    direct['weight_storage']['intervals'][1]['relationships'] = [relationship('output_weights')]
    data = result(direct)
    assert data['models'][0]['memory']['inference']['cpu_bytes'] == 417177600
    assert 'CPU/GPU' in processes_text(data)
    assert '100% GPU' not in processes_text(data)


@pytest.mark.parametrize('kind', ['shortfall', 'nonlocal', 'partial', 'requested_deficit'])
def test_contradictory_or_partial_drm_cannot_be_overridden(direct, kind):
    size = 16472649344 - 128
    report = observation(vram=size*2)
    if kind == 'shortfall':
        report = observation(vram=size-1)
    elif kind == 'nonlocal':
        report = observation(vram=size*2, gtt=1)
    elif kind == 'partial':
        report['status'] = 'partial'
    else:
        report = observation(vram=size*2, requested={'vram': size*2+1})
    assert 'GPU offload, VRAM ?' in processes_text(result(direct, report))


def test_observed_amd_spill_takes_precedence_over_direct_allocations(direct):
    change_backend(direct, 'ROCm', 'hipMalloc', 'hip.device_integrated')
    size = 16472649344 - 128
    spill = size//4
    report = observation(vram=size-spill, gtt=spill, driver='amdgpu',
                         requested={'vram': size, 'gtt': 0})
    data = result(direct, report)
    assert data['models'][0]['memory']['residency']['inference'] == {
        'status': 'estimated', 'gtt_spill_bytes': spill}
    assert '~75%/25% GPU/GTT' in processes_text(data)


@pytest.fixture
def rocm_observation(direct):
    # Reproduce the reported Qwen4 ROCm inventory sizes and both DRM adapters.
    # Weight intervals are synthetic: their payload total matches the capture.
    sizes = [17441522560, 6039797760, 2785280, 66158592, 1509952000, 2621440, 4271717888]
    change_backend(direct, 'ROCm', 'hipMalloc', 'hip.device_integrated')
    locality = direct['allocation_locality']
    for i, size in enumerate(sizes):
        direct['buffers'][i].update(size_bytes=size, buffer_type='ROCm0')
        locality['allocations'][i]['size_bytes'] = size
        locality['bindings'][i]['size_bytes'] = size
    storage = direct['weight_storage']['intervals']
    storage[0].update(offset_bytes=0, size_bytes=sizes[0]-20864)
    # Combine the two CPU input-only buffers and the two pinned helpers;
    # neither contributes to accelerator placement.
    direct['buffers'][7]['size_bytes'] = storage[1]['size_bytes'] = 11869892608
    direct['buffers'][8].update(size_bytes=306263360, buffer_type='ROCm_Host')
    locality['allocations'][7].update(size_bytes=306263360, native_api='hipHostMalloc',
                                      device_ids=[])
    locality['bindings'][7]['size_bytes'] = 306263360

    report = observation(vram=29530320896, gtt=29466624, driver='amdgpu',
                         requested={'vram': 29530320896, 'gtt': 29478912})
    primary = report['devices'][0]
    primary['clients'][0]['id'] = '68'
    secondary = dict(driver='amdgpu', pci='0000:0a:00.0',
                     resident_bytes={'vram': 835584, 'gtt': 31543296, 'cpu': 0},
                     clients=[
                         dict(id='72', resident_bytes={'vram': 57344, 'gtt': 2105344},
                              requested_bytes={'vram': 57344, 'gtt': 2105344}),
                         dict(id='69', resident_bytes={'vram': 778240, 'gtt': 29437952},
                              requested_bytes={'vram': 778240, 'gtt': 29442048}),
                     ])
    report['devices'].append(secondary)
    return direct, report


def test_rocm_multiple_drm_adapters_with_requested_gtt(rocm_observation):
    raw, report = rocm_observation
    data = result(raw, report)
    memory = data['models'][0]['memory']
    assert memory['inference']['accelerator_bytes'] == 29334534656
    assert memory['inference']['host_extra_bytes'] == 12176155968
    assert memory['residency']['inference'] == {
        'status': 'local', 'gtt_spill_bytes': 0, 'source': 'native_allocation_locality'}
    assert memory['residency']['devices'] == report['devices']
    assert memory['physical_residency_bytes'] is None
    assert '100% GPU' in processes_text(data)
    # Ambiguous process-level accounting alone still cannot assign residency.
    del raw['allocation_locality']
    assert 'GPU offload, VRAM ?' in processes_text(result(raw, report))


def test_rocm_requested_gtt_with_runtime_overhead(rocm_observation):
    raw, report = rocm_observation
    report['devices'].pop()
    primary = report['devices'][0]
    # More than 1% runtime overhead, still no spill.
    primary['resident_bytes']['vram'] += 1024**3
    client = primary['clients'][0]
    client['resident_bytes']['vram'] += 1024**3
    client['requested_bytes']['vram'] += 1024**3
    data = result(raw, report)
    assert data['models'][0]['memory']['residency']['inference']['source'] == 'native_allocation_locality'
    assert '100% GPU' in processes_text(data)


@pytest.mark.parametrize('defect', ['missing_gtt', 'missing_vram', 'no_clients',
    'unexplained_gtt', 'spill_primary', 'spill_secondary', 'vram_deficit',
    'other_host_region', 'unknown_driver', 'partial'])
def test_multi_adapter_conflict_retains_unknown(rocm_observation, defect):
    raw, report = rocm_observation
    primary, secondary = report['devices']
    client0, client1 = secondary['clients']
    if defect == 'missing_gtt':
        del client0['requested_bytes']['gtt']
    elif defect == 'missing_vram':
        del client0['requested_bytes']['vram']
    elif defect == 'no_clients':
        secondary['clients'] = []
    elif defect == 'unexplained_gtt':
        # The second client's GTT slack exceeds this excess: checking just
        # aggregate requested/resident totals would conceal the discrepancy.
        client0['resident_bytes']['gtt'] += 1024
        secondary['resident_bytes']['gtt'] += 1024
    elif defect in {'spill_primary', 'spill_secondary'}:
        adapter = primary if defect == 'spill_primary' else secondary
        client = adapter['clients'][0]
        client['resident_bytes']['vram'] -= 4096
        client['resident_bytes']['gtt'] += 4096
        adapter['resident_bytes']['vram'] -= 4096
        adapter['resident_bytes']['gtt'] += 4096
    elif defect == 'vram_deficit':
        client1['requested_bytes']['vram'] += 4096
    elif defect == 'other_host_region':
        client0['resident_bytes']['cpu'] = 4096
        secondary['resident_bytes']['cpu'] = 4096
    elif defect == 'unknown_driver':
        secondary['driver'] = 'other'
    elif defect == 'partial':
        report['status'] = 'partial'
    data = result(raw, report)
    assert data['models'][0]['memory']['residency']['inference']['status'] == 'unknown'
    assert 'GPU offload, VRAM ?' in processes_text(data)
