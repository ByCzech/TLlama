from copy import deepcopy

import pytest

from tllama.drm_residency import inference_residency, read_drm_residency


KIB = 1024


def write_client(folder, fd, *, driver='amdgpu', pci='0000:03:00.0', client=3845, metrics):
    (folder / str(fd)).write_text(f'drm-driver: {driver}\ndrm-pdev: {pci}\ndrm-client-id: {client}\n{metrics}')


def inference(*types):
    return {'status': 'known', 'devices': [{'backend': 'Vulkan', 'type': kind} for kind in types],
            'accelerator_bytes': 38279083780}


def test_drm_duplicate_fds_and_mi50_spill(tmp_path):
    folder = tmp_path / '10' / 'fdinfo'
    folder.mkdir(parents=True)
    measured = ('drm-resident-vram: 33242636 KiB\ndrm-resident-gtt: 4457892 KiB\n'
                'drm-memory-gtt: 4457892 KiB\namd-requested-vram: 37395440 KiB\n'
                'amd-requested-gtt: 305088 KiB\n')
    for fd in (13, 14):
        write_client(folder, fd, metrics=measured)
    write_client(folder, 12, client=3832, metrics=(
        'drm-memory-vram: 48 KiB\ndrm-memory-gtt: 6184 KiB\n'
        'amd-requested-vram: 48 KiB\namd-requested-gtt: 6188 KiB\n'))
    write_client(folder, 11, driver='i915', pci='0000:00:02.0', metrics='')
    report = read_drm_residency(10, proc_root=tmp_path)
    assert report['status'] == 'observed'
    [device] = report['devices']
    assert len(device['clients']) == 2
    assert device['resident_bytes'] == {'vram': 33242684 * KIB, 'gtt': 4464076 * KIB}
    assert inference_residency(inference('gpu'), report) == {
        'status': 'estimated', 'gtt_spill_bytes': 4152804 * KIB,
    }
    assert inference_residency(inference('igpu'), report)['status'] == 'unified'
    assert inference_residency(inference('gpu', 'gpu'), report)['status'] == 'unknown'
    report['devices'][0]['clients'][1]['requested_bytes'] = {}
    assert inference_residency(inference('gpu'), report)['status'] == 'unknown'


def test_drm_local_regions_and_ambiguous_second_adapter(tmp_path):
    folder = tmp_path / '10' / 'fdinfo'
    folder.mkdir(parents=True)
    write_client(folder, 9, driver='xe', metrics='drm-resident-vram0: 36 MiB\ndrm-resident-system: 0\n')
    report = read_drm_residency(10, proc_root=tmp_path)
    logical = {**inference('gpu'), 'accelerator_bytes': 36 * 1024**2}
    assert inference_residency(logical, report)['status'] == 'local'
    ambiguous = deepcopy(report['devices'][0])
    ambiguous['pci'] = '0000:04:00.0'
    report['devices'].append(ambiguous)
    assert inference_residency(logical, report)['status'] == 'unknown'
    assert read_drm_residency(11, proc_root=tmp_path)['status'] == 'unavailable'


@pytest.mark.parametrize('requested_vram,requested_gtt,cpu,size,expected', [
    # Production Muse Glimmer 1.5 + DF2 capture: no VRAM deficit,
    # intentional GTT, and 0.45% difference between inference and VRAM.
    (23762172, 1166608, 0, 24223908868, 'local'),
    (23762173, 1166608, 0, 24223908868, 'unknown'),  # unexplained VRAM deficit
    (23762172, 1166607, 0, 24223908868, 'unknown'),  # unexplained GTT excess
    (23762172, None,    0, 24223908868, 'unknown'),  # missing requested GTT
    (23762172, 1166608, 1, 24223908868, 'unknown'),  # other host residency
    (23762172, 1166608, 0, 24332513281, 'unknown'),  # VRAM cannot cover size
    (23300000, 1166608, 0, 24223908868, 'unknown'),  # requested VRAM differs >1%
    (23437500, 1166608, 0, 24000000000, 'unknown'),  # resident VRAM differs >1%
])
def test_amd_intentional_gtt_without_spill(tmp_path, requested_vram, requested_gtt, cpu, size, expected):
    from tllama.cli_output import processes_text

    folder = tmp_path / '10' / 'fdinfo'
    folder.mkdir(parents=True)
    write_client(folder, 11, driver='i915', pci='0000:00:02.0', client=4180,
                 metrics='drm-resident-system0: 0 KiB\ndrm-resident-stolen-system0: 0 KiB\n')
    write_client(folder, 12, client=4168, metrics=(
        'drm-resident-vram: 48 KiB\ndrm-resident-gtt: 6184 KiB\n'
        'amd-requested-vram: 48 KiB\namd-requested-gtt: 6188 KiB\n'))
    metrics = ('drm-resident-vram: 23762172 KiB\ndrm-resident-gtt: 1166608 KiB\n'
               f'drm-resident-cpu: {cpu} KiB\namd-requested-vram: {requested_vram} KiB\n')
    if requested_gtt is not None:
        metrics += f'amd-requested-gtt: {requested_gtt} KiB\n'
    for fd in (13, 14):
        write_client(folder, fd, client=4181, metrics=metrics)

    report = read_drm_residency(10, proc_root=tmp_path)
    assert report['status'] == 'observed'
    logical = {**inference('gpu'), 'accelerator_bytes': size, 'size_bytes': size, 'cpu_bytes': 0}
    logical['devices'][0].update(id='d2', name='Vulkan0')
    observed = inference_residency(logical, report)
    assert observed == {'status': expected, 'gtt_spill_bytes': 0 if expected == 'local' else None}
    data = {'models': [{'name': 'demo', 'memory': {'inference': logical,
                         'residency': {**report, 'inference': observed}}}]}
    text = processes_text(data, detailed=True)
    assert ('100% GPU' if expected == 'local' else 'GPU offload, VRAM ?') in text
    assert 'gtt ' in text
    assert 'GTT SPILL (estimate)' not in text
