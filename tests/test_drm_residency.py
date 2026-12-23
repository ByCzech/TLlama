from copy import deepcopy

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
