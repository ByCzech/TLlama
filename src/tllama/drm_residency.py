"""Linux DRM client memory observations for a running worker."""

from pathlib import Path
import sys


_UNITS = {'B': 1, 'KiB': 1024, 'MiB': 1024**2}


def _bytes(value):
    fields = value.split()
    if len(fields) == 1:
        fields.append('B')
    if len(fields) != 2 or not fields[0].isascii() or not fields[0].isdecimal() or fields[1] not in _UNITS:
        return None
    if len(fields[0]) > 20:
        return None
    return int(fields[0]) * _UNITS[fields[1]]


def _regions(fields, prefix):
    return {key[len(prefix):]: size for key, value in fields.items()
            if key.startswith(prefix) and (size := _bytes(value)) is not None}


def _client(text):
    fields = {key: value.strip() for line in text.splitlines()
              if ':' in line for key, value in [line.split(':', 1)]}
    driver, client_id = fields.get('drm-driver'), fields.get('drm-client-id')
    if not driver or not client_id or not client_id.isdecimal():
        return None
    resident = _regions(fields, 'drm-resident-')
    if driver == 'amdgpu':
        resident = {**_regions(fields, 'drm-memory-'), **resident}
    if not resident:
        return None
    return (driver, fields.get('drm-pdev'), client_id), {
        'id': client_id, 'resident_bytes': resident,
        'requested_bytes': _regions(fields, 'amd-requested-') if driver == 'amdgpu' else {},
    }


def read_drm_residency(pid, *, proc_root=Path('/proc')):
    report = {'source': 'linux_drm_fdinfo', 'scope': 'process_drm_clients',
              'status': 'unavailable', 'devices': []}
    if sys.platform != 'linux' or type(pid) is not int or pid <= 0:
        return report
    proc = proc_root / str(pid) / 'fdinfo'
    try:
        files = sorted(proc.iterdir())
    except OSError:
        return report
    groups = {}
    complete = True
    for path in files:
        try:
            with path.open(encoding='ascii', errors='replace') as stream:
                parsed = _client(stream.read(65536))
        except FileNotFoundError:
            continue  # An FD may close during the snapshot.
        except OSError:
            complete = False
            continue
        if parsed is None:
            continue
        (driver, pci, client_id), client = parsed
        groups.setdefault((driver, pci), {}).setdefault(client_id, client)
    for (driver, pci), clients in groups.items():
        resident = {}
        for client in clients.values():
            for region, size in client['resident_bytes'].items():
                resident[region] = resident.get(region, 0) + size
        report['devices'].append({'driver': driver, 'pci': pci, 'resident_bytes': resident,
                                  'clients': list(clients.values())})
    if groups:
        report['status'] = 'observed' if complete else 'partial'
    return report


def _amd_spill(clients):
    """Infer spill only from matching requested VRAM and GTT deltas."""
    spill = requested_vram = 0
    for client in clients:
        resident, requested = client['resident_bytes'], client['requested_bytes']
        if not {'vram', 'gtt'} <= resident.keys() or not {'vram', 'gtt'} <= requested.keys():
            return None
        request_vram = requested['vram']
        requested_vram += request_vram
        vram_deficit = request_vram - resident['vram']
        gtt_excess = resident['gtt'] - requested['gtt']
        if vram_deficit > 0 or gtt_excess > 0:
            if vram_deficit != gtt_excess:
                return None
            spill += vram_deficit
    return spill, requested_vram


def inference_residency(inference, report):
    """Relate process-level counters to one unambiguous accelerator."""
    unknown = {'status': 'unknown', 'gtt_spill_bytes': None}
    devices = [device for device in inference['devices'] if device['type'] != 'cpu']
    if devices and all(device['type'] == 'igpu' for device in devices):
        return {**unknown, 'status': 'unified'}
    size = inference['accelerator_bytes']
    if (inference['status'] != 'known' or not size or len(devices) != 1
            or devices[0]['type'] != 'gpu' or report['status'] != 'observed'):
        return unknown
    adapters = [item for item in report['devices'] if any(item['resident_bytes'].values())]
    if len(adapters) != 1 or adapters[0]['pci'] is None:
        return unknown
    adapter = adapters[0]
    if {'ROCm': 'amdgpu', 'CUDA': 'nvidia'}.get(devices[0]['backend'], '') not in adapter['driver']:
        return unknown
    resident = adapter['resident_bytes']
    vram = sum(value for region, value in resident.items() if region.startswith('vram'))
    nonlocal_regions = {region: value for region, value in resident.items()
                        if region in {'gtt', 'system', 'memory', 'cpu', 'stolen'}}
    # Model payload and kernel accounting have different units of allocation.
    # Use their agreement within 1% only as a guard for process-level estimates.
    local_vram = size <= vram <= size + size // 100
    if nonlocal_regions and not any(nonlocal_regions.values()) and local_vram:
        return {'status': 'local', 'gtt_spill_bytes': 0}
    if adapter['driver'] == 'amdgpu':
        estimate = _amd_spill(adapter['clients'])
        if estimate is not None:
            spill, requested = estimate
            if abs(requested - size) <= size // 100:
                if 0 < spill <= size:
                    return {'status': 'estimated', 'gtt_spill_bytes': spill}
                # Zero spill means every client's requested VRAM is resident
                # and its GTT residency does not exceed requested GTT. Allow
                # deliberate GTT allocations, not unexplained host residency.
                if (spill == 0 and local_vram
                        and not any(value for region, value in nonlocal_regions.items() if region != 'gtt')):
                    return {'status': 'local', 'gtt_spill_bytes': 0}
    return unknown


def permits_native_locality(inference, report):
    """Do not hide incomplete or conflicting observed residency evidence.

    Native allocation locality may resolve a missing physical observation
    or a positive VRAM accounting discrepancy (driver overhead). Explicitly
    requested GTT does not contradict native locality when every AMD client
    on that adapter has no VRAM deficit or GTT excess. Check each adapter
    independently; never attribute process totals to individual GPU buffers.
    Unexplained nonlocal residency, a VRAM shortfall or a partial DRM read
    still prevents the allocation-based fallback.
    """
    if report is None:
        return True
    if report['status'] == 'unavailable':
        return not report['devices']
    if report['status'] != 'observed':
        return False
    vram = 0
    for adapter in report['devices']:
        clients = adapter.get('clients', ())
        for client in clients:
            requested, resident = client['requested_bytes'], client['resident_bytes']
            if 'vram' in requested and requested['vram'] > resident.get('vram', 0):
                return False
        for region, value in adapter['resident_bytes'].items():
            if region.startswith('vram'):
                vram += value
            elif (region.startswith(('gtt', 'system', 'stolen'))
                  or region in {'memory', 'cpu'}) and value:
                if region == 'gtt' and adapter['driver'] == 'amdgpu' and clients:
                    estimate = _amd_spill(clients)
                    if estimate is not None and estimate[0] == 0:
                        continue
                return False
    return vram >= inference['accelerator_bytes']


def observe_workers(generations):
    return {pid: read_drm_residency(pid) for pid in {entry['pid'] for entry in generations}
            if pid is not None}
