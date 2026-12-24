"""Logical inference allocations for ps, separate from Ollama sizing."""

_ACCELERATORS = {'gpu', 'igpu', 'accel'}
_WEIGHT_COMPONENTS = {'input_weights', 'output_weights', 'repeating_layers', 'mtp_layers', 'other_weights'}
_STATE = {'kv_cache', 'recurrent_state', 'state_other', 'moe_cache'}


def inference_memory(memory, *, accelerator_ranges=None):
    """Use unique native weight ranges and count each other buffer once.

    Optionally collect the exact accelerator-assigned ranges for placement
    qualification. Do not expose or count these ranges as additional memory.
    """
    result = {'status': 'unavailable', 'reason': None, 'size_bytes': None,
              'cpu_bytes': None, 'accelerator_bytes': None, 'host_extra_bytes': None,
              'host_extra_components': None, 'devices': []}

    def unavailable(reason):
        return {**result, 'reason': reason}

    if memory.get('source') != 'native_memory_api':
        return unavailable('native_inventory_unavailable')
    if memory.get('status') != 'known':
        return unavailable('incomplete_inventory')
    storage = memory.get('weight_storage')
    if not storage or storage['status'] != 'known':
        return unavailable('incomplete_weight_storage')

    models = {owner['id'] for owner in memory['owners'] if owner['kind'] == 'model'}
    devices = {device['id']: device for device in memory['devices']}
    cpu, accelerator = 0, 0
    used_devices = set()
    host_extra = {}
    for interval in storage['intervals']:
        components = {item['component'] for item in interval['relationships']}
        assignment = interval['assignment']
        ids = assignment['device_ids']
        types = {devices[device]['type'] for device in ids}
        if not components <= _WEIGHT_COMPONENTS or assignment['status'] != 'known' or not types:
            return unavailable('unclassified_weight_assignment')
        size = interval['size_bytes']
        if types == {'cpu'} and components == {'input_weights'}:
            host_extra['input_weights'] = host_extra.get('input_weights', 0) + size
            continue
        if types == {'cpu'}:
            cpu += size
        elif types <= _ACCELERATORS:
            accelerator += size
            if accelerator_ranges is not None:
                accelerator_ranges.append((interval['buffer_id'], interval['offset_bytes'], size, ids))
        else:
            return unavailable('unclassified_weight_assignment')
        used_devices.update(ids)

    # Host-pinned work and output staging are auxiliaries even when owned by
    # the main context. Ordinary host compute belongs to the CPU portion when
    # non-input model weights are assigned to CPU.
    cpu_layers = cpu > 0
    for buffer in memory['buffers']:
        owners, size = buffer['owners'], buffer['size_bytes']
        weights = [item['component'] == 'model_weights' and item['owner_id'] in models for item in owners]
        if any(weights):
            if not all(weights):
                return unavailable('shared_weight_nonweight_buffer')
            continue
        if size is None:
            return unavailable('unknown_buffer_size')
        if size == 0:
            continue
        ids = buffer['device_ids']
        types = {devices[device]['type'] for device in ids}
        kind = buffer['memory_kind']
        components = {item['component'] for item in owners}
        if kind == 'device' and types and types <= _ACCELERATORS:
            accelerator += size
            if accelerator_ranges is not None:
                accelerator_ranges.append((buffer['id'], 0, size, ids))
        elif kind in {'host', 'host_pinned'} and (components & _STATE
                                                 or kind == 'host' and cpu_layers and 'compute' in components):
            if types != {'cpu'}:
                return unavailable('unclassified_buffer_assignment')
            cpu += size
        elif kind in {'host', 'host_pinned'}:
            label = '+'.join(sorted(components)) or 'other'
            host_extra[label] = host_extra.get(label, 0) + size
            continue
        else:
            return unavailable('unclassified_buffer_assignment')
        used_devices.update(ids)
    return {**result, 'status': 'known', 'size_bytes': cpu + accelerator, 'cpu_bytes': cpu,
            'accelerator_bytes': accelerator, 'host_extra_bytes': sum(host_extra.values()),
            'host_extra_components': host_extra,
            'devices': [device for ident, device in devices.items() if ident in used_devices]}

# Only ordinary owned device allocations with an explicit discrete-device
# attribute. Vulkan heap locality is not a residency guarantee under memory
# pressure; retain the independently qualified DRM policy for Vulkan.
_DIRECT_DEVICE_ALLOCATIONS = {
    'cudaMalloc': ({'CUDA'}, 'cuda.device_integrated'),
    'hipMalloc': ({'HIP', 'ROCm'}, 'hip.device_integrated'),
    'sycl::malloc_device': ({'SYCL'}, 'level_zero.device_integrated'),
    'zeMemAllocDevice': ({'SYCL'}, 'level_zero.device_integrated'),
}


def _local_device_allocation(allocation, device):
    profile = _DIRECT_DEVICE_ALLOCATIONS.get(allocation['native_api'])
    if profile is None or device['type'] != 'gpu':
        return False
    backends, integrated_property = profile
    return (device['backend'] in backends
            and allocation['device_ids'] == [device['id']]
            and allocation['kind'] == 'device'
            and allocation['origin'] == 'allocated'
            and allocation['locality'] == 'device_local'
            and type(allocation['native_properties'].get(integrated_property)) is int
            and allocation['native_properties'][integrated_property] == 0
            and allocation['size_bytes'] is not None)


def accelerator_allocations_local(memory, inference, ranges):
    """Prove local allocation of every counted accelerator byte.

    The validated report relates weight payload ranges/buffer capacities to
    allocation spans. Coverage must be complete and unambiguous per range;
    sizes of native allocations are never added to the inference totals.
    This is allocation locality, not a physical page residency measurement.
    """
    if (inference['status'] != 'known' or not inference['accelerator_bytes']
            or sum(size for _, _, size, _ in ranges) != inference['accelerator_bytes']):
        return False
    locality = memory.get('allocation_locality')
    if not locality or locality['status'] not in {'known', 'partial'}:
        return False

    devices = {device['id']: device for device in memory['devices']}
    buffers = {buffer['id']: buffer for buffer in memory['buffers']}
    allocations = {allocation['id']: allocation for allocation in locality['allocations']}
    missing = {item['buffer_id'] for item in locality['missing_components']}
    if None in missing:
        return False
    bindings = {}
    for binding in locality['bindings']:
        bindings.setdefault(binding['buffer_id'], []).append(binding)

    for buffer_id, start, size, ids in ranges:
        # A multi-device assignment without per-range identity is ambiguous.
        # Independent, single-device ranges can still cover multiple GPUs.
        if len(ids) != 1 or buffer_id in missing:
            return False
        device = devices[ids[0]]
        buffer = buffers[buffer_id]
        if (buffer['memory_kind'] != 'device' or buffer['backing'] != 'allocated'
                or device['id'] not in buffer['device_ids']):
            return False
        end = start + size
        covered = []
        for binding in bindings.get(buffer_id, ()):
            offset, length = binding['buffer_offset_bytes'], binding['size_bytes']
            if offset is None or length is None:
                # An unknown extent might overlap the range being qualified.
                return False
            left, right = max(start, offset), min(end, offset + length)
            if left >= right:
                continue
            allocation = allocations[binding['allocation_id']]
            if (binding['allocation_offset_bytes'] is None
                    or not _local_device_allocation(allocation, device)):
                return False
            covered.append((left, right))
        position = start
        for left, right in sorted(covered):
            if left != position:  # Reject both gaps and ambiguous overlap.
                return False
            position = right
        if position != end:
            return False
    return True
