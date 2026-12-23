"""Logical inference allocations for ps, separate from Ollama sizing."""

_ACCELERATORS = {'gpu', 'igpu', 'accel'}
_WEIGHT_COMPONENTS = {'input_weights', 'output_weights', 'repeating_layers', 'mtp_layers', 'other_weights'}
_STATE = {'kv_cache', 'recurrent_state', 'state_other', 'moe_cache'}


def inference_memory(memory):
    """Use unique native weight ranges and count each other buffer once."""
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
