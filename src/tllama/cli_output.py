"""Human-readable views of the server's public responses."""

from __future__ import annotations

import math

from tllama.client import ClientError
from tllama.cli_locale import number_text, timestamp_text


def size_text(value, *, decimal_units=False):
    if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
        return 'unknown'
    units = ('B', 'kB', 'MB', 'GB', 'TB') if decimal_units else ('B', 'KiB', 'MiB', 'GiB', 'TiB')
    divisor = 1000 if decimal_units else 1024
    for unit in units:
        if value < divisor or unit == units[-1]:
            return f'{number_text(value, 0)} B' if unit == 'B' else f'{number_text(value, 1)} {unit}'
        value /= divisor


def _id(model):
    return str(model.get('digest') or '').removeprefix('sha256:')[:12] or '-'


def _table(headers, rows):
    rows = [[str(value) for value in row] for row in rows]
    widths = [max([len(header), *(len(row[i]) for row in rows)]) for i, header in enumerate(headers)]
    return '\n'.join('  '.join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip()
                     for row in [headers, *rows])


def models_text(data, *, decimal_units=False, show_type=False):
    return _table(['NAME', *(['TYPE'] if show_type else []), 'ID', 'SIZE', 'MODIFIED'], [
        [m.get('name') or m.get('model', '-'), *([m['model_definition']['type']] if show_type else []),
         _id(m), size_text(m.get('size'), decimal_units=decimal_units),
         timestamp_text(m['modified_at']) if m.get('modified_at') else '-']
        for m in data['models']])


def _placement(model, inference, residency):
    if inference.get('status') != 'known':
        size, device = model.get('size'), model.get('size_vram')
        if type(size) is int and type(device) is int and size > 0 and 0 <= device <= size:
            if device == 0:
                return '100% CPU'
            return 'GPU offload, VRAM ?' if device == size else 'CPU/GPU offload, VRAM ?'
        return 'unknown'
    total, cpu, accelerator = (inference[key] for key in ('size_bytes', 'cpu_bytes', 'accelerator_bytes'))
    if (any(type(value) is not int or value < 0 for value in (total, cpu, accelerator))
            or total == 0 or cpu + accelerator != total):
        return 'unknown'
    if not accelerator:
        return '100% CPU'
    observed = residency.get('inference') or {}
    status = observed.get('status')
    if status == 'unified' or (inference['devices']
                               and all(device.get('type') in ('cpu', 'igpu') for device in inference['devices'])):
        return 'CPU/GPU (UMA)' if cpu else 'GPU (UMA)'
    spill = observed.get('gtt_spill_bytes')
    if status not in ('local', 'estimated') or type(spill) is not int or not 0 <= spill <= accelerator:
        return 'CPU/GPU offload, VRAM ?' if cpu else 'GPU offload, VRAM ?'
    parts = [(label, value) for label, value in (('CPU', cpu), ('GPU', accelerator - spill), ('GTT', spill)) if value]
    percentages = '/'.join(f'{number_text(100 * value / total, 0)}%' for _, value in parts)
    labels = '/'.join(label for label, _ in parts)
    return f'{"~" if status == "estimated" else ""}{percentages} {labels}'


def _memory_details(inference, residency, *, decimal_units):
    lines = []
    for component, size in (inference.get('host_extra_components') or {}).items():
        lines.append(f'  HOST EXTRA {component}: {size_text(size, decimal_units=decimal_units)}')
    for adapter in residency.get('devices', []):
        regions = ', '.join(f'{name} {size_text(size, decimal_units=decimal_units)}'
                            for name, size in sorted(adapter['resident_bytes'].items()))
        lines.append(f'  RESIDENCY ({residency["source"]}) {adapter["driver"]} '
                     f'{adapter.get("pci") or "?"}: {regions}')
    observed = residency.get('inference') or {}
    if observed.get('status') == 'estimated':
        size = size_text(observed['gtt_spill_bytes'], decimal_units=decimal_units)
        lines.append(f'  GTT SPILL (estimate): {size}')
    elif observed.get('source') == 'native_allocation_locality':
        lines.append('  PLACEMENT SOURCE: native device-local allocations (not physical residency)')
    return lines


def _expires(model):
    pinned = model.get('expires_never')
    if pinned is True or pinned is None and 'expires_at' in model and model['expires_at'] is None:
        return 'forever'
    return timestamp_text(model.get('expires_at'))


def processes_text(data, *, decimal_units=False, detailed=False):
    headers = ['SIZE', 'PLACEMENT', 'DEVICE', 'HOST EXTRA', 'CONTEXT', 'RUNNER', 'EXPIRES']
    blocks = []
    for model in data['models']:
        memory = model.get('memory') or {}
        inference = memory.get('inference') or {}
        residency = memory.get('residency') or {}
        devices = ','.join(device.get('name') or device.get('backend') or device['id']
                           for device in inference.get('devices', []))
        # Old servers only have the compatibility size. Keep it as a
        # fallback when the new breakdown is completely absent.
        size = inference.get('size_bytes') if inference else model.get('size')
        row = [size_text(size, decimal_units=decimal_units), _placement(model, inference, residency),
               devices or 'unknown', size_text(inference.get('host_extra_bytes'), decimal_units=decimal_units),
               number_text(model['context_length']) if type(model.get('context_length')) is int else 'unknown',
               model.get('runner') or 'unknown',
               _expires(model)]
        name = model.get('name') or model.get('model', '-')
        lines = [f'NAME: {name}  ID: {_id(model)}', _table(headers, [row])]
        if detailed:
            slots = model.get('slots')
            if slots:
                fields = [number_text(slots[key]) if type(slots.get(key)) is int else 'unknown'
                          for key in ('effective', 'configured', 'active', 'waiting')]
                lines.append(f'  SLOTS: {fields[0]} effective / {fields[1]} configured, '
                             f'{fields[2]} active, {fields[3]} waiting')
            lines.extend(_memory_details(inference, residency, decimal_units=decimal_units))
        blocks.append('\n'.join(lines))
    return '\n\n'.join(blocks) if blocks else _table(['NAME', 'ID', *headers], [])


def show_text(model, data, field=None):
    if field:
        value = data.get(field, '')
        if not isinstance(value, str):
            raise ClientError(f'Server returned a non-text {field} field.')
        return value
    details = data.get('details') or {}
    if not isinstance(details, dict):
        raise ClientError('Server returned invalid model details.')
    caps = data.get('capabilities') or []
    if not isinstance(caps, list) or any(not isinstance(c, str) for c in caps):
        raise ClientError('Server returned invalid model capabilities.')
    extra = []
    capabilities = ', '.join(caps) or 'unknown'
    definition = data.get('model_definition')
    if definition is not None:
        if (not isinstance(definition, dict) or not isinstance(definition.get('type'), str)
                or definition['type'] not in {'main', 'mmproj', 'draft'}
                or not isinstance(definition.get('artifacts'), dict)
                or any(role not in {'llm', 'mmproj', 'draft'} or not isinstance(path, str)
                       for role, path in definition['artifacts'].items())):
            raise ClientError('Server returned invalid model definition details.')
        kind = definition['type']
        extra += [f'Type: {kind}']
        files = data.get('artifact_files')
        if files is not None and (not isinstance(files, dict) or files.keys() != definition['artifacts'].keys()
                or any(not isinstance(paths, list) or not paths
                       or any(not isinstance(path, str) or not path for path in paths)
                       or paths[0] != definition['artifacts'][role] for role, paths in files.items())):
            raise ClientError('Server returned invalid model artifact files.')
        for role, path in definition['artifacts'].items():
            paths = files[role] if files is not None else [path]
            if len(paths) == 1:
                extra.append(f'{role.upper()} path (repository-relative): {path}')
            else:
                extra.append(f'{role.upper()} paths (repository-relative, {len(paths)} shards):')
                extra.extend(f'  {part}' for part in paths)
        if kind != 'main':
            capabilities = 'none (helper model)'
            extra += [f'Usage: attach to a main model using its [{kind}].model reference.']
    lines = [f'Model: {model}', f'Architecture: {details.get("family", "unknown")}',
             f'Parameters: {details.get("parameter_size", "unknown")}',
             f'Quantization: {details.get("quantization_level", "unknown")}',
             f'Capabilities: {capabilities}', *extra]
    if data.get('system'):
        lines += ['', 'System:', str(data['system'])]
    if data.get('parameters'):
        lines += ['', 'Parameters:', str(data['parameters'])]
    return '\n'.join(lines)
