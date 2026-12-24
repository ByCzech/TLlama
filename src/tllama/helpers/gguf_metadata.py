from __future__ import annotations

import gguf
import math
from tllama.helpers.fim import read_fim_metadata
from typing import Any, Dict, Iterable, Mapping
from enum import IntEnum
from tllama.helpers.draft_metadata import DRAFT_ARCHITECTURES, tensor_summary

try:
    import numpy as np
except Exception:  # pragma: no cover - gguf normally depends on numpy
    np = None


__all__ = (
    "read_gguf_metadata",
    "build_model_metadata_payload",
)


BASE_METADATA_KEYS = (
    "general.architecture",
    "general.name",
    "general.basename",
    "general.size_label",
    "general.parameter_count",
    "general.file_type",
    "general.quantization_version",
    "general.type",
    "adapter.type",
    "general.license",
    "general.license.name",
    "general.license.link",
    "tokenizer.chat_template",
    "tokenizer.chat_template.tool_use",
    "tokenizer.chat_template.systemone",
    "tokenizer.ggml.mask_token_id",
    "tokenizer.ggml.seperator_token_id",
    "clip.has_vision_encoder",
    "split.no",
    "split.count",
    "general.sampling.temp",
    "general.sampling.top_k",
    "general.sampling.top_p",
)


# A projector (mmproj/clip) file is a GGUF like any other and would
# otherwise be indistinguishable from a model. Two independent signals,
# both confirmed against a real mmproj file: the conversion script writes
# arch="clip", and the newer metadata convention adds general.type.
# Either is accepted on its own, because an older projector may predate
# general.type and treating a projector as a model is the failure that
# matters here.
PROJECTOR_ARCHITECTURE = "clip"
PROJECTOR_GENERAL_TYPE = "mmproj"


# GGUF's own place for the sampling values a model's author recommends.
# Mapped to the names build_sampling_kwargs() uses, so a caller never has
# to know GGUF spells temperature "temp".
#
# Confirmed present on only 4 of 17 real-world files (Qwen3.6, Gemma 4):
# it is a newer convention, so its absence is ordinary and says nothing
# about the model.
GGUF_SAMPLING_KEYS = {
    "general.sampling.temp": "temperature",
    "general.sampling.top_k": "top_k",
    "general.sampling.top_p": "top_p",
}


KNOWN_CONTEXT_LENGTH_KEYS = (
    "llama.context_length",
    "deepseek2.context_length",
    "qwen2.context_length",
    "qwen3.context_length",
    "qwen35moe.context_length",
    "gemma.context_length",
    "gemma3.context_length",
    "mistral.context_length",
    "gptoss.context_length",
)


def _as_int(value: Any, default: int = 0) -> int:
    """Convert a normalized metadata value to int."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_str(value: Any, default: str = "") -> str:
    """Convert a normalized metadata value to str."""
    if value is None:
        return default
    return str(value)


def _clean_llama_file_type_name(name: str) -> str:
    """Convert GGUF/Llama file type enum names to Ollama-style quantization labels."""
    for prefix in ("MOSTLY_", "ALL_"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _enum_name_from_value(enum_cls: type[IntEnum], value: int) -> str | None:
    """Return enum member name for a numeric value if the value is known."""
    try:
        return enum_cls(value).name
    except Exception:
        return None


def _quantization_level_from_metadata(meta: Mapping[str, Any]) -> str:
    """
    Resolve a string quantization level suitable for Ollama-compatible details.

    GGUF stores the useful model file type in general.file_type. When possible,
    it is converted through gguf-py's enum to labels such as Q4_K_M or IQ3_S.
    """
    file_type = meta.get("general.file_type")
    file_type_int = None

    if file_type is not None:
        try:
            file_type_int = int(file_type)
        except (TypeError, ValueError):
            file_type_int = None

    if file_type_int is not None:
        for enum_name in ("LlamaFileType", "GGMLQuantizationType"):
            enum_cls = getattr(gguf, enum_name, None)
            if enum_cls is None:
                continue

            resolved_name = _enum_name_from_value(enum_cls, file_type_int)
            if resolved_name:
                return _clean_llama_file_type_name(resolved_name)

        return str(file_type_int)

    quantization_version = meta.get("general.quantization_version")
    if quantization_version is not None:
        return str(quantization_version)

    return "unknown"


def _decode_bytes(value: bytes) -> str:
    """Decode UTF-8 bytes from GGUF metadata in a tolerant way."""
    return value.decode("utf-8", errors="replace")


def _normalize_numpy_value(value: Any) -> Any:
    """Convert numpy values used by gguf-py into plain Python values."""
    if np is None:
        return value

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        if value.dtype == np.uint8:
            return _decode_bytes(value.tobytes())

        if value.ndim == 0:
            return value.item()

        if value.size == 1:
            return value.reshape(-1)[0].item()

        return value.tolist()

    return value


def _normalize_value(value: Any) -> Any:
    """Convert GGUF metadata values into JSON-friendly plain Python values."""
    value = _normalize_numpy_value(value)

    if isinstance(value, bytes):
        return _decode_bytes(value)

    if isinstance(value, memoryview):
        return _decode_bytes(value.tobytes())

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    if isinstance(value, tuple):
        value = list(value)

    if isinstance(value, list):
        normalized = [_normalize_value(item) for item in value]

        if len(normalized) == 1:
            return normalized[0]

        return normalized

    return str(value)


def _iter_field_data_indexes(field: Any) -> Iterable[int]:
    """Yield indexes from a GGUF field data list."""
    data = getattr(field, "data", None)
    if data is None:
        return ()

    try:
        return tuple(int(index) for index in data)
    except TypeError:
        return ()


def _field_to_python_value(field: Any) -> Any:
    """Convert one GGUF field into a plain Python value."""
    parts = getattr(field, "parts", None)
    if parts is None:
        return None

    indexes = tuple(_iter_field_data_indexes(field))
    if not indexes:
        return None

    values = []
    for index in indexes:
        try:
            values.append(_normalize_value(parts[index]))
        except Exception:
            return None

    if len(values) == 1:
        return values[0]

    return values


def _read_selected_fields(reader: Any, keys: Iterable[str]) -> Dict[str, Any]:
    """Read selected GGUF metadata keys from an already-created reader."""
    metadata: Dict[str, Any] = {}

    for key in keys:
        field = reader.fields.get(key)
        if field is None:
            continue

        metadata[key] = _field_to_python_value(field)

    return metadata


def _build_metadata_key_set(reader: Any) -> tuple[str, ...]:
    """
    Build the small GGUF metadata key set needed by TLlama.

    The architecture-specific context length key is added dynamically because
    GGUF architectures do not all use the same prefix.
    """
    keys = set(BASE_METADATA_KEYS)
    keys.update(KNOWN_CONTEXT_LENGTH_KEYS)

    arch_field = reader.fields.get("general.architecture")
    if arch_field is not None:
        arch = _field_to_python_value(arch_field)
        if isinstance(arch, str) and arch:
            keys.add(f"{arch}.context_length")
            keys.update(f"{arch}.{suffix}" for suffix in (
                "pooling_type", "embedding_length", "embedding_length_out", "block_count",
                "rope.freq_base", "rope.scale_linear", "rope.scaling.type",
                "rope.scaling.factor", "rope.scaling.original_context_length"))
            keys.update(key for key in reader.fields if key.startswith(f"{arch}.decision."))

    return tuple(sorted(keys))


def _public_fields(reader, *, verbose=False):
    """JSON-compatible GGUF KV values, preserving their declared types.

    Reader-created bookkeeping fields are not GGUF KV pairs. Arrays are only
    materialized for explicit show requests, never in the persistent cache.
    gguf-py flattens nested arrays; do not misrepresent those as flat arrays.
    """
    result = {}
    for key, field in reader.fields.items():
        types = field.types
        if not types or key in ('GGUF.version', 'GGUF.tensor_count', 'GGUF.kv_count'):
            continue
        array = types[0] == gguf.GGUFValueType.ARRAY
        if array and (not verbose or types.count(gguf.GGUFValueType.ARRAY) > 1):
            continue
        def value(part):
            if types[-1] == gguf.GGUFValueType.STRING:
                return _decode_bytes(part.tobytes())
            item = part.item()
            return None if isinstance(item, float) and not math.isfinite(item) else item
        if array:
            result[key] = [value(field.parts[i]) for i in field.data]
        else:
            result[key] = value(field.parts[field.data[0]])
    return result


def read_gguf_show(paths, *, tensors=False):
    """Read the first header's full KV inventory and all ordered tensor headers.

    GGUFReader maps the file; accessing tensor descriptors does not read or
    allocate tensor payloads. Do not retain the mapping or vocabulary arrays.
    """
    metadata = {}
    inventory = []
    for index, path in enumerate(paths):
        if index and not tensors:
            break
        reader = gguf.GGUFReader(str(path))
        if index == 0:
            metadata = _public_fields(reader, verbose=True)
        if tensors:
            inventory.extend({'name': tensor.name, 'type': tensor.tensor_type.name,
                              'shape': [int(dim) for dim in tensor.shape]}
                             for tensor in reader.tensors)
        del reader
    return metadata, inventory


def read_gguf_metadata(model_path: str) -> Dict[str, Any]:
    """
    Read TLlama-relevant GGUF metadata without initializing llama.cpp inference.

    Return scalar metadata plus a compact FIM inventory from the vocabulary.
    Never return large tokenizer arrays such as tokens, token types or merges.
    """
    reader = gguf.GGUFReader(model_path)
    keys = _build_metadata_key_set(reader)
    metadata = _read_selected_fields(reader, keys)
    metadata.update(_public_fields(reader))
    vocab = reader.fields.get("tokenizer.ggml.tokens")
    metadata["embedding"] = {"vocab_size": len(vocab.data)} if vocab is not None else {}
    metadata["fim"] = read_fim_metadata(reader)
    arch = metadata.get('general.architecture')
    if arch in DRAFT_ARCHITECTURES:
        def field(suffix):
            value = reader.fields.get(f'{arch}.{suffix}')
            return _field_to_python_value(value) if value is not None else None
        metadata['_draft'] = tensor_summary(arch, field('block_count'), field('nextn_predict_layers'),
            field('nextn_shared_target_tensors'), (tensor.name for tensor in reader.tensors))
    return metadata


def _first_present(meta: Mapping[str, Any], keys: Iterable[str], default: Any = None) -> Any:
    """Return the first non-empty value found in metadata."""
    for key in keys:
        value = meta.get(key)
        if value not in (None, ""):
            return value
    return default


def _context_length_from_metadata(meta: Mapping[str, Any], arch: str) -> Any:
    """Resolve context length from architecture-specific GGUF metadata."""
    keys = [f"{arch}.context_length"]
    keys.extend(KNOWN_CONTEXT_LENGTH_KEYS)
    return _first_present(meta, keys, 0)


def _is_projector(meta: Mapping[str, Any]) -> bool:
    """Whether this GGUF is a vision projector rather than a model."""
    if _as_str(meta.get("general.architecture")) == PROJECTOR_ARCHITECTURE:
        return True

    if _as_str(meta.get("general.type")) == PROJECTOR_GENERAL_TYPE:
        return True

    return bool(meta.get("clip.has_vision_encoder"))


def _shard_position(meta: Mapping[str, Any]) -> "tuple[Optional[int], Optional[int]]":
    """The (index, count) this file occupies in a split GGUF, if any.

    split.no is 0-indexed, confirmed against a real two-part model: the
    first file carries split.no = 0 and the second split.no = 1. An
    unsplit file carries neither key, so absence is the reliable signal --
    a default of 0 would be indistinguishable from a genuine first shard
    and would quietly mislabel a file that only had split.count.
    """
    if "split.no" not in meta and "split.count" not in meta:
        return None, None

    index = meta.get("split.no")
    count = meta.get("split.count")

    return (
        _as_int(index, 0) if index is not None else None,
        _as_int(count, 0) if count is not None else None,
    )


def _recommended_sampling(meta: Mapping[str, Any]) -> Dict[str, Any]:
    """The sampling values the model's author put in the GGUF, if any.

    Applied by build_sampling_kwargs() directly above TLlama's own
    baseline: a header saying something about this model beats a fallback
    that says nothing about any model, and anything a person configured
    beats both. Reported by /api/show either way.
    """
    recommended: Dict[str, Any] = {}

    for gguf_key, our_key in GGUF_SAMPLING_KEYS.items():
        value = meta.get(gguf_key)
        if value is not None:
            recommended[our_key] = value

    return recommended


def build_model_metadata_payload(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Build the normalized metadata payload used by TLlama routes and caches."""
    arch = _as_str(meta.get("general.architecture"), "unknown")
    template = _as_str(meta.get("tokenizer.chat_template"), "")

    params = _as_int(meta.get("general.parameter_count"), 0)
    size_label = _as_str(meta.get("general.size_label"), "")
    bits = _quantization_level_from_metadata(meta)

    parameter_size = size_label
    if not parameter_size and params > 0:
        parameter_size = f"{round(params / 1e9)}B"
    if not parameter_size:
        parameter_size = "unknown"

    display_name = _as_str(
        meta.get("general.name")
        or meta.get("general.basename"),
        "",
    )

    context_length = _as_int(_context_length_from_metadata(meta, arch), 0)

    metadata_raw = {
        key: value
        for key, value in meta.items()
        if key != "fim" and (isinstance(value, (str, int, float, bool)) or value is None)
    }

    shard_index, shard_count = _shard_position(meta)

    return {
        "arch": arch,
        "params": params,
        "parameter_size": parameter_size,
        "size_label": size_label,
        "bits": bits,
        "template": template,
        # Native chat selects the named variant for requests carrying tools.
        "tool_template": _as_str(meta.get("tokenizer.chat_template.tool_use"), "") or template,
        "context_length": context_length,
        "display_name": display_name,
        "metadata_raw": metadata_raw,
        "fim": meta.get("fim"),
        "embedding": meta.get("embedding", {}),
        # Optional internal evidence, excluded from public metadata_raw. Old
        # v9 metadata remains valid; imports enrich only the headers they need.
        "_draft": meta.get("_draft"),

        # A projector is not a model and a continuation shard is not a
        # separate model. Reported here so callers that build or list
        # models can tell, rather than each of them re-deriving it from
        # raw keys.
        "is_projector": _is_projector(meta),
        "shard_index": shard_index,
        "shard_count": shard_count,
        "is_continuation_shard": shard_index is not None and shard_index > 0,

        # Empty when the file does not carry them, which is the common
        # case and not a defect.
        "recommended_sampling": _recommended_sampling(meta),
    }
