"""Translate explicit create parameters to the single, native TOML contract."""

from tllama.helpers.model_toml import parse_model_toml
from tllama.native_params import RUNTIME_TYPES, SAMPLING_TYPES
from tllama.ollama_options import RUNNER_ALIASES

_OTHER = {
    "system": {"prompt"},
    "template": {"jinja"},
    "fim": {"order"},
    "embedding": {"is_matryoshka", "matryoshka_dimensions", "allow_unverified_dimensions"},
    "mmproj": {"warmup", "image_min_tokens", "image_max_tokens", "batch_max_tokens"},
}
_ALIASES = set(RUNNER_ALIASES) - set(RUNTIME_TYPES) | {
    "num_parallel", "num_predict", "num_keep", "repeat_last_n",
    "draft_num_predict", "mirostat",
}


def _native_key(name):
    if "." in name:
        section, key = name.split(".", 1)
        allowed = {"runtime": RUNTIME_TYPES, "sampling": SAMPLING_TYPES, **_OTHER}
        if key in allowed.get(section, ()):
            return section, key
    # Unqualified seed is the sampling seed, as in Ollama. A worker seed
    # must be explicitly qualified.
    elif name in SAMPLING_TYPES:
        return "sampling", name
    elif name in RUNTIME_TYPES:
        return "runtime", name
    return None


def apply_create_parameters(text, parameters, *, default_strategy=None):
    """Overlay parameters without materializing inherited/global defaults.

    Qualified native names win over unqualified names, which win over aliases.
    A native spelling of an alias's primary target suppresses that alias,
    including side effects such as disabling context shift.
    """
    if not parameters:
        return text
    spec = parse_model_toml(text)
    if spec.model_type != "main":
        raise ValueError("Create parameters require a main model definition.")
    direct, qualified, aliases = {}, {}, {}
    for name, value in parameters.items():
        key = _native_key(name)
        if key is not None:
            (qualified if "." in name else direct)[key] = value
        elif name in _ALIASES:
            aliases[name] = value
        else:
            raise ValueError(f"Unknown create parameter {name!r}.")
    direct.update(qualified)
    if ("sampling", "stop") in direct and isinstance(direct["sampling", "stop"], str):
        direct["sampling", "stop"] = [direct["sampling", "stop"]]
    if any(value is None for value in direct.values()):
        raise ValueError("Create parameters must not be null; omit an unspecified value.")
    # Alias validation, using the same request-side checks. Validate only the
    # aliases still selected after resolving native precedence.
    primary = {key: ("runtime", target) for key, target in RUNNER_ALIASES.items()}
    primary.update(num_parallel=("runtime", "parallel"), num_predict=("sampling", "max_tokens"),
                   num_keep=("sampling", "n_keep"), repeat_last_n=("runtime", "last_n_tokens_size"),
                   draft_num_predict=("runtime", "draft_n_max"), mirostat=("sampling", "mirostat_mode"))
    aliases = {key: value for key, value in aliases.items() if primary[key] not in direct}
    from tllama.helpers.common import validate_sampling_options
    validate_sampling_options(aliases)
    if any(value is None for value in aliases.values()):
        raise ValueError("Create parameters must not be null; omit an unspecified value.")
    translated = {}
    for name, value in aliases.items():
        if name == "num_gpu":
            translated["runtime", "n_gpu_layers"] = "auto" if value == -1 else value
            if value == 0:
                translated.update({("runtime", "device"): "none", ("runtime", "offload_kqv"): False,
                                   ("runtime", "op_offload"): False, ("runtime", "fit"): False})
        elif name == "num_batch":
            translated["runtime", "n_batch"] = translated["runtime", "n_ubatch"] = value
        elif name == "num_thread":
            translated["runtime", "n_threads"] = translated["runtime", "n_threads_batch"] = value
        elif name == "num_keep":
            translated["sampling", "n_keep"] = value
            translated["runtime", "context_shift"] = True
        elif name == "num_predict":
            translated["sampling", "max_tokens"] = max(value, -1)
        elif name == "draft_num_predict":
            strategy = direct.get(("runtime", "spec_type"), spec.runtime.get("spec_type", default_strategy))
            if value == 0:
                translated["runtime", "spec_type"] = "none"
            elif strategy != "none" or ("runtime", "spec_type") not in direct:
                translated["runtime", "spec_type"] = strategy if strategy not in (None, "none") else "draft-mtp"
                translated["runtime", "draft_n_max"] = value
        else:
            translated[primary[name]] = value
    if aliases.get("num_predict") == -2:
        translated["runtime", "context_shift"] = False
    translated.update(direct)
    for (section, key), value in translated.items():
        if section not in spec.document:
            spec.document[section] = {}
        try:
            spec.document[section][key] = value
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Cannot store create parameter {section}.{key}: {exc}") from exc
    result = spec.document.as_string()
    final = parse_model_toml(result)
    if (final.mmproj_model is not None or final.mmproj_from is not None) and (
            final.runtime.get("context_shift") is True and "n_keep" in final.sampling):
        raise ValueError("num_keep context shifting is unsupported by the native multimodal runtime")
    return result
