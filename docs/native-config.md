# Native configuration

Default generation/embedding runtime fingerprint in the current source:
**b13368-e9b506b2f2**; previously supported builds remain accepted. See
[runtime-audit-120.md](runtime-audit-120.md) for the
independent feature audit sets and actual tested configurations.
The native configuration modules do
not import llama-cpp-python. Their vocabulary is TLlama-owned and pinned to the
parser/protocol; an upstream option does not automatically become a TLlama API.

Public inference uses managed native workers. Explicit selectors remain native
runtime controls; automatic backend priorities are documented in
[backend-priority.md](backend-priority.md). No Python inference binding is used.

## Resolution and defaults

`native_config.resolve_worker_config()` takes BackendConfig, a parsed TOML and
storage paths resolved by the caller. It returns a launch contract, resolved
runtime values and their sources, global/model sampling and the default system
prompt. It does not load weights, read GGUF metadata, import files or start a
process. Missing device selection defers backend selection until worker startup.

| Setting | Native migration policy |
|---|---|
| `device` | Model TOML `[runtime].device` > global daemon configuration > automatic backend priority |
| Context | Request `num_ctx` > TOML `n_ctx` > global context per slot; global default 0 allows native fitting or trained context |
| Parallel slots (text generation) | Request `num_parallel` > model TOML `parallel` > daemon setting; default 1 |
| GPU layers | Explicit placement retains default `all`; automatic placement fits unset GPU layer count natively; explicit counts retained on GPU attempts |
| CPU | `device=none` forces layers 0, operation/KV/projector offload disabled; explicit contradictory offload rejected |
| Fit / context shift | Fit: automatic policy unless `[runtime].fit` overrides it; CPU off; context shift off unless runtime `context_shift` or request `num_keep` enables it |
| Flash attention | Off unless configured; supplied model profiles remain on |
| Batch / ubatch | 512 / 512 unless configured |
| Threads | Omitted when unset: native automatic policy, replacing the binding's thread defaults |
| Mmap / mlock | True / false, resulting in `mmap`; explicit combinations map to the four modes below |
| K/V types | Explicit f16 baseline; shorthand expanded independently in each precedence layer |
| Sampling | Request > TOML > global explicitly configured values > GGUF recommendations supplied by caller > TLlama baseline |
| Sampler chain | Native chain; no promise of identical floating-point/token results to the binding |

Global daemon defaults resolve CLI > environment > server TOML > defaults;
see [daemon.md](daemon.md). Native device selectors (`none`, `Vulkan0`, `ROCm0`,
`CUDA0`, comma-separated device names) are not persistent physical IDs. Backend
visibility overrides remain per-child environment values. Automatic placement
and discovery follow [backend-priority.md](backend-priority.md) and
[device-inventory.md](device-inventory.md), rather than a guessed physical ID.

Within one KV layer, `type_k`/`type_v` override `type_kv`. A TOML shorthand overrides
both global sides; a TOML side overrides only that side. Allowed names/enums:
f32/0, f16/1, bf16/30, q8_0/8, q4_0/2, q4_1/3, iq4_nl/20, q5_0/6, q5_1/7.
These are the pinned parser's KV types, not its full weight quantization list.

## CLI mapping

Load options are typed and validated before CLI serialization. `WorkerLaunchSpec`
copies nested option containers and prevents additional options from replacing
supervisor-owned model/address/parallel/security fields. CLI is executed without
a shell; paths and serialized values stay individual argv elements.

| TLlama runtime setting | Native CLI | Scope |
|---|---|---|
| Model / projector / active draft paths | `--model`, `--mmproj`, `--spec-draft-model` | Resolved storage paths; draft only for DFlash |
| `device`, `n_gpu_layers` | `--device`, `--n-gpu-layers` | Load |
| `n_ctx`, `parallel` | `--ctx-size` (total), `--parallel` | Load; context per slot in TLlama |
| `fit_target_mib` | `--fit-target` | Load; nonnegative integer MiB, broadcast to all devices |
| `fit` | `--fit on/off` | Load; optional boolean override, CPU attempts always off |
| `type_k`, `type_v`, `flash_attn` | `--cache-type-k`, `--cache-type-v`, `--flash-attn on/off` | Load |
| `n_batch`, `n_ubatch` | `--batch-size`, `--ubatch-size` | Load |
| `n_threads`, `n_threads_batch` | `--threads`, `--threads-batch` | Load |
| `main_gpu`, `tensor_split` | `--main-gpu`, CSV `--tensor-split` | Load; main_gpu does not choose a backend |
| `split_mode` 0/1/2 | `--split-mode none/layer/row` | Load |
| `use_mmap`, `use_mlock` | `--load-mode none/mmap/mlock/mmap+mlock` | Load |
| `context_shift` | `--context-shift` / `--no-context-shift` | Load; request `num_keep` enables it |
| `offload_kqv`, `op_offload` | Positive/negative `--kv-offload`, `--op-offload` | Load |
| `swa_full`, `spm_infill` | Positive flags when true, omitted when false | Load; spm flag is not proof of public FIM parity |
| `rope_scaling_type` -1/0/1/2 | Omit / `--rope-scaling none/linear/yarn` | Load; longrope has no parser mapping |
| `rope_freq_base`, `rope_freq_scale` | `--rope-freq-base`, `--rope-freq-scale` | Load |
| `yarn_ext_factor/attn_factor/beta_fast/beta_slow/orig_ctx` | Corresponding `--yarn-*` flags | Load |
| `numa` false/0, true/1, 2, 3 | Omit, distribute, isolate, numactl | Load; mirror is unavailable in this parser |
| `seed` | `--seed`; explicit request seed wins | Worker sampler default |
| `last_n_tokens_size` | Native request `repeat_last_n`, default 64 | Request fallback originating in runtime config |
| `no_perf` | `--no-perf` / `--perf` | Internal libllama perf; server request wall-clock timings remain separate |
| `kv_overrides` | Typed CSV `--override-kv` entries | TOML-only; bool/int64/finite float/string |
| `lora_path`, `lora_scale` | `--lora` / `--lora-scaled` | Resolved inside model store; no new `[lora]` section |
| `spec_type` | Omitted when unset; `--spec-type none/draft-mtp/draft-dflash` when explicit | Load; speculative methods are opt-in |
| `draft_n_max` | `--spec-draft-n-max` only with MTP/DFlash; default 3 when enabled | Load; see [native-mtp.md](native-mtp.md) and [native-dflash.md](native-dflash.md) |
| `draft_device` | `--spec-draft-device` | Active external MTP/DFlash; unset follows main device |
| `draft_n_gpu_layers` | `--spec-draft-ngl`; auto/all, -1=all, or nonnegative int32 | Active external MTP/DFlash; unset native auto |
| `draft_type_k`, `draft_type_v` | `--spec-draft-type-k`, `--spec-draft-type-v` | Active external MTP/DFlash; separate KV names/enums, unset f16 |
| `draft_n_ubatch` | `--spec-draft-n-ubatch` | Active external MTP/DFlash; nonnegative int32, 0/unset follows main ubatch |
| `embedding` | `--embeddings` when true; speculation explicitly disabled | Load mode; see [native-embeddings.md](native-embeddings.md) |
| `pooling_type` -1/1/2/3 | Omit / `--pooling mean/cls/last` | Embedding load only; -1 retains the model default |
| `[template].jinja` | `--jinja --chat-template-file` | Private 0600 file owned and removed by worker |
| `[mmproj].image_min_tokens/max_tokens/batch_max_tokens` | `--image-min-tokens`, `--image-max-tokens`, `--mtmd-batch-max-tokens` | Projector load |
| `[mmproj].warmup` | `--warmup` / `--no-warmup` | **Whole worker**, replacing projector-only scope |

Decision mode is selected from audited GGUF Decision metadata, rather than a
new runtime flag. See [native-decision.md](native-decision.md) for its separate
head/template contract, conflicting generation settings and private transport.

LoRA's native loading behavior is used; the old binding's automatic mmap override
is not emulated. Scaled LoRA paths containing ':' cannot be represented by this
pinned parser and are refused. CSV quotes/commas in other paths/metadata strings
are escaped. KV override keys/strings must fit the native 127-byte UTF-8 fields.
TOML round-trip content is retained; resolving does not rewrite supplied files.

## Parallel slots and context

`parallel` is a positive integer. An explicit `n_ctx` is the requested
context per slot. For example, `parallel=2` and `n_ctx=4096` launch with
`--parallel 2 --ctx-size 8192`. The total must fit the native int32 CLI
parameter. With `n_ctx=0`, native fitting can select the total automatically;
when fitting is disabled TLlama uses GGUF trained context times the slot count.
If trained context is unavailable for a multi-slot launch without fit, set
`n_ctx` explicitly. The native runtime may align or cap context. The effective
per-slot context and slot count are read from `/props` at readiness.

Each independent worker has its own slot count. A projector or draft in the same
process shares those slots. Embedding and Decision workers use one slot; an
explicit model or request setting above 1 is rejected for these modes. A global
default above 1 applies to generation workers. The initial qualification covers
text chat and completion.

Each additional slot can increase K/V cache and compute buffer requirements.
Use `tllama ps --detailed` to see effective context, slots and memory. See
[daemon settings](daemon.md#server-toml-and-cli-reference) and
[client load controls](ollama-options.md).

## Native fit memory margin

`[runtime] fit = true/false` explicitly enables/disables native fitting for GPU
attempts. If omitted, automatic device selection fits an unset GPU layer count;
explicit devices or explicitly configured layer counts retain their existing
default of fitting off. Explicit `fit = true` also makes an otherwise unset
layer count automatic on an explicitly selected GPU. Explicit counts remain
explicit; native fitting may only adjust context when its size is unset (0).
CPU placement and CPU fallback always disable fit and force zero GPU layers.
The daemon environment spelling is `TLLAMA_RUNTIME_FIT=true/false`.

Global server TOML and model TOML accept `[runtime] fit_target_mib = 512`.
The model value overrides the global value. The global environment spelling is
`TLLAMA_RUNTIME_FIT_TARGET_MIB=512`. An omitted value preserves the native
default, currently 1024 MiB (1 GiB) per device. Zero is accepted.

This is a target for memory to leave free when native fitting is enabled, not
an allocation, an additional KV cache, or bytes added to reported memory use.
It has no effect when `--fit` is off. The scalar is passed unchanged as one
`--fit-target` value, so the native server broadcasts it to all devices.
Known projector requirements are intended to be added separately by the native
server; the margin does not replace them. Native estimation and device-mapping
limitations still apply. Lower margins can fit more work but may allow OOM.

```toml
[runtime]
n_ctx = 132864
fit = true
fit_target_mib = 512
```

To require full weight offload without automatic fitting, use this in the
model TOML (or as global runtime defaults):

```toml
[runtime]
n_ctx = 132864
n_gpu_layers = -1
fit = false
```

This emits `--n-gpu-layers all --fit off` for GPU attempts. `fit = false`
alone also selects all layers when no count was configured. Existing model
`n_gpu_layers = -1` without a fit override continues to mean all/off.
Explicit `n_gpu_layers = "auto"` clears an inherited layer count and selects
native automatic placement, respecting the configured fit policy. The integer
-1 remains the distinct all-layers setting.
Full offload still permits intentional host input/output/staging buffers.
If it cannot fit, an OOM is not treated as an acceleration initialization
failure and does not trigger automatic CPU fallback.

Restart/unload the resident model to apply changed load settings. Native
`LLAMA_ARG_*` variables are removed from inherited worker environments; use the
TLlama setting rather than exporting `LLAMA_ARG_FIT_TARGET` to the daemon.

## Request mapping and validation

`build_native_sampling()` applies the existing TLlama precedence and translates
`mirostat_mode` to `mirostat`, `max_tokens` to `n_predict`, nonpositive top_k to 0,
and TOML token-bias keys to a JSON token-ID map. An unset seed is omitted so the
worker's configured seed applies; a request seed of 0 remains explicit.

An unset or negative token limit maps to native -1. Public 0 is passed unchanged
to the native runtime (including its current one-token behavior); public -2 is translated to -1 with
context shifting disabled. See [ollama-options.md](ollama-options.md) for all
20 client parameters, request runner overrides and reload behavior.
Empty messages/prompts remain ModelManager preload/unload policy, not sampler work.
Format, thinking/template kwargs and public response mapping follow the public
adapter contract in [native-public-api.md](native-public-api.md). Model system
prompts are inserted only when the request does not provide its own.

| Removed/rejected setting | Reason or replacement |
|---|---|
| `tfs_z`, even 1.0 | No native tail-free equivalent; no silent emulation |
| Negative temperature | Native would clamp to greedy; refuse the semantic change |
| Unknown names, unsupported KV/enum values, nonfinite values | Explicit configuration/request errors rather than a silent drop/clamp |

`model_path` still comes from `[llm]`. Dedicated context/K/V environment spellings
remain authoritative instead of duplicate `TLLAMA_RUNTIME_N_CTX/TYPE_*` variables.
Structured `stop`, `logit_bias` and `kv_overrides` remain TOML-only in the environment
interface. Public sampler input keeps its existing supported field scope.

## Preview and verification

From the repository root, with dependencies installed:

```bash
TLLAMA_RUNTIME_DEVICE=Vulkan0 PYTHONPATH=src python scripts/worker-config.py \
  --toml /path/to/Qwen3.6-35B-A3B-UD-IQ3_S.toml
```

Repeat for `Qwen3.6-35B-A3B-UD-mmproj-IQ3_S.toml`. The expected differences are:
text ctx 4096, K/V q4_0/q4_0; vision ctx 0, K/V q8_0/q4_0 and a projector path.
Both retain flash attention on. TOML device wins if present. `--models-dir` can
override the store for preview; `--ctx` simulates a request context override.

The JSON contains requested runtime settings, sources, argv and native sampling.
It is explicitly a dry run: key/template paths are illustrative, no process is
started, and GGUF recommended samplers are not read. Effective slot context,
device/kernel availability, template/vision parity and allocations are runtime
checks in the following integration milestones.

Sources: pinned `common/arg.cpp` (flags/CSV/KV types), `include/llama.h` and
`ggml/include/ggml.h` (enums), `tools/server/server-common.cpp` and
`tools/server/server-task.cpp` (request/response protocol). The original
configuration checkpoint inspected b11552-ec2797836f; current compatibility
admission follows the reviewed sets in runtime-audit-070.md.

ModelManager now resolves these settings for owned worker generations; see
[native-residency.md](native-residency.md) for leases, capacity, TTL and the
managed hardware check. Public API translation is integrated; see
[native-public-api.md](native-public-api.md).
