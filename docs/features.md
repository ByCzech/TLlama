# Features and practical advantages

TLlama provides a model service, client and configuration layer over a patched
llama.cpp runtime. Its main advantages are explicit per-model control, extended
native model/hardware support, configurable client/daemon interfaces and
inspectable runtime evidence.
See the [documentation index](../TOC.md) for the complete guide set.

## Independent K and V precision

Cache precision is a model setting rather than a server-wide compromise:

```toml
[llm]
model = "Local/model.gguf"

[runtime]
device = "Vulkan0"
n_ctx = 32768
flash_attn = true
type_k = "q8_0"
type_v = "q4_0"
```

This is a configuration example, not a quality recommendation for every model.
`type_kv` sets both sides; `type_k` and `type_v` override individual sides within
that layer. Model settings override global values independently. The native
parser supports f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0 and q5_1; the
actual architecture/backend must also support the chosen combination.

The baseline is f16/f16. Quantized V with flash attention off is rejected by
the pinned native runtime. Instella's tested recipe requires matching K/V types.
Smaller caches trade precision for memory; the observed FIM quality change
between q4_0 and f16 makes that trade-off concrete. See
[configuration](configuration.md) and [native settings](native-config.md).

llama.cpp already exposes separate K/V switches; TLlama makes them available
through daemon configuration and persistent model profiles. The reviewed Ollama
implementation passes one global type to both native switches.

## Model placement across devices and backends

Set `[runtime].device` in each model definition to the exact native selector.
For example, three definitions can select `ROCm0`, `Vulkan0` and `none`
respectively under one daemon, with different contexts and cache settings.
CUDA and SYCL use the same configuration path; there is no model/backend whitelist
in the selector validator. The installed runtime supplies the actual devices.

Three distinct capabilities matter:

| Scope | TLlama behavior |
| --- | --- |
| Different models, different backends | Each model resolves its own device and owns its own worker; choose a global `max_loaded_models` cap or per-device limits via `[[lifecycle.device]]` |
| One model, explicit device list | Comma-separated native selectors are passed unchanged; layer/row splitting and `tensor_split` remain native controls |
| Automatic placement | An ordered backend policy tries one backend family per attempt, then CPU; it does not create a mixed-backend group |

### Main model and auxiliary models on different backends

A main chat model can use CUDA or ROCm while Decision and embedding models use
Vulkan under the same daemon. Each registered model has its own selector and
private worker. For example, with these GGUF files already registered/stored:

```toml
# models/Local/main-chat.toml
[llm]
model = "Local/main-chat.gguf"

[runtime]
device = "CUDA0" # Use ROCm0 instead for the intended AMD native device.
n_ctx = 32768
```

```toml
# models/Local/helper-decision.toml
[llm]
model = "Local/helper-decision.gguf"

[runtime]
device = "Vulkan0"
```

```toml
# models/Local/helper-embedding.toml
[llm]
model = "Local/helper-embedding.gguf"

[runtime]
device = "Vulkan0"
embedding = true
pooling_type = -1
```

These examples illustrate placement. The Decision file must be a supported
Decision GGUF; its mode comes from metadata, not the filename, and does not use
`embedding = true`. The embedding file must support the documented pooling
contract. Retain each model's required context, batch, K/V and attention settings;
see [Decision configuration](native-decision.md) and
[embedding configuration](native-embeddings.md).

To permit all three profiles to remain resident, set the daemon's server TOML:

```toml
[lifecycle]
max_loaded_models = 3
```

The default is one resident model; increasing this limit permits more workers
but does not reserve sufficient GPU memory for them. Each model can then be
called by its public name: `main-chat`, `helper-decision`, `helper-embedding`.
For example, `tllama run main-chat` uses the chat profile, and
`tllama run helper-embedding 'Text to embed'` returns embeddings.

Selectors include the backend, so `CUDA0`, `ROCm0` and `Vulkan0` are distinct
native choices despite sharing index 0. In the reviewed Ollama scheduler,
`main_gpu = 0` considers index 0 in each backend group and chooses a candidate;
it does not explicitly name a backend. Ollama internally distinguishes device
IDs by backend, so the difference is direct per-model configuration rather
than an inability to identify its devices.

Use the selectors actually reported by the installed runtime; `Vulkan0` is not
automatically an auxiliary card or the same physical card as `CUDA0`/`ROCm0`.
The [inventory guide](device-inventory.md) explains enumeration, visibility and
the separation between native rows and physical PCI evidence.

### One physical card exposed through two backends

The same physical card can, when supported by its drivers/runtime, be exposed
as both a native CUDA/ROCm device and a Vulkan device. TLlama permits a model
to use its CUDA/ROCm selector and a different model to use its Vulkan selector.
The configuration above therefore also supports this arrangement if the chosen
selectors refer to that same card. No TLlama change or cross-API buffer sharing
is required: they are separate worker processes with independent allocations.

Both workers compete for the same physical memory and compute resources.
Weights, K/V caches, compute buffers and backend overhead consume that shared
capacity; the two backend views do not provide two pools of VRAM. TLlama's
resident-model limit counts workers, not per-physical-GPU budgets, and native
fit uses the selected backend's memory estimates. There is no coordinated
physical-memory reservation across the workers; sufficient memory and actual
driver/model compatibility must be verified on the host. Concurrent use may
contend and is not a promise of higher throughput.

This is configuration support verified in the resolver/launch/residency paths,
not a new hardware qualification of simultaneous CUDA/ROCm and Vulkan inference.

### A single model across multiple devices

For a compatible ordinary generation model, a requested mixed-backend profile
can look like this:

```toml
[llm]
model = "Local/model.gguf"

[runtime]
device = "CUDA0,Vulkan0"
split_mode = 1
tensor_split = [1.0, 1.0]
```

Both selectors must exist and refer to the intended devices. One physical GPU
can appear through several backends: listing it twice does not create additional
VRAM. Do not use two views of the same card as if they were two independent
cards to increase a single model's capacity. This multi-device example targets
distinct physical devices; the per-model worker example above is a separate
use case. TLlama does not deduplicate physical devices or promise that every
cross-backend/model combination works. Mixed-backend execution remains a
hardware qualification item. Instella rejects native `--split-mode tensor`
(mode 3, not exposed by this TLlama configuration); this is distinct from the
`tensor_split` ratios used with layer/row modes. Its layer/row recipes remain
unqualified.

Explicit placement bypasses the automatic backend preference list, even if the
selected backend is absent from that list. A failed explicit placement is
reported; it is not silently moved to another device. `main_gpu` is a native
index within the selected setup, not a backend selector or persistent PCI ID.

With no explicit device, the default order is CUDA, ROCm, SYCL, Vulkan, then CPU.
Administrators can reorder it or select CPU only. Known selected-accelerator
startup failures can advance to the next candidate; arbitrary model, OOM and
protocol failures are not a reason to replay requests across backends.
See [backend priorities](backend-priority.md) and [device inventory](device-inventory.md).

## Native model and hardware extensions

- **Instella-MoE:** converter, GGUF architecture, loader and gated MLA/FarSkip
  graph are included experimentally in the native fork. The initial target is
  AMD Instella-MoE-16B-A3B-Think. The maintainer confirmed loading, inference and
  thinking with matching K/V types. This is not a claim about all Instella
  families, cache combinations or backends. The implementation credits Csaba
  Kecskemeti's community port; see [source evidence](feature-source-audit.md).
- **Legacy Vega on modern ROCm:** the development package set adds native
  gfx900/gfx906/gfx90c kernels and matching optional BLAS add-ons. gfx90c does
  not need to impersonate gfx900. The open legacy HIP mmap problem and its
  no-mmap workaround remain documented in [hardware](hardware.md).
- **Instinct MI455X/gfx1250:** the native fork distinguishes its instruction
  capabilities from RDNA4, avoiding unsupported dot2/WMMA paths. This is a source
  compatibility fix, without a local MI455X inference acceptance run.
- **Older and newer NVIDIA hardware:** versioned CUDA plugins retain a CUDA
  12.x route for Maxwell/Pascal/Volta while offering CUDA 13.3 for newer cards.
  P100/CUDA12.9 is a tested configuration, rather than an inferred compatibility
  claim. CUDA version selection and family mappings are in [hardware](hardware.md).
- **CPU and Intel GPU choices:** portable CPU variants and OpenBLAS are packaged;
  Intel SYCL includes oneMKL, oneDNN and Level Zero integration. Additional CPU
  libraries and architectures remain build-dependent.

These extensions belong partly to the native runtime and partly to packaging.
The Python service does not implement GPU kernels. Ordinary upstream model
support, including the accepted Nemotron 3.5 Bolt support, is credited to the
native upstream base rather than presented as a unique TLlama invention.

## Inspectable configuration and model profiles

TLlama brings persistent client preferences, inspectable service defaults and
per-model runtime profiles into one configuration workflow. The CLI exposes
both client behavior and supported inference controls directly:

| Scope | Persistent configuration | Direct controls |
| --- | --- | --- |
| Client connection and display | System then user `client.toml`; a user can replace individual settings | `--host`, `--timeout`, `--config`, `--json`, `--decimal-units` / `--no-decimal-units` |
| Run/REPL presentation and requests | `[display] verbose` and `hide_thinking`; request controls remain explicit | `--verbose` / `--no-verbose`, `--hide-thinking` / `--show-thinking`, `--option KEY=VALUE`, `--system`, `--think`, `--format`, `--keep-alive` |
| Daemon | `server.toml`, environment and CLI overrides | Listener/storage/runtime selection, device/backend defaults, context/K/V settings, lifecycle and telemetry; `--check-config` and `--print-config` |
| Model runtime | Each model's `[runtime]`, sampling, template and system settings | Context, device placement, independent K/V precision, native fitting and safety margin, MTP and other typed load controls |

- Client files layer built-in defaults, `/etc/tllama/client.toml`, then
  `$XDG_CONFIG_HOME/tllama/client.toml` (normally `~/.config/tllama/client.toml`).
  A user file can change only display preferences while retaining the system
  server address, or explicitly replace that address. `--config PATH` reads only
  the selected file over built-in defaults. CLI flags override supported
  environment settings and file defaults. Binary sizes are the default; JSON
  continues to carry the original byte values.
- Daemon defaults resolve CLI > environment > server TOML > built-in defaults.
  Per-model definitions and supported request overrides provide stronger scoped
  settings. `--check-config` validates configuration before serving;
  `--print-config` reports resolved values and their sources.
- Load controls include context, batches, CPU threads, GPU layers, split mode,
  native `fit` and `fit_target_mib`, RoPE/YaRN, NUMA, mmap/mlock,
  operation/KV offload, LoRA and typed GGUF metadata
  overrides. Templates, system prompts, sampling and FIM ordering are also
  explicit model settings. Extra native flags are also available through
  global `[engine].args`, and inheriting `LLAMA_ARG_*` is opt-in. TLlama-managed
  flags follow extra arguments; native parsing determines repeatable-option behavior.
- Different public model names can share the same GGUF/projector files while
  using different settings. `cp` copies a definition, not another copy of the
  weights. This saves disk space; it does not promise shared in-memory workers
  across different public names.
- TOML rewrites preserve comments and formatting. Repository rebuilding has a
  dry-run mode and protects existing backup files when forced regeneration is
  requested.
- GGUF sampling recommendations are used where explicit settings are absent.
  Unsupported settings fail visibly instead of silently disappearing.

Compared with the reviewed Ollama CLI, TLlama adds explicit connection/timeout
flags, common full-response `--json` output, repeated `--option KEY=VALUE` request
overrides and layered client TOML preferences. Ollama already has options for
timings, thinking display, format and keep-alive; those basic capabilities are
not exclusive to TLlama.

For example, `tllama run MODEL --option num_ctx=32768` includes the requested
context in the first interactive preload and subsequent requests. It avoids
the default-context load followed by a reload that can occur when context is
changed only after entering the REPL. The reviewed Ollama client exposes
`/set parameter num_ctx` in its REPL but no generic run-time CLI option for this
workflow; model defaults and HTTP requests remain alternative Ollama workflows.
See [context before loading](cli.md#choose-the-context-before-loading).

The native `llama-server` already has extensive runtime flags, environment
settings and router model presets. TLlama's advantage is the integrated client
configuration and named per-model service layer around those controls, alongside
its OpenAI-compatible HTTP API. It is not a claim to expose more total native
flags than llama.cpp, or every option through an OpenAI request body.

See [client configuration and CLI](cli.md), [example client TOML](../examples/client.toml),
[daemon configuration](daemon.md), [model configuration](configuration.md),
[native fit controls](native-config.md#native-fit-memory-margin)
and [model repositories](model-repositories.md).

## Parallelism per generation worker

Choose the number of slots globally, per registered model or in an Ollama
generation request as `options.num_parallel`. For example:

```toml
# Main generation model's TOML
[runtime]
parallel = 4
n_ctx = 8192
```

A separate auxiliary generation model can use `parallel = 1` on its own
device. An embedding or Decision worker is always single-slot; an inline
projector or attached speculative draft shares the main worker rather than
owning separate slots. The example requests 8192 tokens per slot (32768
total); actual context depends on the admitted runtime. Additional requests
wait with protected generation leases; changing slot count drains the previous
worker before replacing it. This avoids disrupting in-flight inference.
Use `tllama ps --detailed` to see effective slots and active/waiting requests.

Native llama.cpp already implements parallel slots and router presets;
Ollama documents a server-wide `OLLAMA_NUM_PARALLEL` setting. TLlama's
practical distinction is its combination of persistent per-model slot
profiles, request-level overrides, per-slot context sizing and managed
generation replacement. It is not a new inference scheduler or a guaranteed
throughput improvement. See [parallel settings](native-config.md#parallel-slots-and-context)
and [residency](native-residency.md).

## Memory evidence beyond a process-size estimate

The native `/tllama/memory` extension supplies structured evidence to TLlama:

| Evidence | Practical use |
| --- | --- |
| Deduplicated backend buffers | Keep model, KV, compute, projector and adapter costs visible |
| Occupied weight ranges | Exclude sparse mmap holes and padding from weight payload; count tied/shared roles once |
| Final weight assignment and layers | Explain actual CPU/GPU offload, independently of a buffer's provider |
| Allocation locality and properties | Inspect successful CUDA/HIP/SYCL/Vulkan allocation paths and their documented coverage |
| Optional bounded tensor diagnostics | Trace a suspicious tensor/layer without treating repeated tensor roles as extra storage |

The compact Ollama-compatible JSON retains its own `size` and `size_vram`
derivation. TLlama's human `ps` instead shows the model name/ID and
`SIZE`, `PLACEMENT`, `DEVICE`, `HOST EXTRA`, context, runner and expiry.
It separates inference allocation bytes from auxiliary host allocations.
On Linux, process-level DRM counters are read where available; for an
unambiguous AMD discrete accelerator, matching requested/resident counters
can support an estimated `GPU/GTT` split. Unified memory is identified
separately, and missing evidence is shown as unknown or `GPU offload, VRAM ?`.
A reported 100% logical GPU offload is not proof that all buffers are in VRAM.

For example, the following is an illustrative display, not a hardware result:

```text
NAME: example/model/large  ID: c41c8198c001
SIZE      PLACEMENT         DEVICE   HOST EXTRA  CONTEXT  RUNNER    EXPIRES
35.7 GiB  ~89%/11% GPU/GTT  Vulkan0  11.2 GiB    32768    llamacpp  forever
```

Unlike the documented Ollama processor split, this view can distinguish
possible slow host-memory spill from CPU assignment without counting
auxiliary host buffers as CPU inference work. The native inventory and
process observation have different scopes; the estimate does not identify
individual physical buffers, cover every backend or measure utilization.
Polling does not load models, refresh TTL or hash weights. See the
[memory contract](native-memory.md) and [CLI guide](cli.md).

## APIs and workflows in one service

| Workflow | Implemented surface and benefit |
| --- | --- |
| Text and chat | Ollama generate/chat, OpenAI Chat Completions, literal Completions, stateless Responses and Anthropic Messages, with documented stream/result shapes |
| Structured output | JSON/schema requests through the supported adapters and native sampler |
| Function tools | OpenAI call IDs/deltas and Ollama argument objects; validated tool histories and results; functions remain caller-executed |
| Image understanding | Inline images and a matching projector, with native capability checks and model-specific image-token controls |
| Audio | Inline WAV input to Chat Completions/Responses; file transcription with typed SSE or complete text and complete or streamed WAV/PCM16 speech responses for capable models |
| Semantic embeddings | Modern/legacy Ollama and OpenAI routes; text/token inputs, declaration-aware reduced dimensions, float/base64 encoding and inline-image extensions for capable models |
| Text Decision models | `/v1/systemone` with choice, score and noul questions; Laya, Nimble and Clef have integrated typed contracts |
| Speculative decoding | Configured embedded/external MTP or DFlash, draft limit per model and measured accepted/drafted statistics |
| FIM | Literal prefix/suffix with model token metadata and configurable order; protocol support is separate from completion quality |
| Model management | Local TOML profiles or structured local creation, ordered GGUF shard inspection, verbose tensor inventory and component licenses |
| Local and remote CLI | Interactive and one-shot use, stdin, model management, JSON output, reasoning display and locale-aware human statistics |

These are useful shared capabilities, not all exclusive to TLlama. Text
generation workers support a configurable number of parallel inference slots,
with one slot by default and queued requests above capacity. File audio uses `/v1/audio/transcriptions`
and `/v1/audio/speech`. Single text completions and FIM use `/v1/completions`.
Stateless `/v1/responses` and Anthropic `/v1/messages` use the same generation
workers; `/v1/messages/count_tokens` counts the prepared native input.
Stateful Responses and full Ollama compatibility remain separate work. The [API guide](api-compatibility.md)
and [runtime audit](runtime-audit-070.md) specify the actual surface and tested scope.

## Controlled embedding dimensions

Shortening vectors is not a generic inference optimization. TLlama validates
the native full-width vector, then permits prefix reduction and normalization
when the model's declared Matryoshka support allows the requested width.
Explicit, digest-matched Hugging Face configuration declarations can be
imported into model TOML. Unknown declarations do not become false metadata.
A user can override the default safe policy globally and in either direction
per model; using an unverified shorter width logs a warning.

Ollama already exposes a `dimensions` request parameter. The practical
advantage in TLlama is explicit control over potentially lossy reduction and
provenance, rather than a claim that dimensionality reduction itself is new.
It does not reduce native inference work or guarantee retrieval quality.
See [embedding dimensions](embedding-api.md#dimensions-and-encoding).

## Model storage and process ownership

Local GGUF imports can upload complete header-validated split-file groups and
projectors from a remote client, using digest-verified staging before publishing
the model definition. Direct Hugging Face pulls use an optional dependency and
retain a recognizable repository-derived model name. Giving the first shard
fetches and validates the whole group, reports shard progress and registers
the common basename. `show` lists all ordered shards for each component.
Alternate suffixes or exact extensionless remote files can be selected explicitly.
This is a file-based workflow rather than Ollama registry compatibility.

Metadata comes from GGUF headers without starting inference. Persistent JSON
header and SHA-256 digest caches have independent schemas, and repository-relative
identity lets valid entries survive a mount-point change. A cold digest calculation
can still read the full file. These caches complement shared weight storage;
they do not replace filesystem permissions or the model definition registry.

Private native subprocesses isolate worker load settings. A definition or load
configuration change creates a new generation while admitted leases protect
the old one. Shared loads, expiry after last use, unload, worker failure and
shutdown use the same ownership model for generation, embeddings and Decision.
Cleanup is awaited and failed cleanup keeps capacity occupied. Private transport
credentials are separate from the public API, which has no built-in authentication.

See [imports](cli.md#create-and-import-models), [metadata cache](metadata-cache.md),
[worker transport](native-worker.md) and [residency](native-residency.md).

## Comparison with the reviewed projects

The original external source comparison is dated 27 October 2026, with a
28 October configuration update. The new parallelism, placement, embedding
and API rows reflect the 2.0.0 development tree and the later public documentation
review on 23 December 2026. Upstream development can change these details;
see the [source audit](feature-source-audit.md) for boundaries and references.

| Area | TLlama | Reviewed Ollama | Official llama.cpp |
| --- | --- | --- | --- |
| K/V control | Independent K/V, global and per model | One global `OLLAMA_KV_CACHE_TYPE`, sent to both sides | Independent native K/V flags already exist |
| Device placement | Per-model native selectors, explicit lists across installed backends | Scheduler selects a backend group; numeric `main_gpu` and visibility controls also exist | Native device lists/split controls already exist |
| Instella-MoE | Experimental native-fork converter/loader/graph | No Instella registration found in inspected source | No Instella registration found in inspected source; community PR credited |
| Legacy ROCm deployment | Development kernels plus optional matching BLAS add-ons | Hardware/runtime policy differs; no blanket exclusivity claim | Generic HIP/GCN support already exists; the complete deployment is a separate concern |
| Memory inspection | Fork memory endpoint plus validated public provenance, payload/assignment/locality | No equivalent TLlama endpoint is claimed | Inspected source has no `/tllama/memory` extension |
| Client configuration and CLI | Layered system/user TOML; explicit address, timeout, JSON, request-option and display switches | Reviewed CLI uses `OLLAMA_HOST` for the address; no equivalent layered client preferences or common connection/JSON/option switches found | Rich native server flags, environment, router presets and web UI settings; a different scope from TLlama's remote CLI client |
| Service configuration | Persistent per-model TOML, inspectable global CLI/env/TOML layers and managed workers | Modelfiles, options and server environment have their own scope | Native flags/configuration and server capabilities; not the TLlama model-definition service |
| Native fitting policy | Global/model `fit` and `fit_target_mib`; automatic fitting or explicit all/off | Scheduler and runner policies have their own controls | `--fit`, `--fit-target` and explicit GPU-layer settings already exist |
| Parallel generation | Global/model/request slot count; per-slot context and draining replacement | Documented server-wide `OLLAMA_NUM_PARALLEL` | Native slots, router model presets and slot monitoring already exist |
| Inference placement | Host extras, device names, qualified DRM GTT estimate, unknown/UMA handling; separate compatibility JSON | Documented `PROCESSOR` split and `size`/`size_vram` | Native logs, slot/metrics endpoints and router memory policies; the TLlama inventory extension is fork-specific |
| Embedding reduction | Declaration-aware policy, matched HF import, global/per-model opt-in with warning | Documented `dimensions` parameter | Native embedding computation; TLlama implements its own reduction policy |
| Multiple client APIs | Ollama, OpenAI and Anthropic subsets, shared model profiles and lifecycle | OpenAI/Anthropic adapters already documented, plus Ollama routes | Native OpenAI-compatible and additional server routes; TLlama adds its public compatibility layer |

The intended distinction is practical control and integrated extensions. GPU
backends, separate native K/V switches, embeddings and many model architectures
come from llama.cpp and its contributors. No universal speed, quality or
hardware-compatibility advantage is implied.
