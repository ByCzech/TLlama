# TLlama

TLlama is a Python server and client for local GGUF inference. It exposes
Ollama-, OpenAI- and Anthropic-compatible API subsets and runs inference in private
`tllama-server` subprocesses based on llama.cpp. It uses FastAPI and Pydantic;
it does not require a Python inference binding.

TLlama combines an Ollama-style model service with direct control over the
native runtime. One daemon can keep model-specific device placement, cache
precision, context, sampling and speculative decoding settings, alongside
generation, vision/audio, embedding and Decision models.

## At a glance

- **Configurable client, daemon and model profiles:** layer system/user client
  TOML preferences and override them from the CLI; inspect daemon CLI/env/TOML
  defaults and keep native load choices in each model profile. Client switches
  cover the remote server, HTTP timeouts, JSON output, request options, units,
  reasoning display and statistics. See the [configuration overview](docs/features.md#inspectable-configuration-and-model-profiles).
- **Independent K and V cache precision per model:** combine, for example,
  `type_k = "q8_0"` and `type_v = "q4_0"`, with global defaults and explicit
  model overrides. This goes beyond Ollama's single global K/V type.
- **Choose the device, including its backend:** assign one model to `ROCm0`,
  another to `Vulkan0` or `CUDA0`, and another to CPU. A main chat model can use
  CUDA/ROCm while auxiliary Decision/embedding models use Vulkan, on another
  card or a second backend view of the same card with shared physical memory;
  see the [placement example](docs/features.md#main-model-and-auxiliary-models-on-different-backends).
  Explicit comma-separated selectors also reach the native multi-device path,
  including mixed backends
  where the model and installed runtime support them.
- **Extended AMD support:** the development runtime includes native legacy
  Vega targets `gfx900`, `gfx906` and `gfx90c`, plus architecture-specific
  `gfx1250` fixes for Instinct MI455X. The hardware guide separates these
  extensions from completed inference qualification. Legacy HIP usually needs
  mmap disabled, or a Vulkan device instead; see the
  [workaround](docs/hardware.md#legacy-hip-mmap-workaround).
- **Experimental Instella-MoE:** the patched native runtime adds the converter,
  loader and model graph for `InstellaMoEForCausalLM`, initially
  Instella-MoE-16B-A3B-Think, beyond the reviewed official llama.cpp/Ollama sources.
- **A choice of native backends:** CPU and OpenBLAS, Vulkan, ROCm/HIP, CUDA
  12.4/12.9/13.3 and Intel SYCL have Debian runtime packaging. Other native
  backends depend on a suitable build; Windows/macOS builds and installers
  are planned.
- **More than chat:** Ollama/OpenAI/Anthropic generation, caller-executed tools,
  inline vision/audio, file transcription and speech synthesis, embeddings,
  text Decision, FIM and speculative decoding use the same model lifecycle.
  The [API guide](docs/api-compatibility.md) defines each supported subset.
- **Parallelism per model:** give the main generation worker several slots and
  a separate helper worker a different slot count. Context is configured per
  slot; client requests can change the generation slot count without editing
  TOML. Independent embedding/Decision workers remain single-slot.
- **Controlled embedding dimensions:** shorter vectors require a declared
  Matryoshka capability or an explicit global/per-model override with a warning.
  Full native vectors are validated before prefix reduction and normalization.
- **Explainable memory reports:** native buffer inventory, deduplicated weight
  payload, CPU/GPU assignment and allocation locality remain separate. Unknown
  data stays unknown; `ps` separates inference allocations and auxiliary host
  buffers, displays native devices and can estimate GTT spill from corroborating
  Linux DRM counters. Ollama-compatible JSON sizes remain separate.
- **Inspectable, reusable model definitions:** human-editable TOML profiles can
  share GGUF weights while keeping different templates, system prompts and
  runtime settings. Complete split GGUF groups are pulled by their first shard,
  stored together and shown in order. Persistent metadata/digest caches support
  moved repositories.
- **Managed native processes:** immutable worker generations, protected active
  requests, idle TTL, cancellation and awaited cleanup keep model changes and
  failures local to their owned worker. No Python inference binding is required.

Start with the [documentation index](TOC.md), the detailed
[features and comparison](docs/features.md), [hardware support](docs/hardware.md)
and [packages and platform roadmap](docs/distribution.md).
TLlama 1.4.0 introduces portable model definitions, content-addressed shared
GGUF groups, protected physical reclamation and local repository maintenance.
Version 1.4.1 records original GGUF filenames in optional plain-text `.inf`
companions, keeping the same stored weights, content addresses and model IDs.
Version 1.5.0 adds typed standalone helpers, explicit speculative strategies,
single-line pull progress and upload staging cleanup/reuse. See the
[release scope and qualification](https://github.com/ByCzech/TLlama/blob/59c607a0b313096b659791903fe44d61fca0ea75/docs/release-review-150.md).
Version 1.5.1 adopts native `b12359-c0819bbbae` (llama.cpp v1.0.0 plus project
changes); Debian requires the matching runtime series or newer. It does not
change model settings or enable additional native features automatically.
See the [1.5.1 release review](https://github.com/ByCzech/TLlama/blob/59c607a0b313096b659791903fe44d61fca0ea75/docs/release-review-151.md).

Version 1.6.0 adds external MTP management, per-device residency limits,
repository/startup improvements and offline show diagnostics. Chat reasoning
responses now use `reasoning`; `reasoning_content` remains an input alias.
See the [1.6.0 release review and upgrade notes](https://github.com/ByCzech/TLlama/blob/59c607a0b313096b659791903fe44d61fca0ea75/docs/release-review-160.md).

Version 1.6.1 accepts native `b12359-e148b6dbe6` with the ROCm 10.2 package
set and selected native fixes, and documents existing SDK/API limits. Earlier
audited runtimes remain supported. See the [1.6.1 review](https://github.com/ByCzech/TLlama/blob/59c607a0b313096b659791903fe44d61fca0ea75/docs/release-review-161.md).

Version 1.6.2 accepts native `b12359-2e8332459a` with faster Vulkan generation
and corrected weight reporting for Inkling 2 Mini. The original Mini thinking
mapping and the pinned recipe cover text/vision chat and ordinary text
`/api/generate`. The earlier `.3` runtime also remains compatible.
See the [Inkling recipe](docs/inkling2-mini.md).

Version 1.6.3 accepts the llama.cpp 1.1.0-based runtime `b12774-c29915854a`,
documents the opt-in Vulkan profile for Inkling 2 Mini, and requires
`gguf` 0.19.0 or newer. See the [runtime audit](docs/runtime-audit-110.md).

Version 1.6.4 accepts the `b12774-6f45615ca8` runtime with the default
`all-v3` Vulkan profile for Inkling 2 Mini. The
[Inkling recipe](docs/inkling2-mini.md#vulkan-profile-and-overrides) documents
the native switches and the full fallback profile.

Version 1.6.5 fixes `/api/show` tool discovery for Inkling 2 Mini and other
compatible templates with `{% generation %}` blocks.

Version 1.6.6 adds the `thinking` capability to `/api/show` for qualified
templates such as Inkling 2 Mini, including configurations with a projector.

Version 1.7.0 accepts the llama.cpp 1.2.0-based native runtime
`b13368-e9b506b2f2` for generation and embeddings, improves sharded GGUF pulls,
and adds request reasoning budgets and worker argument configuration.
See the [changelog](CHANGELOG.md#170) and the
[runtime integration record](docs/runtime-audit-120.md).

Version 2.0.0 adds richer placement and memory diagnostics, configurable
parallel slots, declaration-aware embeddings, audio input/output, stateless
Responses and Anthropic Messages, and richer local model management and
inspection. It accepts corrective native runtime `b13368-74d45976d0` for
generation and embeddings. See the [changelog](CHANGELOG.md#200) for scope.

Version 2.0.1 corrects local GPU placement reporting on Linux AMD GPUs
with intentional GTT allocations; the native runtime is unchanged.
See the [changelog](CHANGELOG.md#201).

Version 2.0.2 prevents redundant concurrent GGUF header scans during lazy
metadata-cache rebuilds. Existing valid cache entries are retained.
See the [changelog](CHANGELOG.md#202).

Version 2.0.3 qualifies GPU placement using native device-local allocation
evidence for discrete CUDA, HIP and SYCL/Level Zero devices, independently of
the process-counter tolerance. Detailed output distinguishes this evidence
from physical residency. See the [changelog](CHANGELOG.md#203).

Version 2.0.4 corrects allocation-based GPU placement when a worker opens
multiple DRM adapters and uses intentional AMD GTT allocations.
See the [changelog](CHANGELOG.md#204).

Upgrading from 1.4.1 or later to 2.0.4 needs no repository conversion or manual
cache reset. Header-cache schema 10 is refreshed lazily; valid content digests
remain reusable. Older
unconverted repositories require the explicit [offline conversion](tools/README.md)
with all writers stopped. See the [changelog](CHANGELOG.md) for migration,
coordination requirements and other release changes.
These pages distinguish implemented features, tested configurations and planned
distribution work.

## Install and start

Install Python dependencies from a checkout:

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e '.[huggingface]'
```

The `huggingface` extra enables model pulling; local models do not require it.
Install the separate [tllama-server](https://github.com/ByCzech/tllama-server)
native runtime and backend libraries appropriate for the host. The default
executable is `/usr/lib/tllama/server/tllama-server`; select another absolute
path with `--runtime-path` or server TOML. Installing TLlama does not build
native backends or download weights.

```sh
tllamad --models-dir ./models
# Another terminal:
tllama list
tllama run MODEL
tllama run MODEL "Explain GGUF in two sentences."
```

Bare `tllama` shows client help. `tllamad` starts the foreground server.
From a checkout, use `python -m tllama` and `python -m tllama.daemon`.
The default listener is `127.0.0.1:54800`.

## Inference from Python

Install the optional client library with `python -m pip install ollama`, start
`tllamad` and replace `MODEL` with a registered name from `tllama list`:

```python
import ollama as tllama

client = tllama.Client(host="http://127.0.0.1:54800", timeout=300.0)
response = client.chat(
    model="MODEL",
    messages=[{"role": "user", "content": "Explain GGUF in one sentence."}],
    stream=False,
)
print(response.message.content)
```

The alias names the compatible client; inference runs in TLlama. No separate
Ollama daemon is needed. The explicit host selects TLlama's port.

See [client examples](docs/client-examples.md) for:

- **Python `ollama`:** basic chat, streaming, conversation history and async calls.
- **Python `openai`:** Chat Completions, stateless Responses, async streaming
  and embeddings; direct HTTP examples cover Anthropic Messages and audio.
- **Python `requests`, `httpx` and `httpx2`:** direct JSON requests, streaming,
  timeouts and error handling.
- **curl:** model listing, chat, generation and both streaming wire formats.
- **JavaScript:** the `ollama` and `openai` libraries, plus dependency-free `fetch`.

## Configure the daemon

```sh
tllamad --config examples/server.toml --check-config
tllamad --config examples/server.toml --print-config
tllamad --config examples/server.toml --models-dir ./models --device Vulkan0
```

Global precedence is **CLI > environment > server TOML > defaults**.
Model definitions and supported request overrides retain their own stronger
precedence. A global device setting is a default for models.

File selection, all flags, environment names, source reporting and reload
behavior are described in [daemon.md](docs/daemon.md). The server configuration
is separate from per-model TOML. See [systemd.md](docs/systemd.md) for installing
the supplied [tllamad.service](systemd/tllamad.service) manually. Debian packages
provide the application and the separate modular native runtime; installation
and planned Linux/Windows/macOS distribution are described in
[distribution.md](docs/distribution.md).

## Client commands and REPL

```sh
tllama list
tllama show MODEL
tllama ps
tllama ps --detailed --json
tllama pull namespace/repository/model-file
tllama cp SOURCE DESTINATION
tllama create MODEL -f model.toml
tllama run MODEL --verbose
tllama stop MODEL
tllama rm MODEL
tllama --host http://server:54800 list --json
```

Interactive `run` uses prompt_toolkit, preloads the model with a spinner,
separates reasoning from the final answer and supports session slash commands.
One-shot prompts and stdin are also supported. Output/JSON stays on stdout;
progress, reasoning and optional timings go to stderr. See
[cli.md](docs/cli.md) for exact dispatch, options, commands and cancellation.
REPL inputs persist privately per server/model by default (`--no-history`
disables persistence). `/save NAME` and `/load NAME` explicitly preserve and
restore conversations and settings. Terminal bells are opt-in through
`[notifications]` or `--bell`/`--no-bell`.

To inspect devices locally without starting the daemon or loading a model:

```sh
tllamad --list-devices
```

Client preferences live in a separate `client.toml`, for example:

```toml
# ~/.config/tllama/client.toml
[client]
host = "http://inference-server:54800"
# timeout = 120

[display]
decimal_units = false
hide_thinking = false
verbose = true
```

Built-in defaults are overlaid by `/etc/tllama/client.toml`, then the user file
under `$XDG_CONFIG_HOME/tllama` (normally `~/.config/tllama`). Only explicitly
set values override earlier values. `--config PATH` instead selects one file
over built-in defaults. CLI flags override the file and supported environment
values; for the server address, `--host` overrides `TLLAMA_HOST`.

```sh
tllama --host http://other-server:54800 --timeout 120 ps --json
tllama --config examples/client.toml ps --no-decimal-units
tllama run MODEL --option num_ctx=32768 --option temperature=0.7 --no-verbose
```

For an interactive session, `tllama run MODEL --option num_ctx=32768` sends the
context setting in the initial preload, before the REPL opens. This avoids
loading with the default context and then reloading solely because the user
changes it in the REPL. The option is retained for subsequent requests without
rewriting the model definition. `--option KEY=VALUE` is repeatable; each VALUE
uses JSON syntax, so numeric values can be written directly as above.

For text generation, configure parallel slots in server/model TOML or use
`tllama run MODEL --option num_parallel=2 --option num_ctx=4096`. Context
is measured per slot and the default is one slot per worker. Detailed status
is available through `tllama ps --detailed`.

This gives the HTTP client direct controls as well as persistent preferences;
it does not change server defaults or model definitions. See the
[client configuration example](examples/client.toml) and [CLI guide](docs/cli.md).

## Models and imports

Only registered TOML definitions appear as models. Public names identify the
repository area:

| Public name | Definition location under the model store |
| --- | --- |
| `MODEL` | `Local/MODEL.toml` |
| `collection/MODEL` | `TLlama/collection/MODEL.toml` |
| `namespace/repository/MODEL` | `HuggingFace/namespace/repository/MODEL.toml` |

To upload a local GGUF from the client:

```toml
[llm]
from = "./model.gguf"
```

```sh
tllama create my-model -f model.toml
```

Relative `from` paths use the client's **CWD**, including when the TOML is
elsewhere. Model and optional projector files are uploaded into the server's
shared `data/<group-sha256>/` storage. Complete split-GGUF groups are supported.
Without `from`, use the exact managed data path from an existing definition.
Creation writes the definition after validation; it does not load or convert
the model. Copying definitions shares weights. Default conflicts require
explicit `--force`. Removing a definition reclaims only its unused managed
groups; other definitions and worker/publication reservations protect shared
or busy weights. Use the local command `tllamad repo check` to check integrity
without cleanup; `--hashes` independently verifies full weight content addresses.

Only repositories still using the old layout require the one-time offline
[format-2 conversion](tools/README.md). Already converted repositories need
no further conversion.
Local additions use `create`; `rebuildrepo` has been removed. See [model-repositories.md](docs/model-repositories.md) and
[configuration.md](docs/configuration.md).

## APIs and model modes

| Workflow | Public endpoints / documentation |
| --- | --- |
| Generation and chat | `/api/generate`, `/api/chat`, `/v1/chat/completions`, `/v1/responses`, `/v1/messages` |
| Model listing/details/lifecycle | [API compatibility](docs/api-compatibility.md), [CLI](docs/cli.md) |
| Function tools | [Native tools](docs/native-tools.md); caller executes functions |
| Image input | [Native vision](docs/native-vision.md), [public API](docs/native-public-api.md) |
| Audio input and file audio | [Chat audio](docs/api-compatibility.md#audio-input-in-chat-completions), [transcription](docs/api-compatibility.md#file-transcription), [speech](docs/api-compatibility.md#file-speech-synthesis) |
| Embeddings | `/api/embed`, `/api/embeddings`, `/v1/embeddings`; [embedding API](docs/embedding-api.md) |
| Decision models | `/v1/systemone`; [Decision API](docs/decision-api.md) |
| Literal text completion and FIM | `/v1/completions`, `/api/generate` with nonempty `suffix`; [FIM](docs/native-fim.md) |
| Embedded MTP | Opt-in model runtime settings; [MTP](docs/native-mtp.md) |

Embedding and Decision models have their own admission/capability contracts;
a generation endpoint does not automatically work on every GGUF architecture.
Image requests require the configured projector and live runtime support.
File audio uses `/v1/audio/transcriptions` for transcription and
`/v1/audio/speech` for synthesis. Text completion and FIM use `/v1/completions`.
Stateless `/v1/responses` supports text, inline images/audio, local reasoning,
structured output and caller-executed function tools.
Anthropic-compatible `/v1/messages` and `/v1/messages/count_tokens` use the
same generation workers; see the [supported subset](docs/api-compatibility.md).
Full Ollama parity and server-side Responses conversation state remain
separate work. The CLI already supports explicit local REPL conversation saves. Create supports
native TOML, local model derivation and a verified-GGUF subset of Ollama structured
create with persistent native or Ollama-named parameters; it does not parse Modelfiles.

Third-party clients can use:

```sh
OLLAMA_HOST=127.0.0.1:54800 ollama list
```

OpenAI-compatible clients use `http://127.0.0.1:54800/v1`. A placeholder API
key may satisfy SDK requirements; TLlama does not turn that placeholder into
public API authentication. See [usage.md](docs/usage.md) and
[request compatibility](docs/request-compatibility.md).

## Runtime, memory and caching

Each admitted worker generation owns its process and immutable load settings.
Changes drain old generations while existing leases finish. Backend selection
and device selectors follow [backend-priority.md](docs/backend-priority.md).
The available backends depend on the installed native runtime.

Model information uses offline GGUF headers and persistent fingerprinted caches,
without loading inference weights. Content digest caches remain separate from
header schema changes. A cold index may take time; subsequent valid cache hits
reuse the stored metadata and digests.

Memory reporting preserves native provenance and unknown values; logical tensor
sizes are not automatically physical RAM/VRAM measurements. See
[native-memory.md](docs/native-memory.md) and [metadata-cache.md](docs/metadata-cache.md).

## Development

```sh
pip install -e '.[test,huggingface]'
pytest -q
```

See [development.md](docs/development.md) for focused checks and hardware smoke
scripts, and [native-config.md](docs/native-config.md) for the supported runtime
vocabulary. The [documentation review](https://github.com/ByCzech/TLlama/blob/59c607a0b313096b659791903fe44d61fca0ea75/docs/release-review-100.md) records the pre-1.0.0
checks and remaining release decisions. TLlama-owned settings are explicit contracts; new upstream options
are not automatically public API features.

## License

[MIT](https://opensource.org/licenses/MIT)
