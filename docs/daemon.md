# Daemon configuration

`tllamad --list-devices` forwards the configured native runtime's device table
and exits without starting the server or loading a model. `--config`,
`--no-config` and `--runtime-path` retain their normal precedence. See the
[device guide](device-inventory.md#one-shot-daemon-command-12) for scope and limits.

`tllamad` runs the server in the foreground. `tllama` is the HTTP client.
The source equivalents are `python -m tllama.daemon` and `python -m tllama`.

Framework documentation routes (`/docs`, `/redoc`, `/openapi.json` and
`/docs/oauth2-redirect`) are disabled. The daemon serves its application APIs
without loading a browser documentation UI or its external assets.

```sh
tllamad --config server.toml --check-config
tllamad --config server.toml --print-config
tllamad --config server.toml --device Vulkan0 --port 54801
tllamad --no-config --models-dir ./models --log-level debug
```

`--help` and `--version`
do not read server configuration or import the application. Inspection exits
without importing FastAPI, creating storage, discovering GPUs, or loading a
model. `--print-config` emits JSON with each effective value and its source;
it includes schema-owned settings only, never Hugging Face tokens or the full
process environment. Invalid configuration exits 2 with a diagnostic on stderr.
`--check-config` checks the configuration contract; runtime availability and
model/device compatibility are checked when actually used.

Use `tllamad --help` for server options and `tllamad repo <command> --help`
for a repository operation. Debian installs `man tllamad`.

## Local repository integrity check

```sh
tllamad repo check
tllamad repo check --hashes --json
tllamad repo check --models-dir /var/lib/tllama/models --hashes
tllamad --config server.toml repo check --json
```

This is a one-shot **local filesystem command**, not a request to a running
daemon. Run it on the machine/filesystem containing the model repository,
with the intended repository account's permissions. It neither starts nor
contacts an HTTP server and does not start a native worker. The ordinary
server configuration selects `storage.models_dir`; `--models-dir` overrides
it. `--config`/`--no-config` and `--models-dir` work before `repo` or after
`check`. Configuration/device inspection modes cannot be combined with it.

The default checks portable definitions and references, complete managed shard
groups and GGUF headers, path-cache identities, reservations and the deferred
cleanup queue. `--hashes` additionally reads every valid group's bytes and
independently verifies its content address, ignoring digest caches. It holds
a temporary reservation during long reads instead of the global repository
lock. Concurrent definition/data changes make the report incomplete.

The command performs no repair, cache refresh, pending cleanup, stale-record
removal or storage initialization. Only full hashing's temporary coordination
pin changes; it is released without triggering deferred GC. Immediate staging
entries are inventoried without traversing active download jobs. A missing or
unknown repository/control state is reported, never created or reinterpreted.

Exit status is 0 for a complete report without integrity errors, 1 for errors
or incomplete inspection, 2 for invalid CLI/configuration, and 130 for Ctrl+C.
Regenerable caches, stale/retained records and valid orphan groups are warnings.
Unknown protection prevents labeling groups as orphans. `--json` prints the
complete version-1 report; human output lists issues. Ctrl+C is cooperative:
chunked byte reads stop and pin release finishes before returning.

Reports are diagnostic snapshots, not authorization for subsequent deletion.
Local `prune --apply` performs fresh reference/pin checks under
the repository lock through unlink. No `tllama repo` command or public
`/api/repo/*` endpoint is installed. HTTP API expansion requires prior agreement
with the maintainer; repository maintenance remains local.

## Local repository pruning

```sh
tllamad repo prune
tllamad repo prune --json
tllamad repo prune --models-dir /var/lib/tllama/models --apply
tllamad --config server.toml repo prune --apply --json
```

The default is a read-only preview of complete unreferenced, unreserved data
groups and the exact weight, cache and matching upload-hardlink paths to remove.
`--apply` makes a fresh inventory and keeps the repository lock through deletion;
it does not accept a previous report as authorization. Referenced or reserved
groups are preserved. An incomplete or invalid inventory blocks all deletion.

Like `repo check`, this command runs locally without HTTP or native workers.
`--models-dir` is optional and follows normal server configuration precedence;
configuration selectors work before `repo` or after `prune`. `--hashes` belongs
to `check`, not `prune`. Exit statuses are 0 for success, 1 for inspection or
deletion errors, 2 for CLI/configuration errors, and 130 for Ctrl+C. Cancellation
finishes the current group's deletion and reports partial progress; remaining
scheduled groups stay in the durable retry queue.

Independent caches, staging/download leftovers and stale reservation records
are not swept. See [pruning details](repository-prune.md) for ownership,
recovery and coordination requirements.

### Offline upload cleanup

`tllamad repo prune-uploads [--apply] [--json] [--models-dir PATH]` is a separate
operation for abandoned complete/partial uploads and their associated caches.
Stop every daemon using the repository first; live/retained reservations block
the command, including a new daemon's lifetime marker while idle. The default
is read-only preview. Apply rechecks and removes staging entries only, never
published weights or model definitions. There is no TTL. See
[upload cleanup details](cli.md#create-and-import-models) for retry consequences
and the requirement to stop older daemons that do not publish lifetime markers.

## Local repository inspection and statistics

```sh
tllamad repo inspect my-model
tllamad repo inspect --group GROUP_SHA256 --json
tllamad repo stats
tllamad repo stats --models-dir /var/lib/tllama/models --json
```

`inspect` selects either a public model name or a lowercase data-group SHA-256.
It lists all component groups (including projector/LoRA), shard paths, current
definition references, reservation state, weight bytes and whether the group
is a current prune candidate. `stats` summarizes sharing, groups by usage and
managed weight sizes. JSON includes the underlying inventory, reservation and
cache/staging diagnostics. These commands only read local files under the
repository lock. They never initialize/repair storage, drain the cleanup queue,
refresh caches, start/contact HTTP or load a model.

Group weight bytes count canonical files once per group, independently of the
number of definitions sharing them; per-definition bytes include its unique
component groups. Unique-inode bytes count each `(device, inode)` once across
managed weights. Neither is an allocation/RSS measurement or guaranteed disk
space savings. Cache/upload/staging bytes are excluded. Prune candidate weight
bytes exclude live/retained pins and matching upload-path reservations and are
only a snapshot, not deletion authorization. A later `prune --apply` rechecks.

The structural inventory does not verify full content hashes; use `repo check
--hashes` separately. Invalid/incomplete inventory gives exit 1, marks byte
counts incomplete and reports candidate bytes as unknown rather than zero.
Known valid-group byte counts can still be shown. Usage categories prioritize
definition references over reservations; the separate `reserved` flag can be
true for a referenced group. CLI/configuration errors exit 2, Ctrl+C exits 130.
Normal storage/configuration selectors work before `repo` or after the command.

## Sources and file selection

For global settings: **CLI > environment > server TOML > defaults**.
Source syntax, keys and types are checked while reading; effective values are
validated before serving. Empty environment strings mean unset, except
`TLLAMA_BACKEND_PRIORITY=""`, which explicitly selects CPU-only policy.

Choose one server file, without merging several files:

1. `--config PATH`.
2. `TLLAMA_CONFIG`.
3. `$XDG_CONFIG_HOME/tllama/server.toml` (default `~/.config/tllama/server.toml`;
   on Windows, `%APPDATA%/tllama/server.toml` when available).
4. `/etc/tllama/server.toml`.

The first existing default file wins. An explicitly selected missing,
unreadable or malformed file fails; it never falls back to another file.
`--no-config` bypasses both file selection and discovery, including
`TLLAMA_CONFIG`. No file is required when none of the default paths exists.

Client address selection stays independent: when changing the listener port,
use `tllama --host HOST:PORT` or include that port in the client's `TLLAMA_HOST`.
The client does not read server TOML or `TLLAMA_PORT`.

Relative configuration and storage paths are relative to the daemon's **CWD**,
including paths written inside server TOML. `~` expands on the server host.
The native executable must be an absolute path. Global runtime `lora_path`
retains the existing model-store containment contract; see
[native configuration](native-config.md). The server TOML is separate from a
model definition; `[llm]`, `[mmproj]`, `[system]` and `[template]` belong in model
definitions. Unknown server tables/keys and wrong TOML types are refused.

## Server TOML and CLI reference

See [server.toml](../examples/server.toml) for a usable example. Omitted runtime
and sampling settings remain omitted, so native/model defaults keep applying.

| Server TOML key | CLI | Environment | Default |
| --- | --- | --- | --- |
| `server.host` | `--host` | `TLLAMA_HOST` | `127.0.0.1` |
| `server.port` | `--port` | `TLLAMA_PORT` | `54800` |
| `server.reload` | `--reload` / `--no-reload` | `TLLAMA_APP_RELOAD` | `false` |
| `server.log_level` | `--log-level` | `TLLAMA_LOG_LEVEL` | `info` |
| `server.origins` | `--origins` | `TLLAMA_ORIGINS` | no additions |
| `storage.models_dir` | `--models-dir` | `TLLAMA_MODELS` | `/var/lib/tllama/models` |
| `engine.executable` | `--runtime-path` | `TLLAMA_RUNTIME_EXECUTABLE` | `/usr/lib/tllama/server/tllama-server` |
| `engine.args` | — | — | `[]` |
| `engine.inherit_llama_args` | — | — | `false` |
| `engine.version_policy` | `--runtime-version-policy` | `TLLAMA_RUNTIME_VERSION_POLICY` | `warn` |
| `engine.backend_priority` | `--backend-priority` | `TLLAMA_BACKEND_PRIORITY` | `CUDA,ROCm,SYCL,Vulkan` |
| `engine.ignore_unsupported_runner` | `--ignore-unsupported-runner` / `--no-ignore-unsupported-runner` | `TLLAMA_IGNORE_UNSUPPORTED_RUNNER` | `false` |
| `lifecycle.keep_alive` | `--keep-alive` | `TLLAMA_KEEP_ALIVE` | `5m` |
| `lifecycle.max_loaded_models` | `--max-loaded-models` | `TLLAMA_MAX_LOADED_MODELS` | `1` |
| `[[lifecycle.device]]` | — | `TLLAMA_DEVICE_LIMITS` (JSON array, replaces whole list) | Empty; nonempty list implies global 0 unless explicitly set |
| `lifecycle.janitor_interval` | `--janitor-interval` | `TLLAMA_JANITOR_INTERVAL` | `10` seconds |
| `cache.metadata_ttl` | `--metadata-cache-ttl` | `TLLAMA_METADATA_CACHE_TTL` | `300` seconds |
| `embedding.allow_unverified_dimensions` | `--allow-unverified-dimensions` / `--no-allow-unverified-dimensions` | `TLLAMA_EMBEDDING_ALLOW_UNVERIFIED_DIMENSIONS` | `false` |
| `telemetry.memory_source` | `--memory-source` | `TLLAMA_MEMORY_SOURCE` | `auto` |
| `telemetry.memory_compare` | `--memory-compare` / `--no-memory-compare` | `TLLAMA_MEMORY_COMPARE` | `false` |
| `runtime.n_ctx` | `--context-length` | `TLLAMA_CONTEXT_LENGTH` | `0` = native fitting or trained context |
| `runtime.parallel` | `--parallel` | `TLLAMA_RUNTIME_PARALLEL` | `1` |
| `runtime.device` | `--device` | `TLLAMA_RUNTIME_DEVICE` | automatic selection |
| `runtime.n_gpu_layers` | `--gpu-layers` | `TLLAMA_RUNTIME_N_GPU_LAYERS` | native fit when automatic |
| `runtime.n_threads` | `--threads` | `TLLAMA_RUNTIME_N_THREADS` | native automatic |
| `runtime.n_threads_batch` | `--threads-batch` | `TLLAMA_RUNTIME_N_THREADS_BATCH` | native automatic |
| `runtime.n_batch` | `--batch-size` | `TLLAMA_RUNTIME_N_BATCH` | `512` |
| `runtime.n_ubatch` | `--ubatch-size` | `TLLAMA_RUNTIME_N_UBATCH` | `512` |
| `runtime.flash_attn` | `--flash-attention` / `--no-flash-attention` | `TLLAMA_RUNTIME_FLASH_ATTN` | `false` |
| `runtime.use_mmap` | `--mmap` / `--no-mmap` | `TLLAMA_RUNTIME_USE_MMAP` | `true` |
| `runtime.use_mlock` | `--mlock` / `--no-mlock` | `TLLAMA_RUNTIME_USE_MLOCK` | `false` |
| `runtime.type_kv` | `--kv-cache-type` | `TLLAMA_KV_CACHE_TYPE` | worker `f16` |
| `runtime.type_k` | `--k-cache-type` | `TLLAMA_K_CACHE_TYPE` | same-layer shorthand |
| `runtime.type_v` | `--v-cache-type` | `TLLAMA_V_CACHE_TYPE` | same-layer shorthand |

TOML uses native booleans, numbers and arrays; environment/CLI use strings,
with comma-separated values for origins, backend priorities and tensor splits.
Global `[runtime]` and `[sampling]` use TLlama's supported vocabulary from
[native-config.md](native-config.md), including typed runtime arrays/maps such as
`runtime.tensor_split` and `runtime.kv_overrides`. Global sampling accepts the
scalar environment vocabulary; `stop` and `logit_bias` remain per-model settings
and are refused in server TOML. Environment complex-value restrictions remain
unchanged. There is no arbitrary native CLI passthrough.

Within one layer, a dedicated port wins over a port inside `host`; a host-only
override retains the lower layer's port. Bracketed IPv6 and the legacy HTTP(S)
listener spelling work; an HTTP(S) spelling does not enable TLS.
Use `-h` or `--help` for a command’s options. Use `TLLAMA_LOG_LEVEL` and `TLLAMA_RUNTIME_FLASH_ATTN` for logging and flash
attention. Unknown nonempty `TLLAMA_*` environment settings stop startup rather
than being ignored. A K/V shorthand overrides both
lower-layer sides, then explicit same-layer sides override the shorthand.
`--print-config` shows those expanded effective sides and their origins.

These switches supply **global defaults**. A model's `[runtime].device`, context,
K/V types and other supported load settings can override them. Request settings
retain their existing precedence. `--device none` selects CPU as the global
default; it does not force every model to use CPU. Backend priority is used
when no explicit device was resolved; see [backend-priority.md](backend-priority.md).

### Parallel generation

For example, configure the daemon default in server TOML:

```toml
[runtime]
parallel = 2
n_ctx = 4096
```

`tllamad --parallel 4` overrides the server default. A model's own
`[runtime].parallel` takes precedence over that default. The native process
allocates context for its slots, with the effective context per slot reported
by `ps`. Independent workers can have different slot counts on the same
device or on different devices. Device residency limits still count workers.

## Logging and reload

Log levels are `critical`, `error`, `warning`, `info`, `debug` and `trace`.
Trace enables Uvicorn trace and TLlama debug logging. Routine outbound HTTP logs
are suppressed below debug; warnings remain visible subject to the selected
log threshold. Native subprocess diagnostics retain the worker's logging policy.

`--reload` is for development. The replacement process rereads the selected
TOML and replays CLI overrides, so it retains listener/storage/device defaults.
Uvicorn's watcher determines which changes trigger a reload; editing TOML alone
is not promised to trigger one. Restart the daemon to apply configuration
changes in normal operation. Loaded models are lost during process reload.
Applications embedding the ASGI `app` directly own their logging configuration;
the daemon's factory configures logging only when explicitly started.
