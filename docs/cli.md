# Client and daemon commands

`tllamad` starts the foreground server. `tllama` is the HTTP client for a local
or remote server; invoking it without a command prints help. It does not start
or import a server, discover an inference runtime, or create a model store.
There are no client `serve` or `start` commands.

```sh
tllamad                         # foreground server; existing TLLAMA_* environment
python -m tllama.daemon          # equivalent from a checkout
tllama --help
tllama run --help               # any client command accepts --help
tllamad repo check --help       # detailed help for a repository operation
python -m tllama --help          # client from a checkout
tllama --version                # installed client version; no network access
tllamad --version               # installed daemon version; no server startup
```

Existing environments need their console scripts regenerated after this change
(for example, reinstall the package or its editable installation). A source
checkout can use the module commands immediately. The daemon accepts server TOML
and CLI settings with `CLI > environment > TOML > defaults`; see
[daemon configuration](daemon.md) for all options and inspection commands.
Repository maintenance is local: use `tllamad repo check [--hashes] [--json]`
on the machine containing the repository. It has no HTTP endpoint and no
corresponding `tllama` client command; see [local integrity checks](daemon.md#local-repository-integrity-check).

The Debian package provides `man tllama` and `man tllamad`. Use `-h` as
a short spelling of `--help`. The client commands are `list` (`ls`), `show`,
`ps`, `version`, `pull`, `rm`, `stop`, `run`, `cp` and `create`.

## Repository format

New repositories use the explicit format-2 layout. Local imports use `create`
and Hugging Face files use `pull`; `rebuildrepo` has been removed. Only repositories still using the old layout require the offline
[one-time converter](../tools/README.md), with
all daemons and writers stopped. See [model repositories](model-repositories.md).

## HTTP client basics

```sh
tllama list                      # alias: ls
tllama list --all                # include standalone projectors and drafts
tllama list --type draft        # main, mmproj, or draft
tllama show MODEL
tllama show MODEL --modelfile     # original TLlama TOML, verbatim
tllama show MODEL --parameters
tllama show MODEL --template
tllama show MODEL --system
tllama show MODEL --license       # GGUF component license identifiers when available
tllama ps
tllama version                   # client + connected server version
tllama --host 192.0.2.10:54800 list --json
```

Client defaults are read from `/etc/tllama/client.toml`, then
`$XDG_CONFIG_HOME/tllama/client.toml` (normally `~/.config/tllama/client.toml`).
Later explicit values override earlier values individually; an omitted setting
inherits its previous value, even within the same table. Missing automatic files
are ignored. Invalid or unreadable files are errors.

`list` reports the total file size required by each definition, including all
GGUF shards, its projector and any configured LoRA adapter. A shared file counts
once within a definition and contributes to each definition that needs it.
This is separate from the running RAM/VRAM accounting shown by `ps`.
`show` lists the complete ordered paths of every GGUF component, including
all shards of a split model, projector or draft. In JSON, the original
`model_definition.artifacts` first-path mapping is preserved;
`artifact_files` adds the array of paths for each role.

The displayed `ID` is the first 12 hexadecimal characters of the API `digest`:

| Definition | Identity |
| --- | --- |
| Single GGUF, no effective TOML changes | Its existing file SHA-256 |
| LLM with projector | SHA-256 combining their content hashes |
| LLM with changed parameters | SHA-256 combining LLM and parameter hashes |
| LLM with projector and changed parameters | SHA-256 combining all three |

The parameter baseline is TLlama's built-in defaults, overlaid by GGUF values.
Only differing TOML settings enter the parameter hash, including sampling,
runtime, system/template, FIM, projector and explicit embedding declaration
settings (the unverified-reduction opt-in enters the parameter hash when true). Keys and values are
serialized canonically; comments, TOML key order and equivalent typed values
do not change the ID. Native float32 settings use their native precision for
comparison with GGUF values. Explicit default values have no effect on ID.
Names, file paths, mtimes, server TOML, environment and request options are
excluded. Aliases with identical content/settings share an ID across hosts.
LoRA references use adapter content hashes instead of paths. A split GGUF's
component hash covers the ordered content hashes of all its shards.

`ps` uses the ID captured for that generation before it loads. Editing files or
TOML can change the current listing ID while an existing generation continues
to report its original ID; polling `ps` never rereads or rehashes files.
Metadata/digest caches rebuild automatically after schema changes. Computing
missing file hashes reads the file once, so the first listing or admission can
take longer. Subsequent calls reuse the validated per-file hashes; composing
the model ID is cheap. An unreadable component leaves the ID unavailable.

`--config PATH` instead reads only that file over built-in defaults, excluding
both automatic files. A missing explicit file is an error. Files are read only
by the CLI; constructing the Python HTTP client does not discover configuration.
Help and `--version` do not read configuration or contact a server.
Client environment settings include `TLLAMA_HOST` for the default address,
`XDG_CONFIG_HOME` (or `APPDATA` on Windows) for user configuration, and
`XDG_STATE_HOME` for local history and saves. `NO_COLOR` disables reasoning
color and `TERM=dumb` disables color and spinner output.

```toml
[client]
host = "http://127.0.0.1:54800"
# timeout = 120 # Optional positive finite HTTP inactivity limit in seconds.

[display]
decimal_units = false
hide_thinking = false
verbose = false

[sessions]
max_file_mib = 256

[images]
max_file_mib = 16
```

See `examples/client.toml`. Unknown sections/settings and wrong value types are
rejected. CLI flags override environment settings, which override file settings.
Client address selection is `--host > TLLAMA_HOST > client.host > 127.0.0.1:54800`.
HTTP and HTTPS URLs, an optional reverse-proxy path prefix, host:port, :port,
and bracketed/bare IPv6 are supported. An omitted port always means 54800;
write an explicit :443 or :80 when a reverse proxy uses that port. Wildcard
listener addresses 0.0.0.0 and :: connect through loopback. The client preserves
the HTTP(S) scheme; the daemon's legacy environment parser does not enable TLS.
Credentials, query strings and fragments in the address are refused.

`--config`, `--host`, `--timeout` and `--json` work before or after the subcommand.
Without an explicit timeout in the file or CLI, list/show/pull/run have no response-read deadline: rebuilding
metadata or waiting for a server-side download lookup may take longer than a
fixed limit. Other commands retain a 30-second HTTP inactivity timeout.
Connection setup remains capped at 10 seconds, including for list/show/pull/run.
`--timeout SECONDS` sets a positive finite inactivity limit explicitly, including
response reads; shorter values also lower the connection deadline. This is not
an overall command duration limit. Proxy and CA environment settings follow
HTTPX; an optional proxy dependency must be installed if that proxy needs it.
There is no automatic retry, server startup or model download. A connection
failure tells the user which server to start or select.

Command results go to stdout; diagnostics and human progress go to stderr. Exit status is 0 for
success/help, 1 for server/connection/protocol failures, 2 for usage/client
configuration errors and 130 for interruption. `--version` is entirely local;
the `version` command contacts the server and fails if it cannot be reached.

`--json` preserves the full server response. `show` text selectors cannot be
combined with `--json`; they write the field verbatim, including any final
newline. `show --modelfile` returns TOML, not an Ollama Modelfile conversion.
`ps` lists the model name and ID on their own line, then inference `SIZE`,
`PLACEMENT`, `DEVICE`, `HOST EXTRA`, context, runner and expiry. `HOST EXTRA`
is the capacity of auxiliary host buffers, for example mapped input weights
or staging buffers. It is separate from allocated memory for inference.
`tllama ps --detailed` adds slot capacity, active and waiting native requests,
host components and available per-device process residency. `tllama ps --json` returns Ollama-compatible sizes, and
`tllama ps --detailed --json` includes the memory and lifecycle diagnostics. Worker expiry
is shown as `forever` when the daemon identifies a model held indefinitely.

Human sizes in list/ps tables and pull/create progress use binary units by
default: B, KiB, MiB, GiB and TiB (powers of 1024). Set
`[display] decimal_units = true` or pass `--decimal-units` for decimal B, kB, MB,
GB and TB (powers of 1000). `--no-decimal-units` overrides a decimal file setting.
Both flags work before or after the subcommand. These are formatting choices;
JSON and API sizes remain unchanged in bytes, and processor percentages use
the original byte values.

Human tables and verbose statistics use the client's numeric locale for decimal
and grouping separators. `list` modification times and `ps` expiry times use the
client's local timezone and locale date/time order, with minute precision and
no timezone suffix. Today's date is omitted; other dates in the current local
year omit the year. `LC_ALL` overrides `LC_NUMERIC`/`LC_TIME`, which override
`LANG`. An unavailable OS locale falls back to C; no extra formatting dependency
is needed. JSON, request numbers and verbatim model/template/parameter text keep
their original machine-readable representation.

`PLACEMENT` is a byte breakdown. Where residency is unknown, the display
shows the known offload and marks VRAM as unknown. Unified memory is marked
`UMA`. Linux DRM telemetry can estimate GTT spill for a single discrete
accelerator when the AMD requested and resident counters agree on the amount
and requested VRAM is within 1% of the inference allocation. `~` marks the
estimate. For a qualified AMD zero-spill observation, intentional GTT
allocations do not prevent a local placement label; they remain visible in
the detailed raw per-device residency. When all accelerator inference bytes
are covered by qualified native device-local allocations (CUDA, HIP or
SYCL/Level Zero on discrete GPUs), placement can also be determined without
DRM counters. `ps --detailed` identifies this allocation-based source;
it is not a measurement of physical residency. The 1% tolerance is only
used for the process-counter method. Intentional AMD GTT allocations do not
block the native allocation-based label even if the worker has opened multiple
DRM adapters, provided the counters on each relevant client show no VRAM
deficit or GTT excess. Conflicting or incomplete observations still prevent a
local label. See [native-memory.md](native-memory.md)
for compatibility sizing and native inventory.

## Cold metadata and waiting

For a human-readable list/show request taking more than two seconds, the client
prints a single waiting notice to stderr, then keeps waiting. JSON output has no
waiting notice. Ctrl+C cancels and drains the client's pending HTTP request.
Connect, response-read, request-write and connection-pool timeouts have distinct
messages. A response timeout does not establish that the server has stopped.

The daemon logs start/completion of actual GGUF metadata reads and model SHA-256
computation, including elapsed time. Cache hits do not produce those messages.
The first listing can trigger this work; startup does not eagerly index models.

The metadata-cache schema is currently 10 (complete scalar metadata; verbose
arrays and tensor inventories are not cached). The separate
digest-cache schema is 2, requiring stable file fingerprints across hashing.
A metadata-only schema refresh does not invalidate a valid content digest.
Existing valid persistent caches survive a daemon restart.

## Pull, remove and unload

```sh
tllama pull org/repository/file.gguf
tllama pull org/repository/file.gguf --json
tllama pull unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
tllama pull org/repository/subdir/file --model-ext .gguf_file
tllama pull org/repository/subdir/file --model-ext ""
tllama rm first-model second-model
tllama rm MODEL --remove-unused-helpers # TLlama-only, respects shared helpers
tllama stop MODEL
```

`--model-ext` appends the supplied extension verbatim to the remote name. Include
its leading dot, or pass an empty string to use the exact name. This option
requires daemon support. TLlama validates the GGUF content and uses its usual
`.gguf` names for stored weights. In direct `/api/pull` calls the optional JSON
field is `model_ext`, with the same semantics.

To download a split GGUF, specify its **first shard**. TLlama downloads the
remaining shards from the same directory and verifies their headers before
registration. The example registers
`unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ3_XXS`, which is the name to
pass to `run`. Progress counts completed bytes across the set. When Hub
metadata gives every shard's size, the combined size is available before
the transfer. Progress also identifies the current shard and count. The
corresponding NDJSON fields are `shard` and `shards`.

`pull` uses the server's Hugging Face reference syntax and credentials;
it is not an Ollama registry download. Human progress goes to stderr, followed
by a success line on stdout with the registered TLlama model name. `--json`
emits each progress object as one NDJSON line on stdout; the TLlama success
event includes the registered `model` and the local `path`. HTTP errors,
in-stream errors, invalid progress and a stream
ending without success all fail the command. Ctrl+C closes the client stream;
the server's existing downloader thread is not guaranteed to stop immediately.
The client completes cleanup of the HTTP decoding chain before returning,
including success, malformed progress and early termination.

On an interactive stderr terminal, `pull` reuses the run spinner and updates
one line while waiting or downloading. Known positive totals also show a
progress bar when the terminal is wide enough. Each phase leaves only its
last progress line in the terminal history. Unknown totals keep the spinner.
Success, failure and Ctrl+C clear and join the indicator before returning.
Redirected stderr, `TERM=dumb` and terminals without spinner character support
retain the readable line output without terminal control sequences. `--json`
keeps progress events on stdout and is quiet on stderr.

`rm` deletes definitions on the selected server and reclaims their unused managed
groups/cache. Other definitions and live reservations protect shared/busy groups.
Cleanup warnings and deferrals go to stderr, including with `--json`; successful
definition removal retains exit status zero.
It also accepts Ollama's successful empty DELETE response. In that case the
client warns once per command on stderr that the server is probably Ollama;
it still exits successfully and `--json` prints a normalized
`{"status":"success"}` response for each removed model. This is a response
compatibility rule, not definitive server detection. HTTP errors and nonempty
invalid or unconfirmed responses remain errors.
All supplied names are attempted even if one fails; any failure makes the exit
status 1. `--json` emits one record per name, with `model` and either the original
`response` object or an `error`. Errors also go to stderr. No operation is
retried automatically, so a lost response is reported without guessing whether
the server completed the deletion.

`stop` sends an empty non-streaming `/api/generate` request with keep_alive=0.
This unload path runs before generation-mode admission, so it also handles
embedding/Decision workers and an already-unloaded name without inference.
Success means the unload was requested; active leases drain according to the
existing lifecycle before the worker exits. It does not forcibly interrupt
other clients' inference. `stop --json` returns the unload response.

The client layer uses async HTTPX operations shared with the REPL. Server
configuration is covered in [daemon configuration](daemon.md).

The Python client layer now provides `TLlamaClient.chat(model, messages, ...)`
as an async iterator over original `/api/chat` events. It preserves content,
thinking, tool calls and terminal statistics for a caller to render/store.
Optional `options`, `think`, `format` and `keep_alive` controls are omitted when
unspecified, preserving server/model defaults; explicit false and zero values
are sent unchanged. There is no automatic retry or model download.
Use `contextlib.aclosing` when consuming a stream that may end early. Completion
requires a boolean `done: true` event; EOF alone is an error. The shared HTTP
reader closes before returning on completion, errors and cancellation. Chat
reads have no default inactivity deadline during model loading or generation;
an explicit client timeout still applies, and connection setup stays bounded.
This is the transport shared by run and the REPL.

## Run a model

```sh
tllama run MODEL 'Explain this code.'
cat source.py | tllama run MODEL 'Review the code above.'
tllama run MODEL 'Return JSON.' --format json --option temperature=0
cat decision.json | tllama run DECISION_MODEL
```

`run` checks `/api/show` capabilities first. Completion models use streamed
`/api/chat`; embedding models use `/api/embed` and print a JSON result. Decision
models use `/v1/systemone`: input must be a JSON object with exactly `state` and
`questions`, and the result is JSON. The model name comes from the command.
No model is automatically downloaded. Server/model defaults remain in effect
unless a control is supplied.

Prompt arguments are joined with spaces. When stdin is redirected, all of its
text is read as one input and prepended to an argument prompt with two newlines.
Whitespace and slash-prefixed text are otherwise preserved. An explicit empty
prompt is still a request; stdin EOF does not open an interactive terminal.

`--option KEY=VALUE` can be repeated (last value for a key wins). VALUE uses
JSON syntax: numbers such as `32768` or `0.7`, booleans `true`/`false`, quoted
strings, arrays or objects as supported by the option. This is the individual
value, not a complete JSON request body. Preserve JSON quotes when the shell
would remove them; for example, `--option 'stop=["END"]'` passes an array.
Supported keys, types and load/request scope are listed in
[Ollama options](ollama-options.md).

`--system`
sets a session system message, `--think` accepts true/false or a supported level,
`--format` accepts json or a JSON schema object, and `--keep-alive` selects a
server residence duration. The server validates parameter names and supported
values. Inappropriate controls for embedding/Decision modes fail explicitly.
See [thinking, effort and token budgets](thinking-controls.md#use-thinking-controls)
for CLI, interactive, Ollama API and OpenAI API examples.
`[display] hide_thinking = true` hides reasoning by default for completion
models. `--hide-thinking` and `--show-thinking` override that preference for a
run; it has no effect on embedding/Decision modes. It changes display only,
not the request's thinking control, conversation messages or JSON events.
Reasoning normally goes to stderr,
answer text to stdout. Thinking is grouped under `Thinking:` and followed by
an `Answer:` separator before answer text starts. These labels go to stderr,
so redirected stdout still contains only the answer. Reasoning uses the
terminal's gray/bright-black color; `NO_COLOR`, non-TTY stderr and `TERM=dumb`
disable color while retaining labels. Terminal color is restored on normal
completion, errors and cancellation. Hidden thinking has no labels or styles;
the original reasoning text remains in conversation messages. Tool calls are
reported on stderr, never executed.
`--json` emits original chat events as NDJSON, including reasoning and stats;
embedding/Decision output is already JSON. Errors may follow partial streamed
output and make the exit status nonzero; requests are never automatically retried.
Ctrl+C closes the request and exits with status 130 in one-shot mode.

### Attach images

```sh
tllama run VISION_MODEL 'Describe this picture.' --image photo.png
tllama run VISION_MODEL 'Compare these pictures.' --image first.jpg --image second.png
printf 'Read the text in this picture.' | tllama run VISION_MODEL --image scan.png
tllama run VISION_MODEL --image 'photo with spaces.jpg'
```

`--image FILE` is repeatable and preserves attachment order. Files are read on
the client machine, including when `--host` points to a remote server. Their
base64 contents are sent in the next user message's `images` array; paths are
never sent as attachments or copied into the server's model repository. Text
and stdin handling otherwise stay the same. Supply an explicit empty prompt
(`''`) for a one-shot image-only request. With terminal stdin and no prompt,
images are queued for the first REPL input instead.

This interface requires a completion model advertising `vision` in `/api/show`,
normally a model configured with its projector. Text-only, embedding and
Decision models are refused before preload/inference. File type is checked
from its bytes rather than its extension, using the existing server validator;
the native worker still decides whether it can decode the image. Missing,
unreadable, empty and non-regular files are refused. Each file is limited to
16 MiB before base64 encoding by default; set `[images] max_file_mib` to a
positive integer in the client TOML to change it. The same limit validates
each image in a saved conversation during save/load. This is a client-side
size limit; server/model input and decoder limits still apply.
Images are read when attached, so later edits
or removal of the original file do not change the queued attachment.

In the REPL:

```text
/image "photo with spaces.jpg"
/image second.png
/images
/unimage 2
Describe the remaining picture.
What colour is the object?
```

`/image FILE` queues one image; quote paths containing spaces. `/images` lists
queued paths with 1-based indices. `/unimage INDEX` removes one queued image;
`/unimage all` removes all queued images. These commands never send a request
and their messages stay on stderr. Pressing Enter alone with queued images
sends an image-only prompt. `/clear` and `/set system` clear both conversation
messages and queued attachments.

After a completed response, queued images become part of that user turn and
the queue is emptied. Follow-up prompts retain those images in conversation
history without attaching them to every new user message. Failed/cancelled
turns do not enter the conversation and retain their queue for an explicit
retry or removal. There is no automatic retry.

`/save` embeds images from completed turns in the saved conversation, so
`/load` works without the original files. It does not save unsent attachments;
a successful `/load` clears the current queue. The session file limit defaults
to 256 MiB and applies to the complete JSON save, including base64 expansion
and all messages. Set `[sessions] max_file_mib` in the client TOML to a positive
integer to change the limit for both saving and loading. The independent
per-image limit defaults to 16 MiB before encoding (`[images] max_file_mib`);
a 16 MiB image takes about 21.3 MiB in base64.
An oversized save fails without replacing an existing file; text-only saves
remain readable. Old clients cannot load saves containing image messages.
Input history records typed text and commands, not encoded image bytes.

## Interactive run

### Choose the context before loading

```sh
tllama run MODEL --option num_ctx=32768
```

The context override is sent in the initial preload, before the first REPL
prompt, and retained in subsequent requests. TLlama therefore loads the model
with the requested context from the start. There is no preliminary load using
the model/server default just to change context after entering the REPL.
Other supported load-time options, such as `num_batch`, use the same path;
sampling options such as `temperature` are also retained for requests.
No model definition or global server setting is rewritten.

This avoids the extra reload that can follow changing `/set parameter num_ctx`
after an interactive client has already preloaded with different settings.
The reviewed Ollama CLI provides that REPL command, but no equivalent generic
`run --option` switch. Ollama also supports model defaults and HTTP options;
the distinction here is configuring this particular CLI run before its preload.

An existing resident model with incompatible settings may still require a new
generation, and expiry, unloading or zero keep-alive can require later loads.
This shortcut avoids the default-then-custom-context sequence; it is not a
promise that every session will perform exactly one physical load.

### Configure parallel inference

```sh
tllama run MODEL --option num_parallel=2 --option num_ctx=4096
tllama ps --detailed
```

This loads two slots, each with a requested context of 4096. One-shot
`run` requests can supply the same options. An explicit slot change drains
the previous worker before replacement. Other clients can use the configured
resident slots without supplying the option. The slot count is a TLlama Ollama
API extension and can also be supplied as `options.num_parallel`. For native
OpenAI chat requests, set the count in server/model configuration or preload
the model first through the Ollama-compatible API.

See [parallel slots and context](native-config.md#parallel-slots-and-context)
for configuration precedence and memory implications.

### Preparation and terminal input

`tllama run MODEL` opens a prompt_toolkit REPL when stdin is a terminal and
no prompt arguments were supplied. Before the first prompt it prepares the
model through an empty, non-streaming generate request. Runtime options and
keep-alive are forwarded without overriding server defaults. A zero effective
keep-alive retains the existing server unload semantics: the client reports
that preload was not retained, and the real request loads the model later.
One-shot/stdin calls do not add this preliminary request.

On a terminal, preparation displays `Loading model…` with the spinner
`⣷⣯⣟⡿⢿⣻⣽⣾` (100 ms per frame). Each inference request displays
`Waiting for response…` until visible text/tool calls arrive, or the request
completes. With hidden thinking it continues through hidden reasoning. This
general wait label does not claim to identify queueing, loading or prefill.
The spinner clears and its task finishes on success, failure and cancellation.
It writes only to stderr and is disabled for JSON, redirected stderr, dumb
terminals and encodings that cannot display the selected frames.

Enter sends a prompt; Alt+Enter inserts a
newline. Bracketed paste preserves multiline text as one input. Tab completes
slash commands; Up/Down recall input, including earlier sessions by default.
Input history is stored under `$XDG_STATE_HOME/tllama/history/` (normally
`~/.local/state/tllama/history/`), separately hashed by normalized server URL
and model name. Scope directories are private (`0700`), files use `0600`.
Inputs can contain sensitive text. Set `[history] enabled = false` in the
client config or use `run --no-history` to keep input history in memory only.
Use `run --history` to override a disabled client preference.
`run --clear-history` removes saved inputs for the selected server/model before
opening the REPL; combine with `--no-history` to clear without retaining new
inputs. Input history does not restore conversation messages or runtime settings.
Failure to initialize history falls back to memory with a warning.
Prompts and REPL control
messages go to stderr, including when `--json` is selected.

- `/help` or `/?`: list commands and key bindings.
- `/bye` or `/exit`: end the session. Ctrl+D also exits at an empty prompt.
- `/clear`: forget conversation messages and queued images, retaining session settings and input
  history. This does not unload the model or clear the server's KV cache.
- `/save NAME`: explicitly save completed conversation messages, system prompt,
  request controls and verbose/thinking display settings. Replaces that save.
- `/load NAME`: validate a save and replace the current conversation/settings;
  no prompts are replayed and no server request is made. The next prompt uses
  restored controls and may reload the worker if load settings differ.
- `/sessions`: list saves for this normalized server URL and model.
- `/forget NAME`: remove a save; the active conversation is retained.
- `/image FILE`, `/images`, `/unimage INDEX|all`: manage images for the next
  prompt; see [Attach images](#attach-images).
- `/show model`: fetch model information from the server.
- `/show parameters`: display explicit session request controls, not merged
  model/server defaults. `/show system` shows the session system override, or
  null when the model/server supplies it.
- `/set parameter NAME JSON`: update a request option for future turns.
- `/set verbose` and `/set quiet`: enable or disable request timing statistics.
- `/set system TEXT`: replace the session system prompt and forget prior turns.
- `/set think VALUE`, `/set format json|SCHEMA|off`, `/set keep_alive VALUE`:
  update the corresponding session controls. Format off removes the override.

Settings remain in the session and never rewrite a model definition. The server
validates parameter names/values on the next request. Embedding models accept
their supported runner options; Decision models accept no generation controls.
Embedding/Decision REPL inputs are independent requests, not conversation turns.
Use `//text` to send a prompt beginning with `/text`. Other ordinary prompt text
is passed literally, without shell parsing. Named saves live under
`$XDG_STATE_HOME/tllama/sessions/` (normally `~/.local/state/tllama/sessions/`),
separate from input history. Names are 1..64 ASCII letters/digits/dots/underscores/
hyphens, starting with a letter/digit. Files are versioned JSON, limited to
256 MiB by default (`[sessions] max_file_mib`), written atomically with mode
`0600` in a private `0700` scope directory. The limit is a local client preference
and is not restored from the saved conversation. Set it in
`~/.config/tllama/client.toml` (or the file chosen by `--config`), for example:

```toml
[sessions]
max_file_mib = 512

[images]
max_file_mib = 32
```

The configured limit applies equally to save and load, including text, metadata
and encoded image contents. Exceeding it does not overwrite an existing save
or change the active session during load. Smaller old saves need no conversion.
The separate image limit applies to each decoded image and is also a local
preference, never restored from a save. Loading a conversation saved with a
higher image limit requires raising the local image limit accordingly.
They contain plaintext conversation data and are written only by `/save`;
there is no automatic conversation save/restore. Server, model and capability
mode must match before a save can be loaded. Invalid files leave the active
session unchanged. REPL commands do not import files into the model repository.

Ctrl+C while editing discards current input. During inference it cancels and
closes the active HTTP request, waits for client cleanup and returns to the
prompt. Server disconnect handling remains responsible for stopping native
work; the client cannot promise immediate GPU cancellation. Only completed
chat turns enter conversation history. Errors and cancelled partial replies
are displayed but are not reused as context. There is no automatic retry.

## Terminal notifications

The client can emit BEL (`\a`) on stderr after selected events. Notifications
are disabled by default and only emitted if stderr is a terminal; stdout/JSON
is never modified. The terminal decides whether BEL is audible, visual or
ignored. Configure these independent notification preferences in client.toml:

```toml
[notifications]
bell = true
bell_events = ["model_ready", "response_finished"]
```

`--bell` and `--no-bell` override the enabled preference and work before or
after the subcommand. The default event list contains `model_ready` (successful
retained REPL preload) and `response_finished` (completed generation, embedding
or Decision response, after output/statistics). Readiness does not imply a
cold load; `keep_alive=0` does not emit it. One-shot calls have no separate
preload and emit only response completion. Optional events are `pull_finished`,
`create_finished` and `error`. Invalid or duplicate event names are config
errors; an empty list disables all notifications. Errors notify once at their
handling boundary. Ctrl+C cancellation does not emit completion or error.

## Verbose timing and usage

`[display] verbose = true` enables request statistics by default in `run`,
including the REPL. `--verbose` (or `-v`) and `--no-verbose` override this for
one run. The REPL's `/set verbose` and `/set quiet` change the current session
without writing to the client file. Statistics also work for embedding and
Decision modes; other commands do not acquire extra output from this setting.

`tllama run MODEL --verbose` (or `-v`) prints statistics to stderr after each
completed request. `/set verbose` and `/set quiet` toggle this locally in every
REPL mode; they do not send model options or change stored definitions.

Client total time covers the request from submission through completion.
First-text time is measured at the first nonempty content or thinking chunk,
including hidden thinking; empty stream events do not count. Initial REPL
preload request time is reported separately before the first prompt when
verbose was enabled at startup. One-shot requests have no separate preload.

Where supplied, the summary shows server total/preparation time, evaluated and
cached prompt tokens, generated tokens, prompt/generation durations and tok/s,
and the stop reason. Server preparation is the reported load/admission span;
it is not necessarily time spent reading weights. Rates use the matching
evaluated/generated counts and measured durations, never cached token counts
or total wall time. Missing measurements are omitted. Measured zero counts or
durations remain zero; a zero duration has no calculated rate.

When the reply includes the existing `tllama.speculative` counters, verbose
output also shows `Drafted` and `Draft accepted` token counts. `Draft acceptance`
is accepted/drafted as a percentage with two decimal places, only when both
counts are valid and drafted is positive. Measured zeros remain visible;
unknown counts and an undefined ratio are omitted. Counts and percentages use
the client's numeric locale. A reply without this extension, including an
ordinary Ollama response, adds no draft rows. Invalid optional values are
ignored; contradictory accepted > drafted counts suppress the draft summary.
The percentage is computed from those counters, not a standalone ratio field.

These are terminal request measurements, shared by MTP and external DFlash
when the backend supplies counters. They are not worker totals or evidence of
speedup. Accepted draft tokens are already included in generated output; they
are never added again to `Generated` or generation tok/s. OpenAI prediction
token fields describe a different feature and are not a substitute.

Embedding/Decision results keep their JSON stdout and display only available
statistics. Decision input/output usage is not presented as generation speed.
JSON chat output also stays unchanged: explicit verbose output goes to stderr,
and reasoning styles/spinner frames are never inserted into protocol events.
Incomplete, failed or cancelled replies have no completed-request summary.

## Copy model definitions

Use `--mmproj NAME` or `--draft NAME` to attach or replace a registered
projector or draft helper on the copied definition.

`tllama cp SOURCE DESTINATION` uses `POST /api/copy` with source/destination
names from the model list. It copies TOML text, preserving comments and shared
repository weight/projector references. No worker loads and no weights are
copied or downloaded. The new definition is independent of its source.
An existing destination returns HTTP 409; `--force` explicitly replaces it.
Source and destination cannot name the same definition. JSON output reports
the original success object. Definition publication is atomic, including
concurrent creates without force. Forced changes become visible through the
existing definition fingerprint/reload mechanism; current leases retain their
already acquired generation. A lost response is reported without an automatic
retry or a claim that the operation did not complete.

Large GGUF uploads use `HEAD /api/blobs/sha256:HEX` and binary
`POST /api/blobs/sha256:HEX` with `Content-Type: application/octet-stream`.
POST streams bytes to a temporary file, verifies the SHA-256 and basic GGUF
header, then publishes an immutable staging entry. Wrong hashes, incomplete
and interrupted bodies leave no published entry or temporary file. Identical
uploads are idempotent and never replace an existing inode. Uploading alone
does not register a model; create will publish complete groups into data and
a definition only after its validation succeeds. Completed staging entries
are retained for reuse if a subsequent create fails; garbage collection is
an explicit offline operation described below. This binary API does not accept multipart/form-data.
For an Ollama Python SDK upload returning HTTP 415, see the
[client-side Content-Type workaround](model-management-compatibility.md#upload-gguf-blobs-with-the-ollama-python-sdk).

After successful create, redundant staging links and their caches are removed
once the same bytes are verified in a complete published data group. This also
handles old aliases whose data files have moved to another inode/filesystem.
Active upload reservations defer alias cleanup. A cleanup failure is a warning
after successful create and leaves the alias available for a later retry.
HEAD and create can reuse individual files from published groups, including
continuation shards, without retaining upload aliases or transferring them again.
Existing locally measured digest caches avoid rereading weights; missing caches
are rebuilt from actual bytes (a cold shard inventory can require a full read).
There is no additional persistent blob index or repository-format change.
Warm published blob checks reuse current header/digest caches without rewriting
them. Create uses the complete ordered digest list to verify the exact published
group once, records any additional original names, and retains final definition
validation. New uploads/imports still inspect source headers; missing or unusable
published header caches fall back to actual GGUF reads. No verification result
is retained as authority for a subsequent HTTP request.

To discard abandoned uploads, stop **all daemons using this repository** and run
the local command on the repository host as its owning user:

```sh
tllamad repo prune-uploads          # read-only preview; normal server configuration
tllamad repo prune-uploads --apply  # fresh inventory, then unlink
```

`--models-dir PATH` is optional and overrides the configured root. `--json`
returns the local report. This deliberately discards complete pending uploads
and interrupted `.upload-*` temporary files, plus their associated caches;
it never removes `data/` weights or TOML definitions. A pending create may need
to upload again. There is no automatic expiration. Unknown files, directories,
symlinks or invalid protection records prevent deletion. Active or retained
reservations also refuse preview/apply. New daemons hold an empty lifetime
reservation even while idle; stop older daemons explicitly because they do not
publish this marker. Repository locking prevents a new daemon or cooperating
writer entering during apply. Ctrl+C reports partial progress, and retry starts
from a new inventory. This command has no HTTP endpoint or client equivalent.

## Create and import models

Use `--file PATH` (or `-f PATH`) to select the client-side TOML definition.

```sh
tllama create MODEL -f model.toml
tllama create MODEL -f model.toml --force
tllama create MODEL -f model.toml --json
tllama create MODEL -f model.toml --parameter num_ctx=32768
tllama create CUSTOM --from MODEL --parameter temperature=0.3 --parameter 'type_kv="q8_0"'
```

Choose either `--file` or `--from MODEL` (an existing daemon model). Repeat
`--parameter KEY=VALUE` (alias `--option`) to persist explicit settings. Values
use JSON syntax, as with `run --option`, but create writes the resulting
settings into the new model TOML. Both native names and Ollama aliases are
accepted; [mapping and precedence](model-management-compatibility.md#create-parameter-translation).
`--from` shares the existing weights without any client file upload.

The file is **TLlama TOML**, read on the client. For a definition that refers to
existing server repository files, create only writes the TOML:

```toml
[llm]
model = "data/<group-sha256>/weights.gguf" # use the actual managed path
```

`from` instead uploads a client-side GGUF into the server's shared `data` storage.
Relative `from` paths are relative to the client's current working directory,
even when the TOML file is elsewhere. Absolute paths and `~` refer to the client
machine. An optional projector is imported the same way:

```toml
[llm]
from = "weights/model.gguf"

[mmproj]
from = "weights/projector.gguf"
```

Use exactly one of model/from in each section. Client files remain untouched.
The server never interprets from as permission to read its own filesystem.
Each source is validated, hashed and uploaded as a bounded stream; already
uploaded digests are reused after HEAD. Verified blobs stage in `.tllama/uploads/`
so publication can use hard links without a second multi-gigabyte copy. Imported
groups use `data/<group-sha256>/weights.gguf`; from becomes that physical model
path in the stored TOML, preserving comments. Projectors have independent groups.

For a split GGUF, from must name the first shard. The client automatically
includes the complete sibling set described by split.count/split.no. Both sides
verify shard positions/counts. The server publishes canonical
`weights-00001-of-NNNNN.gguf` names together so native discovery works. Missing,
mismatched or continuation-only imports fail explicitly. Each group is limited
to 2048 shards. Structural checks do not prove native backend/device support.
Verified digests and inspected headers warm final-path caches. Cache versions
are unchanged; changed staged bytes cannot be published under their old digest.

Before hashing/uploading, create preflights the name, TOML and references to
existing server files. It reserves no name: final publication still checks
conflicts atomically. Existing definitions require --force; that flag never
replaces weight bytes. A new TOML becomes visible only after all imports and
references validate. Completed blobs/imported weights can remain for reuse
after a late conflict/failure; they are not deleted behind other definitions.
There is no automatic retry, model load, conversion or quantization.

The native TLlama `POST /api/create` JSON contract is model, definition (TOML
text), optional force, parameters and uploads. uploads maps llm/mmproj/draft to ordered arrays
of `{ "digest": "sha256:HEX", "filename": "original.gguf" }`, exactly for
sections containing from. Upload every referenced digest through the blob API
first. With no from, omit uploads. Success is `{ "status": "success", "model":
"NAME" }`. A dry_run request without uploads performs the definition/name/ref
preflight and returns status ready; it does not inspect pending local sources
or publish anything. The definition limit is 2 MiB of UTF-8 text.

The daemon also accepts the documented subset of Ollama structured create.
Modelfile text and unsupported fields fail explicitly. Save/load of
REPL conversations remains separate work.
See [model-management-compatibility.md](model-management-compatibility.md) for
payload examples, source conventions and errors with other clients/daemons.
