# API compatibility

TLlama implements the following public routes using private native workers.
This table describes the current application, not every endpoint provided by
Ollama, OpenAI or the native server. The default listener is
`http://127.0.0.1:54800`; OpenAI-compatible clients use its `/v1` base URL.

## Route inventory

| Method | Path | Contract |
| --- | --- | --- |
| GET, HEAD | `/` | TLlama identity text on GET; body-free HEAD reachability |
| GET | `/health` | Frontend health; not a loaded-model/kernel qualification |
| GET, HEAD | `/api/version` | Installed TLlama Python distribution version, or `0.0.0-dev` without metadata |
| GET, HEAD | `/api/tags` | Registered model definitions and offline GGUF details |
| POST | `/api/show` | Model details, ordered artifact files, original TOML, capabilities, licenses, configured context, optional verbose GGUF metadata and tensor inventory, resident voice names |
| GET | `/api/ps` | Owned worker generations and memory provenance |
| POST | `/api/generate` | Raw/rendered text, configured inline images or supported nonempty FIM suffix, full or streamed |
| POST | `/api/chat` | Chat, thinking, modern tools and configured inline images, full or streamed |
| POST | `/api/embed` | Modern pooled embeddings, batch/load controls and supported inline-image extension |
| POST | `/api/embeddings` | Legacy single text embedding with native legacy normalization |
| POST | `/api/pull` | Hugging Face GGUF download, metadata/digest preparation and definition registration |
| POST | `/api/copy` | Copy a definition while sharing weight files |
| DELETE | `/api/delete` | Retire workers, delete a definition and reclaim its unused managed groups |
| HEAD, POST | `/api/blobs/{digest}` | Immutable SHA-256-checked GGUF upload staging |
| POST | `/api/create` | TLlama TOML and uploaded-file import; structured local creation with persistent parameters |
| GET | `/v1/models` | Registered models in OpenAI list shape |
| GET | `/v1/models/{model}` | Single registered model, including repository-qualified IDs; 404 for missing models or helpers |
| POST | `/v1/completions` | Single literal text prompt or FIM, JSON or SSE |
| POST | `/v1/responses` | Stateless text, inline images/audio, reasoning, structured output and caller-executed function tools, JSON or typed SSE |
| POST | `/v1/messages` | Stateless Anthropic text, inline images, local thinking and custom tools, JSON or SSE |
| POST | `/v1/messages/count_tokens` | Count the prepared native chat input without generating output |
| POST | `/v1/chat/completions` | Chat, reasoning, modern tools and inline images/audio, full or streamed |
| POST | `/v1/embeddings` | Pooled vectors, exact local token input, float/base64 and supported media extension |
| POST | `/v1/audio/transcriptions` | WAV file transcription to JSON `text`, plain text or typed SSE |
| POST | `/v1/audio/speech` | Text synthesis to a complete or streamed WAV/PCM16 response |
| POST | `/v1/systemone` | Text Decision; outside OpenAI, also exposed by current Ollama |

`/v1/responses` accepts a string or a complete caller-owned history in
`input`, optional `instructions`, inline images with default detail and inline WAV audio,
`temperature`, `top_p`, `max_output_tokens`, `reasoning.effort`, `think` and
`text.format` (text, json_object or json_schema). Its output contains typed
message and local reasoning items; replay completed output items in the next
request. Use `store=false` (also the TLlama default). No response retrieval,
server-side conversation, hosted tools, encrypted reasoning or background
execution is provided. Usage is reported when
available; unavailable cached/reasoning token breakdowns are null.

`truncation` defaults to `disabled` (also when null): oversized input is
rejected rather than silently shortened. With `auto`, the oldest complete
user turns, including their tool exchanges, are removed as needed. System
and developer instructions and the latest turn are retained. The check uses
the admitted worker's effective per-slot context, including native media
token counts for images and audio. If the remaining input cannot leave room for
generation, the request fails with HTTP 400. This does not enable context
shifting during generation; TLlama does not persist the shortened history.

The Ollama-compatible Responses extension `think` accepts a boolean,
a string (such as `"low"` or `"high"`), or null. An explicit nonempty
value, including false, takes precedence over `reasoning.effort`; a
conflict is logged. Omission, null and empty strings fall back to
`reasoning.effort`, or to the model's existing default if neither
is set. All values use TLlama's existing model-specific thinking
resolution; not all models support every effort or disabling thinking.
See [Thinking controls](thinking-controls.md).

Function tools use the flat Responses declaration (`type=function`, `name`,
`parameters`, optional `description` and `strict`). The caller runs each
returned `function_call` and includes its matching `function_call_output`
with the same `call_id` alongside the original output items in the next
request. The output is a string or a list of input_text parts. Tool choice
supports auto, none, required and a named function, with parallel tool calls
subject to the model/runtime. TLlama does not execute tools itself.

With `stream=true`, SSE uses typed events beginning with
`response.created` and `response.in_progress`.
Text and reasoning deltas belong to their output items; callers can consume
text as it arrives. Function call names and arguments are emitted only after
the native stream validates its terminal result (not as speculative fragments).
The terminal event is `response.completed`, `response.incomplete` (token
limit), or `response.failed`; there is no Chat Completions `[DONE]` sentinel.
Incomplete and failed output must not be replayed as completed tool calls.
Disconnects cancel the native request and release its slot. No response
storage or replay from a server-side ID is implied.

The Anthropic-compatible `/v1/messages` accepts caller-owned user/assistant
messages, string or text blocks, base64 images in user content, a top-level
system prompt, `max_tokens`, temperature, top_p, top_k, stop_sequences,
`thinking` (disabled, adaptive, enabled with a budget) and
`output_config.effort`. Thinking and effort are model-dependent and use the
same controls as other TLlama APIs. Explicit enabled budgets are forwarded
to the native reasoning budget (a local cap). The returned thinking is raw
local text with an empty signature; only unsigned local thinking can be
replayed. Claude signatures, redacted reasoning, assistant prefill,
documents, URL/file images, cache-control contracts and hosted services are
not implemented.

Usage separates known native cached input tokens from other input tokens;
unknown counts are null, not fabricated. Native chat does not distinguish an
EOS from a matching stop sequence in its finish_reason; both are reported
as end_turn with stop_sequence=null. HTTP errors on the Messages routes
use Anthropic's type=error envelope rather than the OpenAI envelope.

Caller-executed custom tools use `name`, `input_schema` and optional
`description` and `strict`. Tool choice auto, any, none, and named tool
maps to the native chat tool controls, including disable_parallel_tool_use.
Tool results must match the IDs returned in the assistant's tool_use blocks
and precede other user content. String and text-block results are supported;
is_error=true adds an explicit error prefix to the tool result text because
native chat has no separate error bit. Incomplete native tool arguments at
the output token limit are not exposed as executable calls.

Messages SSE uses named message_start, content_block_start/delta/stop,
message_delta and message_stop events. Thinking and text can arrive in
successive blocks, each closed before starting the next. Tool use is emitted
only after native validation of the terminal call data. Initial input/cache
counts are null until native usage is available; final message_delta carries
the real counts. No signed thinking is generated. A native failure emits an
error event rather than message_stop; a disconnect cancels the native
request and releases the worker lease.

`/v1/messages/count_tokens` accepts the supported Messages input
(`model`, `messages`, `system`, `tools`, `tool_choice`, `thinking`,
`output_config.effort`) without generation-only controls. It leases the
same registered model with its effective chat template, system defaults,
tools and projector, then calls the native chat input-token endpoint.
It returns the native full input count including multimodal tokens, not a
character estimate or the uncached portion. The request can load a model but
does not generate text. Runtimes without that counting endpoint fail with
HTTP 501; no incomplete text-only estimate is substituted.

`/v1/completions` accepts one string prompt, without chat rendering or
reasoning extraction. A non-null `suffix` uses the same validated FIM recipe
as Ollama generate. Sampling uses `temperature`, `top_p`, `max_tokens`,
`stop`, `seed`, `frequency_penalty` and `presence_penalty` with existing
model/server defaults. Both JSON and SSE are supported, including
`stream_options.include_usage`. Multiple prompts, token arrays, multiple
choices, echo and logprobs are unsupported (HTTP 400).
Framework `/docs`, `/redoc`, `/openapi.json` and `/docs/oauth2-redirect` are
disabled. A private worker's `/completion`, `/infill`,
`/props` or `/tllama/memory` is not automatically a public TLlama route.

Repository maintenance is local through `tllamad repo check`; there is no public
`/api/repo/*` route or `tllama repo` HTTP client command. Additions to the public
HTTP API require prior agreement with the maintainer.

For generation models, `/api/show` adds offline `renderer`, `parser`,
`template_source` and qualified optional `thinking` metadata. It does not
load/probe workers. These describe default chat configuration, not an active
request; unknown templates stay empty rather than using a synthetic placeholder.
See [show-diagnostics.md](show-diagnostics.md) for provenance and omissions.

For `/api/show`, the default `model_info` and `projector_info` expose scalar
GGUF metadata. `{"model":"MODEL","verbose":true}` also returns the GGUF
arrays (including tokenizer vocabulary) and `tensors` for the primary
artifact across all its shards in order. Each tensor has `name`, `type`,
and `shape` in GGUF dimension order. A standalone helper reports its own
tensors; an attached projector has a separate `projector_info` object.
Verbose data is not persisted in the metadata cache; an unreadable tensor
inventory is omitted rather than returned partially. The optional `licenses`
array lists distinct nonempty GGUF `general.license` identifiers from
registered components, in main/projector/draft order; the legacy `license`
string joins them with newlines. TLlama does not fetch or invent license text. Nonfinite numeric
values are represented by null, and nested arrays that gguf-py cannot
represent faithfully are omitted. No model is loaded for this inspection.

The optional `serving_context_length` is the positive configured `n_ctx`
per request/slot, using model TOML over server defaults. This is not the
trained maximum or measured context of a worker with request overrides.
Automatic context (`0`) and standalone helpers omit it.

The optional `voices` array comes from native `/props` of a matching,
ready worker, if the native audio pipeline exposes predefined voice names.
Show does not start a worker, query its live endpoints, keep it alive, or
infer a list from a default voice. An unloaded model or unknown voice
inventory omits the field. Generic offline voice discovery would require
an additional native metadata contract; native architectures differ in how
they determine available names.

## File transcription

```bash
curl -sS http://127.0.0.1:54800/v1/audio/transcriptions \
  -F 'model=MODEL' -F 'file=@recording.wav'
```

Register a main GGUF and its matching audio projector in the usual model
TOML. TLlama checks the loaded worker for audio input. The multipart request
accepts optional `language`, `prompt` (transcription context or instruction),
`temperature` (0–1) and the TLlama extension `max_tokens` (positive integer,
limits generated tokens). Omitted sampling fields preserve native/model
defaults. Prompt interpretation depends on the loaded model's ASR template.
Use `response_format=json` (default, `{"text":"…"}`) or `response_format=text`
(plain UTF-8 text); TLlama obtains the same native JSON transcription in both
cases when `stream=false` (default). With `stream=true`, both response
formats select an SSE response containing `transcript.text.delta` events
with a `delta` string and one terminal `transcript.text.done` event
containing the complete `text` and native token usage when provided:

```bash
curl -N -sS http://127.0.0.1:54800/v1/audio/transcriptions \
  -F 'model=MODEL' -F 'file=@recording.wav' -F 'stream=true'
```

A successful stream ends with the typed done event, not a generic
`[DONE]` marker. Native errors or an incomplete stream are reported as
an SSE error object after headers; clients must not treat a partial
transcript as complete. Disconnect cancels the request and releases the
worker slot. Streaming concerns the output; the entire WAV input is
validated before inference. Input is mono PCM16 WAV at 8–48 kHz, up to 60
seconds and a 6 MiB multipart body. Transcripts and supported languages
depend on the loaded model.

## File speech synthesis

```bash
curl --fail-with-body -sS http://127.0.0.1:54800/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"MODEL","input":"Hello, world!","voice":"female"}' \
  -o speech.wav
```

Use a model and matching projector that advertise audio output. Voices are
model-specific; supply a name or `{"id":"female"}`. Omit `voice` to use the
native default. Optional `lang` is a TLlama extension forwarded to the model's
native TTS language selector; supported languages remain model-specific.
The request supports up to 4096 characters in `input` and a 32 KiB JSON
body. It accepts `response_format=wav` (default) or `pcm`, `speed=1` and
`stream=false` (default) or `stream=true`. With streaming disabled, the
complete mono PCM16 WAV is validated before sending it.
For `pcm`, TLlama returns native signed little-endian 16-bit samples with
the actual sample rate (and channel count for interleaved multichannel
audio) in the `audio/pcm` Content-Type parameters. No resampling or conversion is
performed by TLlama, and partial frames or invalid format metadata are
rejected. Both formats retain the 16 MiB total response limit.

```bash
curl -N --fail-with-body -sS http://127.0.0.1:54800/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"MODEL","input":"Hello, world!","response_format":"wav","stream":true}' \
  -o speech-stream.wav
```

With `stream=true`, TLlama validates the native format and first complete
audio frame before sending HTTP headers. It then forwards the audio
incrementally, retaining only an incomplete frame or split header between
chunks. The native streaming WAV format uses a canonical PCM16 header and
can declare unknown lengths using `0xffffffff` in the RIFF and data size
fields; it is forwarded unchanged. Use non-streaming for a fully validated,
finalized WAV file. PCM has no WAV header.

A detected error after headers (transport failure, invalid/incomplete
frames, inconsistent known WAV length or exceeded size limit) aborts the
binary HTTP response; no JSON, SSE or artificial terminator is inserted
into the audio. Disconnect releases the request and its worker slot.
**Native limitation:** the current TTS implementation can end the HTTP
stream normally even when synthesis failed after the first audio chunk.
For raw PCM or a WAV of unknown length, TLlama cannot distinguish that
case from successful synthesis. This limitation requires a native runtime
fix, not a new public API.

## Audio input in Chat Completions

Supply a user message with the standard `input_audio` content part:

```bash
base64 -w0 recording.wav | jq -Rs --arg model MODEL '
  {model:$model,messages:[{role:"user",content:[
    {type:"input_audio",input_audio:{data:.,format:"wav"}},
    {type:"text",text:"What is being said and in what tone?"}
  ]}]}' | curl -sS http://127.0.0.1:54800/v1/chat/completions \
    -H 'Content-Type: application/json' --data-binary @-
```

This is direct audio comprehension by the chat model, not an ASR call followed
by text chat. The loaded worker must advertise audio input, and vision
separately for mixed image/audio messages. Use local inline base64 mono PCM16
WAV at 8–48 kHz; WAV base64 data URLs are also accepted. All audio in the
complete request, including replayed history, is limited to 6 MiB decoded WAV
and 60 seconds in total. Remote URLs, local paths, other containers, and audio
output in chat are not supported. Use `/v1/audio/speech` for synthesis.

The native input-token endpoint checks the effective slot context including
media; a request that does not fit is rejected rather than trimming audio.
If native media token counting is unavailable, the request fails with 501
instead of estimating tokens from a rendered text prompt. Text, reasoning,
tools and streaming continue to use the usual chat response contract.

## Audio input in Responses

In a Responses user message, use its own `input_audio` content part rather
than the Chat Completions shape:

```bash
base64 -w0 recording.wav | jq -Rs --arg model MODEL '
  {model:$model,input:[{role:"user",content:[
    {type:"input_audio",audio_url:("data:audio/wav;base64," + .),
     format:{type:"audio/wav"}},
    {type:"input_text",text:"Summarize this recording."}
  ]}],truncation:"disabled",store:false}' |
  curl -sS http://127.0.0.1:54800/v1/responses \
    -H 'Content-Type: application/json' --data-binary @-
```

The optional `format` object can be omitted for a WAV container. The audio
validation, limits and live capability checks are the same as for Chat
Completions. With `truncation=auto`, the native media token count determines
which complete old turns can be removed; the latest audio is never shortened
or silently dropped. Only inline user audio inputs are supported (no file IDs,
remote sources, audio tool results, raw PCM inputs, or synthesized outputs).

## Generation and chat

```bash
curl -s http://127.0.0.1:54800/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"MODEL","prompt":"Explain GGUF.","stream":false}'

curl -s http://127.0.0.1:54800/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"MODEL","messages":[{"role":"user","content":"Say hello."}],"stream":false}'
```

Replace `MODEL` with a registered name from `tllama list`. Model mode admission
happens before eviction/loading; embedding or Decision models are not generic
chat models. Empty Ollama prompt/messages are preload/unload control. Nonempty
inference with `keep_alive=0` finishes before retirement; existing leases drain.

Ollama uses NDJSON for streams, OpenAI uses SSE ending in `[DONE]`. Unknown
statistics stay absent; measured zero stays zero. Prompt/generation durations
come from native per-request timings, converted from milliseconds to nanoseconds
for Ollama. OpenAI input usage includes reused tokens; Ollama separately reports
evaluated and cached prompt counts. `load_duration` includes admission/lookup,
not just reading weights. See [native-api-adapter.md](native-api-adapter.md).

Ollama `format` accepts `"json"` or a JSON Schema object; omitted/null/empty
string leaves output unconstrained. Invalid formats fail before model work.
OpenAI uses `response_format`. Native owns constrained sampling and schema
support. Thinking selection controls templates; it cannot make an unsupported
model honor a level. Thinking and answer text have separate response channels.
The OpenAI-compatible chat extension uses `reasoning` for assistant history,
full replies and streamed deltas, matching Ollama. The previous
`reasoning_content` name is accepted only on input; response consumers must use
`reasoning` as of 1.6.0. Neither name is an official OpenAI Chat Completions
message field. Ollama's native paths retain `thinking`.
See [native-public-api.md](native-public-api.md) and
[request-compatibility.md](request-compatibility.md) for controls and refusals.

A nonempty generate `suffix` selects [FIM](native-fim.md). Ordinary token-history
`context` input is unsupported. Enabled `logprobs`, `top_logprobs` and
`_debug_render_only`, and explicit Ollama top-level `shift`, are refused
until integrated. Top-level `truncate` controls input trimming without
changing worker configuration. Accepted runner options, context policy and
reload semantics are in [ollama-options.md](ollama-options.md). `num_predict=0` retains native behavior,
including its current one-token result; it is not a no-inference sentinel.

## Runner and model management

Ollama chat/generate/show/pull may select `runner`. Omitted, null, empty string,
`llamacpp` and alias `ggml` use the same engine. Other strings return HTTP 400
unless `TLLAMA_IGNORE_UNSUPPORTED_RUNNER=true`; nonstrings always fail. Backend
names such as CUDA, ROCm and Vulkan are not runner names. `/api/tags` and
`/api/show` report `details.runner`; `/api/ps` reports top-level `runner`.
OpenAI routes do not add a runner field.

Pull accepts `namespace/repository/path/to/file[.gguf]`, adding `.gguf` when
omitted. Optional `model_ext` appends an explicit suffix (including an empty
string) to an extensionless reference. For a split GGUF, give the first shard;
all declared siblings are downloaded and the common basename is registered.
It is not an Ollama registry tag or a Hugging Face browser URL. See
[model-repositories.md](model-repositories.md) for storage and permissions.
`/api/create` accepts TLlama TOML plus its explicit upload map, and a subset
of Ollama structured create for local definitions and verified GGUF blobs.
Both support persistent parameters; raw Modelfile text is not parsed. Copy/import,
conflict, staging and deletion contracts are in [cli.md](cli.md).
See [model-management-compatibility.md](model-management-compatibility.md) for
request examples, response/error shapes and both client/daemon directions.

SDK signatures and response parsers may expose only part of these public
contracts. See [SDK compatibility](sdk-compatibility.md) for reviewed versions,
options mappings and direct HTTP recipes.

## Memory and capabilities

The `/api/tags` `size` is the total required file size, including all GGUF
shards, projector and configured LoRA adapter. Its `digest` identifies the
model variant: an unchanged single-file LLM retains its file SHA-256;
projectors and TOML changes against TLlama/GGUF defaults produce a composite
SHA-256. Global server/environment configuration and request overrides are
excluded. See [model ID rules](cli.md#http-client-basics).

`GET /api/ps` returns a compact model summary by default: name/model, digest,
size/size_vram, context_length, expires_at, details and runner.
`GET /api/ps?detailed=true` (also `detailed=1`) adds generation, state, pid,
leases, retirement_reason, the explicit `expires_never` flag, slot statistics
and the memory diagnostics. The `slots` object includes configured/effective
capacity, active/waiting native HTTP requests and requested context per slot.
The top-level `context_length` is effective context per slot. Counters describe
TLlama transport admission, including preparation requests; they do not
measure instantaneous GPU activity or clients still waiting for model loading.
Invalid boolean
values return HTTP 400 through the Ollama validation handler. Consumers of the pre-1.2 diagnostic extensions must
request detail explicitly. Both modes retain all owned generations and use the
same size/placement policy; unknown values remain null.

`/api/ps` does not load a model, hash weights or extend idle TTL. `size` and
`size_vram` preserve Ollama-compatible reporting. With complete native
weight evidence, they use occupied weight payload plus nonweight buffers;
proved full non-input offload applies explicit display exclusions. Sparse mmap
holes/padding are not occupied payload. Detailed inventory retains those display
exclusions. Older native/log sources keep their own capacity metric. Partial
or missing evidence remains unknown; there is no fabricated physical VRAM/RSS
measurement or capacity cap. TLlama's human `ps` uses the independent
`memory.inference` allocation breakdown and `memory.residency` process snapshot.
See [native-memory.md](native-memory.md).

`/api/show` capabilities are offline definition/header/template hints. They do
not prove live backend kernels, image decoding or output quality. Image calls
require live worker vision support. Runtime identity admission is shared across
all worker modes: `warn` continues with a warning, `strict` refuses unaudited
identities; malformed protocols still fail under both. Exact diagnostic pins
remain independent. See [runtime-audit-070.md](runtime-audit-070.md).

## Tools, media, embeddings and Decision

- [Tools](native-tools.md): modern declarations/choices/history; callers execute
  functions. OpenAI emits appendable argument-string deltas; Ollama commits
  complete validated objects after native completion. Deprecated functions and
  malformed/ambiguous histories are refused. Escaped-key limitations are recorded
  in the runtime audit without speculative unescaping.
- [Vision](native-vision.md): inline base64/data URLs on chat APIs with a configured
  projector and live capability. Remote URLs, local paths and unsupported media
  parts fail before admission. `/api/generate` also accepts inline `images` with
  a configured projector and live vision support; audio on Ollama routes
  remains unsupported.
- [Audio](#audio-input-in-chat-completions): inline WAV user inputs on
  Chat Completions and Responses; live native audio capability and context
  count required. [File transcription](#file-transcription) and
  [speech synthesis](#file-speech-synthesis) use separate endpoints.
- [Embeddings](embedding-api.md): explicit embedding mode and verified pooled
  semantic metadata, literal input, exact token limits and checked native vectors.
  Modern routes support their documented image extension; legacy is text-only.
  Reduced dimensions require a model declaration or explicit unverified-reduction opt-in.
- [Decision](decision-api.md): typed choice/score/noul requests and validated
  native probabilities/usage. This is protocol equivalence, not classifier
  accuracy; transport cancellation does not prove early GPU compute stop.
- [MTP](native-mtp.md): embedded heads are opt-in and model/backend dependent.
  Public statistics report measured draft activity, not an assumed speedup.

## Clients and exposure

```bash
OLLAMA_HOST=127.0.0.1:54800 ollama list
```

Official Ollama/OpenAI Python SDK paths have reviewed capture coverage as listed
in the runtime audit. A custom base URL permits compatible clients to try the
implemented contracts; it does not certify every command or GUI/IDE version.
See [usage.md](usage.md) for examples and client boundaries.

A nonempty placeholder API key may satisfy an SDK constructor. TLlama does not
use it as public authentication. Native worker bearer tokens are private process
transport credentials. Listener, CORS and deployment controls are documented in
[configuration.md](configuration.md) and [systemd.md](systemd.md).
