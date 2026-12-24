# Public request compatibility

## Model creation and download

`/api/create` accepts native TOML `definition` and optional `uploads`, or the
supported Ollama structured create subset. Both can persist `parameters`; raw
Modelfile text is not accepted. `/api/pull` resolves a Hugging
Face GGUF file reference, not an Ollama registry tag or browser URL. Invalid
create bodies/references return HTTP 400 with a string `error` and actionable
contract guidance. Existing create 409 conflicts and missing-file 404 responses
retain their status. The client preserves remote errors and adds source-format
guidance without identifying servers from error text or changing requests.
See [model-management-compatibility.md](model-management-compatibility.md).

## OpenAI chat controls

Assistant messages accept `reasoning` as the canonical reasoning-history field,
matching Ollama's OpenAI-compatible chat interface. `reasoning_content` is an
input-only alias. Both names become one internal `reasoning` value; equal
non-null values are accepted, different values return HTTP 400 before model
admission. Null means absent; an explicit empty string is preserved and
conflicts with nonempty text. Values must be strings or null.

**Upgrade note for 1.6.0:** full replies now return `message.reasoning` and
streams return `delta.reasoning`, replacing `reasoning_content`. Only the
canonical name is emitted; clients reading the old response field must update.
Reasoning remains separate from answer `content`, including reasoning-only
and tool-call turns. A returned assistant message can be replayed unchanged.
This is an Ollama-compatible extension, not an official OpenAI Chat Completions
message field. The pinned native worker still uses `reasoning_content` privately.
Ollama `/api/chat` and `/api/generate` continue to use `thinking`.

Message reasoning text is distinct from the request-level `reasoning` object
and `reasoning_effort` thinking controls. A nonempty `reasoning.effort` wins;
missing/null/empty/whitespace falls through to `reasoning_effort`. Different
explicitly supplied controls warn, equal normalized controls do not. Unset
controls preserve defaults. Unsupported values in an exactly qualified model
contract use its default, and unavailable off uses its lowest level, with
warnings; unknown templates/custom levels pass through to the backend.
See [thinking-controls.md](thinking-controls.md) for qualification boundaries.

`POST /v1/chat/completions` accepts request-local `seed`, `frequency_penalty`
and `presence_penalty`, including explicit zero values. They override model
sampling defaults without editing the definition or reloading its worker.
Omitting them preserves the configured defaults. Native seed bounds are -1
(random) through uint32; penalties must be finite numbers.

For streams, `stream_options: {"include_usage": true}` adds one final usage
frame with empty `choices`, after the finish frame and before `[DONE]`. Omitted
or false leaves that frame absent. Native statistics are still collected and
validated internally in either case. Non-stream results retain their usage.

The Ollama-compatible `keep_alive` extension controls the admitted generation's
residency, not native sampling. Zero retires it after inference and existing
leases drain; negative values pin it. Missing values retain the server's
existing defaults. Invalid controls are rejected before model admission.

## Ollama embedding load controls

Both `/api/embed` and legacy `/api/embeddings` accept `options.num_ctx`,
`num_batch`, `num_gpu`, `main_gpu`, `use_mmap` and `num_thread`. They use the same
validation and immutable worker reload/reuse policy as generation requests.
The overrides also apply to empty-input preload requests; they do not edit TOML.
Sampling, context-shifting and MTP options are rejected for embeddings, including
before an empty-input unload. Modern embedding routes can reduce dimensions
under the [declared-support/explicit-override policy](embedding-api.md#dimensions-and-encoding);
legacy output dimensions and normalization are unchanged.

## Generation controls and remaining restrictions

Generation routes recognize `logprobs`, `top_logprobs` and
`_debug_render_only`. Enabling them returns HTTP 400 before loading, unloading
or generating; they are not silently discarded. False/null flags and zero
`top_logprobs` remain compatible with clients sending disabled defaults.
Boolean controls are strict, and `top_logprobs` must be an integer from 0 to 20.

Ollama chat/generate accept the top-level strict boolean `truncate` for
input context handling. True permits trimming, false rejects oversized input
before generation even with `options.num_keep`, and null/omitted preserves
the existing policy (FIM always refuses oversized input). See
[ollama-options.md](ollama-options.md) for mode-specific behavior. Explicit
top-level `shift` still returns HTTP 400; null/omitted leaves the existing
runtime `context_shift` and `num_keep` contract unchanged. These controls do
not alter the accepted upstream `num_predict=0` behavior. Other unknown SDK
annotations retain the existing permissive schema behavior.

## Offline model information

`HEAD /api/version` and `HEAD /api/tags` provide the corresponding GET headers
without a response body. Listing and show do not load inference workers.

`/api/show` includes the current TOML system prompt, the definition's modification
timestamp, scalar GGUF metadata for the primary and projector artifacts,
and distinct component license identifiers. With `verbose=true`, it additionally
exposes GGUF arrays and the primary artifact's ordered tensor inventory across
all shards. The optional `serving_context_length` gives the explicitly configured
positive per-slot context, not the model's trained maximum or live allocation.
Predefined `voices` are returned only from cached native properties of a matching
ready worker; show does not start or query a worker. See the [API guide](api-compatibility.md)
for omission rules.

Header cache schema 10 lazily replaces older header entries; independent digest
schema 2 and envelope 2 remain unchanged. No manual cache reset or full content
rehash is required for a valid digest cache. Verbose arrays and tensors are not
persisted. TOML edits take effect without rewriting a GGUF cache.
`modelfile` remains the original TLlama TOML.

Offline chat diagnostics and qualified thinking controls are described in
[show-diagnostics.md](show-diagnostics.md). Parser identity remains a native-path
label rather than a live probe. Arbitrary show-time options and multi-runner
manifests remain separate work.
