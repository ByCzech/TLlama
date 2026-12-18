# External DFlash draft models

A main definition can attach one imported draft without activating it:

```toml
[llm]
model = "data/TARGET_HASH/weights.gguf"

[draft]
model = "data/DRAFT_HASH/weights.gguf"

[runtime]
spec_type = "draft-dflash"
draft_n_max = 3
```

Replace the illustrative hash paths with the actual repository paths. A
standalone draft can be attached with `tllama cp SOURCE DEST --draft HELPER`;
then edit the destination's runtime table to select the strategy. The copy
operation does not silently enable speculation. Local composite imports use
`[draft].from` through `create`, exactly like projector imports.

TLlama accepts `none`, `draft-mtp`, or external `draft-dflash` as managed
strategies. Earlier native builds handled supported exports reporting the
`dflash` architecture through `draft-dflash`. The `b13368-e9b506b2f2` native
build exposes a separate `--spec-type draft-dflash2` for compatible pairs.
Using that flag as a managed per-model or per-request setting requires
separate TLlama support and qualification. Use separate virtual main
definitions to attach different drafts while sharing the same target weights.

| Effective setting | Native launch |
| --- | --- |
| `draft-dflash` with an imported draft | `--spec-type draft-dflash --spec-draft-model PATH --spec-draft-n-max N` |
| `none` or an unset strategy | No external draft path; no draft weights/context requested |
| `draft-mtp` with a declared DFlash draft | Embedded MTP only; DFlash stays dormant. A separate MTP helper is forwarded instead; see [native-mtp.md](native-mtp.md) |
| Request `spec_type` | Explicitly selects `none`, `draft-mtp` or `draft-dflash` over configuration |
| Request `draft_num_predict=0` | Selects `none`; omits external draft path and native draft limit |
| Positive request `draft_num_predict=N` | Adjusts the configured active strategy's length; with no active strategy retains the existing MTP fallback |

An omitted request inherits the model configuration. The request does not
rewrite TOML or stored model identity. `draft_n_max=0` is just a native limit;
use `spec_type="none"` or request `draft_num_predict=0` to disable speculation.
Explicit request `spec_type="none"` stays off even with a positive draft count.
Request `draft_num_predict=0` also overrides an explicitly requested active
strategy. Only a request without `spec_type` retains the legacy MTP fallback.
Missing bindings/files/shards and a known non-`dflash` architecture fail before
worker startup. Unknown metadata is not proof of pair compatibility: the native
loader validates target/draft tensors and tokenizer compatibility. Startup
failure is reported without retrying under a different strategy.
Optional Python metadata-read failure on an unsharded draft, or the normalized
`unknown` architecture marker, leaves model validation to the native loader as
it does for the target. It is not a compatibility success. A known different
architecture still fails before startup, and an unverifiable named shard set
cannot use this fallback. See [the metadata audit](https://github.com/ByCzech/TLlama/blob/59c607a0b313096b659791903fe44d61fca0ea75/docs/draft-metadata-audit.md).

## Captured native contract and initial defaults

The maintainer supplied `--version` and speculative `--help` output on
12 November 2026 for `0.7.0-dev`, build 11850, commit `0e9433bfd3`, GNU 14.2.0,
Linux x86_64. It confirms the above long flags and native draft-length default
**3**. TLlama emits that length explicitly when no limit was configured.
It uses neither removed `--draft`/`--draft-max` flags nor native HF download
presets; workers remain offline and inherited `LLAMA_ARG_*` settings are removed.

Omitted tuning keys preserve those captured native defaults: draft devices
follow `--device`, draft GPU layers are `auto`, draft K/V cache types are `f16`,
and draft physical batch size follows the main `--n-ubatch`. Main KV type
overrides do not override the draft KV types. Native fitting receives the draft
path and configured draft tuning in the same command as the
target, including automatic backend attempts. Runtime fingerprint warning/strict
policy remains unchanged; ordinary inference gains no mandatory new CLI flags.

## External draft tuning

These optional keys belong to the main definition's existing `[runtime]` table:

```toml
[runtime]
spec_type = "draft-dflash"
draft_n_max = 3
draft_device = "none"
draft_n_gpu_layers = 0
draft_type_k = "q8_0"
draft_type_v = "q8_0"
draft_n_ubatch = 128
```

This is an illustrative CPU draft configuration, not a performance recommendation
or a certification that a specific DFlash model supports quantized KV. The main
device, main KV cache and main ubatch remain independently configured.

| Key | Accepted value | Native flag / default |
| --- | --- | --- |
| `draft_device` | Native device selector, CSV selectors, or `none` | `--spec-draft-device`; inherits main device when unset |
| `draft_n_gpu_layers` | `"auto"`, `"all"`, -1 (=all), or nonnegative int32 | `--spec-draft-ngl`; native `auto` when unset |
| `draft_type_k` / `draft_type_v` | Same KV names/enums as main cache types | `--spec-draft-type-k` / `--spec-draft-type-v`; f16 when unset |
| `draft_n_ubatch` | Nonnegative int32; 0 follows main physical batch size | `--spec-draft-n-ubatch`; native 0 when unset |

The controls use the normal server TOML/environment/model TOML precedence;
environment names are `TLLAMA_RUNTIME_DRAFT_DEVICE`,
`TLLAMA_RUNTIME_DRAFT_N_GPU_LAYERS`, `TLLAMA_RUNTIME_DRAFT_TYPE_K`,
`TLLAMA_RUNTIME_DRAFT_TYPE_V` and `TLLAMA_RUNTIME_DRAFT_N_UBATCH`.
Model `draft_n_gpu_layers="auto"` and `draft_n_ubatch=0` can reset a global
numeric override. Invalid types, unsupported KV names and out-of-range integers
are rejected even when dormant. Active explicit `draft_device="none"` accepts
only layer `auto` or 0; positive/all GPU layers conflict with that explicit choice.

In an interactive TLlama session, select the method and length independently:

```text
/set parameter spec_type "draft-dflash"
/set parameter draft_num_predict 3
```

Use `/set parameter spec_type "none"` to switch off, or `"draft-mtp"` for MTP.
An earlier `draft_num_predict 0` remains off until changed to a positive value.
The next request acquires the selected worker configuration; a changed effective
launch reloads the worker and loses its in-memory prompt cache. Repeated identical
settings reuse the worker. Session overrides do not edit the definition.

These external controls are omitted from native argv for `none`, an unset
strategy and embedded MTP. They do not activate speculation or change MTP's
settings. HTTP inference `options` rejects these load keys, as it already rejects
direct `draft_n_max`; use configuration for draft placement/KV/batch settings.
Only the agreed `options.spec_type` exception is accepted on `/api/chat` and
`/api/generate`, not embedding routes. It is a TLlama extension; support by
an Ollama daemon is not guaranteed. No new endpoint or OpenAI field is added.

Automatic main-backend attempts retain explicit draft selectors and layer
settings. Omitted draft selectors continue to follow each main attempt, including
CPU fallback. An explicit draft selector is never rewritten to another GPU/CPU
to make an attempt work: native startup must report unavailable devices or
unsupported settings. Real memory fit/performance still needs hardware testing.

## Measured request statistics

The existing request-scoped `tllama.speculative` extension carries native
`timings.draft_n` / `timings.draft_n_accepted` when provided, through the same
adapter as embedded MTP. Chat, rendered/raw generate and OpenAI chat retain
their current streaming/nonstreaming shapes; this adds no HTTP fields.
`tllama run MODEL --verbose` displays those counters on stderr as `Drafted`,
`Draft accepted` and, when defined, `Draft acceptance` in percent. It does not
infer missing values or add accepted drafts to generated-token counts/rates.
JSON stdout retains the original extension and fractional acceptance value.

Synthetic worker tests cover DFlash transport and client display, including a
subsequent off request without stale counters. Actual drafting/acceptance on a
compatible DFlash/DFlash2 pair still requires hardware qualification; successful
startup or the presence of a draft path is not proof of measured activity.

## Tools and structured-output adapter coverage

`tests/test_dflash_tools_structured.py` runs production TLlama routes and owned
native subprocesses with synthetic Tools/JSON replies. It checks an active,
sharded draft alongside the caller-owned two-tool cycle, escaped arguments and
replayed reasoning/history, full/streamed Ollama and OpenAI chat, and terminal
draft counters without double counting OpenAI's optional usage frame. An
explicit Ollama off request can continue the tool conversation in a replacement
worker without replaying stale speculative statistics.

The same adapter suite checks schema forwarding and JSON replies through chat,
rendered/raw generate, and OpenAI chat, full/streamed. Corrupted/truncated Tools
streams must not publish successful completion, speculative statistics or
unverified Ollama calls. Actual TCP client disconnect must cancel the pending
native stream and release its lease while retaining the worker/draft pin for a
following request. These tests add no public fields or strategy fallback.

This is adapter/lifecycle regression coverage, not native model qualification.
The synthetic producer does not prove that a real target/draft pair supports
Tools templates, grammar-constrained verification or every sampling mode.
Those combinations still require real backend/model captures. Prefix-cache/
context-shift qualification remains separate work.

## Vision and FIM adapter coverage

`tests/test_dflash_vision_fim.py` checks production adapters with synthetic native
subprocesses. A composite vision definition can pass both complete two-shard
projector and draft groups to the same worker. Changing images retains that
worker and the image payload, schema and request-scoped counters on Ollama
chat/generate and OpenAI chat, full/streamed. Turning speculation off removes
only the external draft from the next launch: the projector remains active and
both stored data references remain intact. In-flight draining requests retain
both helper pins until the owning process exits.

The adapter suite also preserves literal FIM prefix/suffix token sequences,
codegemma/starcoder vocabularies, configured PSM/SPM orders, boundary stops and
sampling while carrying measured draft counters. FIM remains a literal native
completion, without the chat template or native infill route. Invalid inputs
fail before loading either model; a missing supported recipe still returns 501.
Unsupported live vision or decoder failure cannot publish a successful reply
or speculative statistics merely because a projector and draft were configured.

These tests prove payload, reporting and lifetime behavior only. Their native
producer is a stub, not a target/draft compatibility or correctness oracle.
Actual DFlash/DFlash2 vision/FIM quality, context operations, supported loaders,
sampling and performance need separate captures on the selected native build.

## Prefix cache and context controls

The physical capture tool's `--state-only` mode compares cached repeat,
continuation, branch, shorter-input and post-cancellation paths with cold native
controls. See [the capture guide](../scripts/dflash-qualification-smoke.md).
Positive native cache telemetry alone is not proof of correct rollback. Missing
cache telemetry or a cold control that reused cache fails; differences and a
run without positive reuse remain explicitly reviewable observations.

`tests/test_dflash_cache_context.py` separately checks existing public adapters:
repeated requests retain native cache defaults, `num_keep` changes keep the
same worker when only the per-request count changes, and the existing
`num_predict=-2` disables shifting while retaining the selected draft method.
Context flags change the effective generation; they do not silently switch
off DFlash. Oversized chat drops whole old tool exchanges or rejects an
oversized latest turn. Raw completion retains BOS, requested prefix and recent
tail. FIM still rejects an oversized literal prompt against the live effective
context, rather than clipping it to accommodate speculation. Explicit
multimodal shifting keeps its existing refusal without retiring a resident worker.

The public API does not gain `cache_prompt` or a new context flag. Stub-backed
tests prove mapping, counters and ownership, not actual C++ KV reuse or shifting.
Real architecture/backend constraints remain native startup/request errors;
there is no fallback to another speculative method or disabled speculation.

For real pair captures use
[dflash-qualification-smoke.md](../scripts/dflash-qualification-smoke.md).
It checks uncached off/on native inference, owner/weight evidence, cancellation
transport/recovery and cleanup, retaining raw data for mandatory manual review.
Run DFlash and DFlash2 exports separately; an automatic protocol pass is not a
quality certificate or proof that the native task stopped early.

## Identity and lifetime

All declared artifacts contribute to stored model SIZE/ID and repository
references even when speculation is off. Names in `.inf` and filesystem paths
do not change content identity. The implicit draft limit and explicit 3 have
the same identity; a different active limit contributes to it. External draft
tuning contributes only when DFlash is selected. KV names/enums, all/-1 and
explicit native defaults are normalized; dormant tuning does not change stored ID.

The active worker snapshot includes all draft shard fingerprints. Rebinding a
draft or replacing a shard selects a new generation; existing requests keep the
old generation. Only active draft groups are pinned for inference, together with
the main/projector/adapter groups. Whole groups remain protected through worker
cleanup, including a child retaining inherited reservation descriptors after
loss of the supervisor's descriptor. Inactive draft data is retained by TOML
references, not by a worker that never opens it. Identity/validation may still
read inactive artifacts; this is not loading them into native inference memory.

Automated tests cover argv, configuration, public request selection, generation
ownership, group cleanup, shards and failures using GGUF headers and synthetic
native processes. They do not qualify real DFlash/DFlash2 generation or GPU
memory accounting. The adapter memory audit checks independent/shared buffers,
occupied ranges, draft KV/compute and source failure/recovery. For active drafts
the unscoped log fallback keeps totals unknown (`draft_allocation_unverified`);
use the native memory API for complete inventory, as described in
[native-memory.md](native-memory.md). Real producer captures and hardware
qualification with compatible target/draft pairs remain follow-up work.
