# Native Inkling 2 Mini compatibility — TLlama 1.6.2

## b12359.4 follow-up

Reviewed 23 November 2026 for native commit
`2e8332459aa9b150418338f192bbffb645206ad6`, tree
`4859dd179966a2725d8700bb7db7cbb7cddb6a63` and package set
`1.0.0~dev+b12359.4-1`. Generation, embeddings, discovery and text Decision
(Laya, Nimble, Clef) admit the exact fingerprint `b12359-2e8332459a`.
Each audit retains its own earlier identities, including `b12359-924e776a15`.
An arbitrary commit with build number 12359 still needs its own review.

The six patches replay to the pinned tree. The native CLI, device enumeration
format, server routes, text Decision implementation and Memory V1 serializer
are unchanged. The placement visitor now enumerates Inkling's 24 physical
weight layers while the runtime retains state for its 48 visits. Other fixes
cover Vulkan SCALE, Inkling tokenization, chat effort, Inkling loop expert
copies and CDNA3 NVFP4. The Mini adapter passes effort through template kwargs
on both builds. On `.4` the native chat parser also accepts top-level `none`
for the original template. The load-log audit set remains independent.

On the maintainer's MI50, native Vulkan decode with Mainline `UD-Q8_K_XL`
went from 10.03 to 14.91 tok/s for a 20-token input and from 9.45 to
13.66 tok/s for a 16,384-token input. The long case went from 194 to 2 graph
splits. Output token IDs matched in these A/B runs.

In the short run's raw Memory V1 reports, placement and weight storage became
`known` with 81 intervals totaling 22,855,473,152 bytes. Replaying those
reports through TLlama yields `unknown` SIZE/PROCESSOR on `.3` and
22,433,338,888 bytes with 100% GPU on `.4` under the existing summary policy.
The independent allocation-locality report remains partial for the CPU mmap.
See [native memory reporting](native-memory.md) for metric definitions.

Application adapter and worker tests exercise strict admission, discovery
format drift, Memory V1 identity checks, text Decision and the Inkling chat
and generate paths. These tests use local worker stubs. Target-machine
qualification of the installed TLlama daemon with the actual `.4` worker,
including `--list-devices`, remains a deployment check.

## b12359.3 initial support

Reviewed 21 November 2026 against native commit
`924e776a155f3a0e0f9cea8aded88ac69623ceb8`, tree
`64e058a20fc583153486e8525c66fdb6cc7c832e`, fingerprint
**b12359-924e776a15**, package set `1.0.0~dev+b12359.3-1`.
Its parent is the accepted `.2` commit
`e148b6dbe6e08911e59b60fefd8562fcf73e80a5`.
The maintainer reports 1.6.1 tested and used on several machines. That is the
application baseline; those results do not qualify new 1.6.2 code or `.3` binaries.

### Source contract review

Compared with the parent, these files are byte-identical:

- `common/arg.cpp`, `common/common.h`, `common/speculative.cpp`;
- `tools/server/server.cpp`, `server-context.cpp`, `server-task.cpp`,
  `server-chat.cpp`, `server-common.cpp`, `server-common.h`, `server-decision.cpp`;
- `tools/server/server-memory.cpp`, `server-memory.h`,
  `server-memory-locality.cpp`, `server-memory-locality.h`, `tllama-memory-v1.md`;
- `src/models/nemotron-h.cpp`, `src/models/nemotron-h-moe.cpp`,
  `conversion/nemotron.py`.

This preserves worker CLI, health/props/admission, transport and lifecycle,
embedding and text Decision wire formats, speculative controls and Memory API
V1 schema/ownership/locality. New architecture allocations still require a
valid report from the actual worker; unchanged collectors do not establish
physical residency or complete log accounting for a new model.

The 59-file native change adds `inkling2` / `inkling2_loop`, physical-weight
sharing after expert scales load, separate visit state, relative attention
masks and per-head CUDA masks. Shared model-loader/graph and Jinja changes
need representative regressions; unchanged Bolt files alone cannot prove
unchanged inference. Native provenance and CPU evidence are recorded at the
exact pin in `docs/development/tllama-inkling2-mini.md` and the native handoff.
No later scheduler/audio merge belongs to this set.

`common/chat.cpp` now selects the specialized Inkling parser before falling
back to generic analysis. `common/parsers/inkling.cpp` separates content,
reasoning and tool arguments, handles partial streams/grammar, and moves image
markers into separate media blocks. The native server retains structured
`reasoning_content` and OpenAI tool fields; TLlama's existing adapters retain
public `reasoning`/Ollama `thinking`, tool history and terminal validation.
Native Jinja now supports `tojson(sort_keys=true)` used by the original tools
and history template. Do not replace the embedded template to evade this check.

One existing native preprocessing detail needs application handling: top-level
`reasoning_effort="none"` erases that template argument and only sets the boolean
`enable_thinking=false`. Inkling's original template reads `reasoning_effort`
and otherwise uses 0.9. Its qualified off mapping must retain `"none"` inside
`chat_template_kwargs` without a top-level `"none"` that would erase it.
See [thinking controls](thinking-controls.md) and the [recipe](inkling2-mini.md).

### Exact admission and independent evidence

| Contract | Default identity | Retained identities |
| --- | --- | --- |
| Generation and embeddings | b12359-924e776a15 | b12359-e148b6dbe6; b12359-c0819bbbae; b11850-0e9433bfd3; b11552-ec2797836f; b11552-d1570abd3d; b11552-3144c167ef |
| Text Decision: Laya, Nimble, Clef | b12359-924e776a15 | b12359-e148b6dbe6; b12359-c0819bbbae; b11850-0e9433bfd3; b11552-3144c167ef |
| Discovery version/table grammar | b12359-924e776a15 | b12359-e148b6dbe6; b12359-c0819bbbae; b11850-0e9433bfd3; b11552-3144c167ef |
| Initial load-log coverage | No new certification | Historical log audit set unchanged |

Neither withdrawn `b12359-16c265ed33`, preparation `b12359-2e4a8f8004`, nor
arbitrary `b12359-*` is admitted. Strict/warn behavior, explicit diagnostic
pins, narrower Decision identities, live modality checks and typed response
validation remain enforced. Memory reports must match the observed worker
identity and schema. An accepted build does not certify rounded-MiB log totals.

### Validation boundary

Application tests cover new and retained strict identities, actual owned Python
stub worker startup/cleanup over TCP, malformed live protocols, native Memory
API selection and discovery table drift. These are IPC/adapter regressions,
not real Inkling inference. Production UDS remains unchanged.

The native handoff records CPU graph, attention, Jinja, chat/parser, mtmd,
Memory API and Instella tests. Those earlier source checks are not newly built
GPU packages or full Mini model qualification here. The maintainer's `.3`
rebuild/signatures/install outcome remains a separate checkpoint. Never repeat
an already running/completed native build solely for this application update.

On the installed matching core/plugins verify the exact fingerprint, discovery,
Inkling IQ4_NL text/SSE/reasoning/tools/image, then TLlama start/stop/cancel/reuse,
Memory V1, representative embedding/text Decision and existing Bolt/Qwen/MTP
recipes. Record each available backend; unavailable hardware stays untested.
The application floor remains `.1-1`; Inkling needs `.3-1`. Prior audits retain
their source pins and evidence: [`.2`](runtime-audit-100-backports.md),
[`.1`](runtime-audit-100.md), [0.7.0](runtime-audit-070.md).
