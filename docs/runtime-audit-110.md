# Native llama.cpp 1.1.0 compatibility

## b12774.2 Inkling Vulkan defaults

TLlama 1.6.4 recognizes `b12774-6f45615ca8` from
`tllama-server 1.1.0~dev+b12774.2-1`. Replaying the six native patches
on `c29915854ac4f13c7db13a4cb4246d3841ad2a66` yields commit
`6f45615ca85b4966746b1e84eedaf9bee8170503` and tree
`8b70f337dc1408b82286394f43ca1d87ceebb344`.

The source changes cover Inkling graph construction, Vulkan backend and
shaders, and their qualification tests. The worker CLI, device-list
grammar, HTTP routes, Memory V1 implementation and text Decision contract
match the `b12774.1` source. TLlama admits the new identity for generation,
embeddings, discovery and text Decision and also accepts the earlier
`b12774-c29915854a`. The preliminary `b12774-4840676ee7` identity was used for
the opt-in qualification before the defaults change.

Application tests cover exact admission for both releases, the Memory V1
round trip over TCP, and propagation of the documented Vulkan overrides.
See the [default profile and overrides](inkling2-mini.md#vulkan-profile-and-overrides).

## b12774.1 initial support

TLlama 1.6.3 recognizes fingerprint `b12774-c29915854a` from the
`tllama-server` package set `1.1.0~dev+b12774.1-1`. The native source is
commit `c29915854ac4f13c7db13a4cb4246d3841ad2a66` and tree
`e288dcd395609b932fcf6ffa8ae2a4acf7a7d60c`, based on upstream 1.1.0
(`171527522610996f5f0acf12334e185156ca8f44`).

### Application contracts

- Generation and embeddings use the managed worker's CLI, authenticated
  HTTP protocol and exact runtime identity. Native discovery checks that
  identity and the device-list table before reporting selectors.
- The `/tllama/memory` serializer and V1 specification match the `b12359.4`
  implementation. Inkling reports physical weight layers. TLlama still
  checks the snapshot's fingerprint against the running worker. The
  separate load-log parser keeps its own reviewed build list.
- Text Decision continues to accept Laya, Nimble and Clef. The upstream
  `/v1/systemone` changes add packed sets for LFM3-D1 and audio input checks.
  Packed sets are gated on the LFM3-D1 architecture. Admission of the exact
  build retains TLlama's text payload and response validation for the
  three supported types.
- Earlier audited identities, including `b12359-2e8332459a`, remain in their
  per-feature lists. An upstream commit with build number 12774 requires
  its own audit. See the [earlier Inkling audit](runtime-audit-inkling2-mini.md).

### Validation scope

The application test suite covers strict and warning modes, explicit
diagnostic pins, version and discovery output, the native Memory V1 round trip,
and the text Decision adapter. A CPU build of the exact native source passed
device discovery, strict worker startup over TCP, tokenization, completion,
chat, embeddings and Memory V1 with a small GGUF fixture. The native HTTP
memory test and the CPU architecture checks for `inkling2` and `inkling2_loop`
also passed. The text Decision evidence here is source review and application
protocol tests.

Hardware-specific Vulkan performance and quality depend on the GPU, model,
context and selected fusions. Run the hardware smoke after installing the
matching core and Vulkan packages. The
[TLlama 1.6.3 Inkling recipe](https://github.com/ByCzech/TLlama/blob/v1.6.3/docs/inkling2-mini.md#opt-in-vulkan-fusions-on-110)
lists the opt-in profile for this exact runtime.
