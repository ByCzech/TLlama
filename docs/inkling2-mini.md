# Inkling 2 Mini: TLlama recipe

Use TLlama 1.6.3 with matching native core/backend packages
**`1.1.0~dev+b12774.1-1`**, fingerprint **`b12774-c29915854a`**.
The reviewed `1.0.0~dev+b12359.4-1` (`b12359-2e8332459a`) and
`1.0.0~dev+b12359.3-1` (`b12359-924e776a15`) builds also load this recipe.
Older reviewed runtimes remain supported for existing models, but cannot load
Inkling through this recipe. Verify the installed executable:

```sh
/usr/lib/tllama/server/tllama-server --version
/usr/lib/tllama/server/tllama-server --list-devices
```

## Opt-in Vulkan fusions on 1.1.0

The `b12774-c29915854a` runtime exposes experimental Vulkan fusions. For the
profile used by the native `v110-ab` qualification script on this build,
apply the following `tllamad.service` systemd drop-in and restart the daemon.
Workers inherit these variables from the service process.

```ini
[Service]
Environment=GGML_VK_ENABLE_RESIDUAL_GATE_FUSION=1 GGML_VK_ENABLE_L2_CLIP_FUSION=1
Environment=GGML_VK_ENABLE_SHORT_CONV_FUSION=1 GGML_VK_SHORT_CONV_HISTORY=fused
Environment=GGML_VK_ENABLE_SITU_FUSION=1 GGML_VK_ENABLE_ROUTER_EPS_FUSION=1
Environment=GGML_VK_ENABLE_REL_BIAS_FUSION=1 GGML_VK_ENABLE_CONTROLLER_FUSION=1
Environment=GGML_VK_CONTROLLER_LANES=32 GGML_VK_ENABLE_NVFP4_ID_PACKED=1
```

The switches apply to Vulkan workers started by that service. Use the same
GGUF, context, KV types and sampling when comparing throughput and output
with the stock profile.

## Weights and definition

Start with official physical-layer `inkling2_loop` GGUF, 24 stored layers and
48 visits. Expanded-block exports are not interchangeable; do not change their
metadata by hand. The initial pinned repository is
[ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/db61c5b492a6a034d986328d28274af0a439aa6c).

```sh
hf download ggml-org/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-IQ4_NL.gguf mmproj-Inkling-2-Mini-Q8_0.gguf \
  --revision db61c5b492a6a034d986328d28274af0a439aa6c \
  --local-dir ./inkling-mini-weights
(
  cd inkling-mini-weights
  sha256sum -c <<'SUMS'
cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4  Inkling-2-Mini-IQ4_NL.gguf
233287272ec5ac39b4168677aba54a4c024f202410f5629fac1830e1059f8abb  mmproj-Inkling-2-Mini-Q8_0.gguf
SUMS
)
```

Create `inkling-mini.toml` on the client in the directory above those weights.
`from` refers to client files and uploads them through normal create; use
existing managed `model` paths instead if already imported. Keep the GGUF's
original template and choose the actual device selector from discovery.

```toml
[llm]
from = "inkling-mini-weights/Inkling-2-Mini-IQ4_NL.gguf"

[mmproj]
from = "inkling-mini-weights/mmproj-Inkling-2-Mini-Q8_0.gguf"

[runtime]
device = "Vulkan0"
n_ctx = 4096
n_gpu_layers = -1
fit = false
n_batch = 256
n_ubatch = 128
flash_attn = true
type_k = "f16"
type_v = "f16"
```

```sh
tllama create inkling-mini -f inkling-mini.toml
```

For the first text-only run omit `[mmproj]`; add/import the matching projector
for the image run. On MI50 start with its actual Vulkan selector; on MI50/MI100
ROCm 10.2 use the matching legacy BLAS add-on and existing `use_mmap=false`
qualification workaround. MI100 has no Vulkan in the maintainer's setup.
P100 uses CUDA 12.x and needs intentional partial offload: IQ4_NL has about
17.6 GB of weights before KV/workspace/projector, exceeding 16 GB. Adjust this
example's all-layer placement for that device. GPU/backend qualification and
quantized KV validation remain separate from source support.

## Text, stream, reasoning and tools

The initial Mini recipe uses `/api/chat` and `/v1/chat/completions`, whose
structured native path selects the specialized Inkling parser. For example:

```sh
curl --fail-with-body -sS http://localhost:54800/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-mini","messages":[{"role":"user","content":"Odpověz česky jednou větou: k čemu slouží operační paměť?"}],"think":false,"options":{"num_predict":128,"temperature":0},"stream":false}'

curl --fail-with-body -sS -N http://localhost:54800/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-mini","messages":[{"role":"user","content":"What is 17 times 23?"}],"reasoning_effort":"low","max_tokens":256,"temperature":0,"stream":true}'
```

With authentication configured, add the normal TLlama authorization header.
Actual reasoning stays in Ollama `thinking` / OpenAI `reasoning`, including in
stream deltas. The unchanged native contract uses `reasoning_content` privately.

For the exact original Mini template (SHA-256
`53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc`), supported
controls are off, minimal, low, medium, high, xhigh and max. `true` selects its
high default; omission preserves the template default. The mapping is 0,
0.1, 0.2, 0.7, 0.9, 0.99 and 0.99 respectively. These are prompt effort levels,
not loop-count controls or guarantees that the model never emits reasoning.
Changed templates retain conservative unknown-template passthrough.

Use existing [tools and history](native-tools.md) contracts. Require a real
call with valid arguments and send its tool result in a second request. A
string resembling a call is not tool support. Native canonicalizes OpenAI
JSON argument strings before rendering the original template; sorted JSON
support is part of `.3`. For images use inline data in the existing chat image
parts or Ollama `images`, and a known image with the matching projector. Check
live vision capability and an answer that actually depends on the image.

## Text generate

For `inkling2_loop` with the exact original template, ordinary text
`/api/generate` submits the prompt as one user message to native chat. The
response uses Ollama generate fields, including `response`, `thinking` when
present, and a final `done` frame when streaming. `system` overrides the
configured default, including when it is an empty string.

```sh
curl --fail-with-body -sS http://localhost:54800/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-mini","prompt":"What is 17 times 23?","think":false,"options":{"num_predict":128,"temperature":0},"stream":false}'
```

A request-level `template` returns HTTP 400 on this path. With
`options.num_keep`, the existing native chat context check rejects an
oversized system prompt plus user turn, preserving the complete turn.
`raw`, FIM suffix requests, changed templates and other models keep their
existing completion routing. Generate with images keeps its existing native
chat path.

## Qualification boundary

The [1.1.0 audit](runtime-audit-110.md) covers the current application
contracts. The [b12359 audit](runtime-audit-inkling2-mini.md) records earlier
MI50 native generation and Memory V1 results with Mainline `UD-Q8_K_XL`.
Check the installed TLlama daemon with the matching native packages, then
check tools, images and other backends for the models you deploy.
Start native qualification with cache off, no drafter and F16 KV as described
in the native handoff; the public API has no `cache_prompt` switch. Do not add
an ignored option to these curl requests or change global cache defaults.
Validate KV quantization and cache reuse separately afterward. Record selected
backend, exact fingerprint, weights, context and memory evidence. An accepted
fingerprint is not a claim of tested Mini quality on all devices.
