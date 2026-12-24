# Inkling 2 Mini: TLlama recipe

For TLlama 2.0.0, use matching native core/backend packages
**`1.2.0~dev+b13368.3-1`**, fingerprint **`b13368-74d45976d0`**.
The predecessor `1.2.0~dev+b13368.2-2` (`b13368-e9b506b2f2`) remains accepted.
See the [qualification record](runtime-audit-120.md) for the new build.
The earlier `1.1.0~dev+b12774.2-1` (`b12774-6f45615ca8`),
`1.1.0~dev+b12774.1-1` (`b12774-c29915854a`),
`1.0.0~dev+b12359.4-1` (`b12359-2e8332459a`) and
`1.0.0~dev+b12359.3-1` (`b12359-924e776a15`) builds also load this recipe.
Older reviewed runtimes remain supported for existing models, but cannot load
Inkling through this recipe. Verify the installed executable:

```sh
/usr/lib/tllama/server/tllama-server --version
/usr/lib/tllama/server/tllama-server --list-devices
```

## Vulkan profile and overrides

With `b13368-e9b506b2f2` and `b12774-6f45615ca8` the Vulkan backend selects
the `all-v3` profile by default where the graph and device support it.
Inkling decode views and short-convolution history scheduling default to on
for layers assigned to Vulkan, subject to their decode and state constraints.
Configure the overrides
in the environment before starting the daemon. Its workers inherit them.

| Variable | Default | Disable |
| --- | --- | --- |
| `GGML_VK_ENABLE_RESIDUAL_GATE_FUSION` | `1` | `0` |
| `GGML_VK_ENABLE_L2_CLIP_FUSION` | `1` | `0` |
| `GGML_VK_ENABLE_SHORT_CONV_FUSION` | `1` | `0` |
| `GGML_VK_SHORT_CONV_HISTORY` | `fused` | `off` |
| `GGML_VK_ENABLE_SITU_FUSION` | `1` | `0` |
| `GGML_VK_ENABLE_ROUTER_EPS_FUSION` | `1` | `0` |
| `GGML_VK_ENABLE_REL_BIAS_FUSION` | `1` | `0` |
| `GGML_VK_ENABLE_CONTROLLER_FUSION` | `1` | `0` |
| `GGML_VK_ENABLE_NVFP4_ID_PACKED` | `1` | `0` |
| `GGML_VK_ENABLE_INDEXED_BIAS` | `1` | `0` |
| `GGML_VK_INKLING_DEPTH_MIX` | `v3` | `off` |
| `GGML_VK_ENABLE_INKLING_CONTROLLER_DOWN` | `1` | `0` |
| `LLAMA_INKLING2_DECODE_VIEWS` | `1` on Vulkan layers | `0` |

Controller fusion uses `GGML_VK_CONTROLLER_LANES=32` by default. It also
accepts `8` and `16`. Short-convolution history also accepts `ordered` and
`split`, and depth mix accepts `single` for comparison. To use the earlier
fusion profile, set only the four overrides for indexed bias, depth mix,
controller down and decode views. With indexed bias off, relative-bias
fusion can still match the fallback graph.

To disable the full set of TLlama Inkling optimizations, including the older
fusions, put the following in
`/etc/systemd/system/tllamad.service.d/90-inkling-vulkan-off.conf`.

```ini
[Service]
Environment=GGML_VK_ENABLE_RESIDUAL_GATE_FUSION=0 GGML_VK_ENABLE_L2_CLIP_FUSION=0
Environment=GGML_VK_ENABLE_SHORT_CONV_FUSION=0 GGML_VK_SHORT_CONV_HISTORY=off
Environment=GGML_VK_ENABLE_SITU_FUSION=0 GGML_VK_ENABLE_ROUTER_EPS_FUSION=0
Environment=GGML_VK_ENABLE_REL_BIAS_FUSION=0 GGML_VK_ENABLE_CONTROLLER_FUSION=0
Environment=GGML_VK_ENABLE_NVFP4_ID_PACKED=0 GGML_VK_ENABLE_INDEXED_BIAS=0
Environment=GGML_VK_INKLING_DEPTH_MIX=off GGML_VK_ENABLE_INKLING_CONTROLLER_DOWN=0
Environment=LLAMA_INKLING2_DECODE_VIEWS=0
```

Reload systemd and restart the daemon so the next worker uses the overrides.

```sh
sudo systemctl daemon-reload
sudo systemctl restart tllamad.service
```

Set both short-convolution variables to disable its fused kernel and
history scheduling. These switches leave the general upstream Vulkan
backend available. For a direct native run, apply the same assignments to
the process environment before starting the server.

For native defaults, remove the off drop-in and any other overrides for
these variables, then reload and restart. On the earlier `b12774.1` build,
`GGML_VK_ENABLE_*` switches use presence checks. Remove their assignments
from that build's environment to turn those fusions off, since even `=0`
counts as present. See the
[1.6.3 recipe](https://github.com/ByCzech/TLlama/blob/v1.6.3/docs/inkling2-mini.md#opt-in-vulkan-fusions-on-110)
for its opt-in profile.

The `b13368-e9b506b2f2` build also has general Vulkan optimizations with
[separate overrides](runtime-audit-120.md#backend-overrides). For A/B comparisons
use the same native fingerprint, model, context, KV types and sampling.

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

For the original Inkling template, TLlama 1.6.6 advertises `tools` and
`thinking` in `/api/show`. Clients can discover these capabilities before
loading the model, including when the definition configures a projector.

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
