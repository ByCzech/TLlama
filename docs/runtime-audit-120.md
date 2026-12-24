# Native llama.cpp 1.2.0 integration

| Item | Value |
| --- | --- |
| Recommended native Debian package set | `1.2.0~dev+b13368.3-1` |
| Upstream base | llama.cpp `v1.2.0`, build `13368` |
| Native commit | `74d45976d044d30cf5400ecacdbad76c6c25b4aa` |
| Native tree | `defba3741a5809bfaffefbf4e766b8b4e74eda07` |
| Runtime fingerprint | `b13368-74d45976d0` |

The installed executable reported `1.2.0-dev`, build `13368`, commit
`74d45976d0`. The corrective native release backports CUDA fixes for
register pressure before HC processing (upstream #34667 and #32159) and
Vulkan fixes (#34489 and #35202); its SYCL packaging uses oneAPI 2026.3.
The predecessor `b13368-e9b506b2f2` remains accepted. Its Debian revisions `.2-1` and `.2-2` share that identity. The
`.2-2` packaging patch changes the `ggml-hip` ELF layout to place the HIP
device images after host data. Check the installed package version with
`dpkg-query -W tllama-server-core tllama-server-backend-rocm10.2` on the ROCm host.
The earlier native pin also restores CUDA/HIP allocation metadata and accounts for
the weights loaded from standalone MTP GGUFs under their own model owner.

TLlama admits this exact fingerprint for generation and embeddings and
continues accepting the prior builds for those modes. Worker readiness and
Memory V1 validation still run. The predecessor was exercised on MI50/Vulkan
and MI100/ROCm. The corrective build has a compiled/linked Vulkan plugin;
this does not establish real-device qualification. The discovery audit, text Decision audit,
and load-log telemetry carry their own prior fingerprints. Application tests
exercise startup, Memory V1 and exact admission with a stub worker.

## Backend overrides

The native backend applies these defaults. Put only the variables needed
for a comparison in the daemon environment before starting the worker.
For systemd, use an `Environment=` directive in a service drop-in and
restart the daemon after `systemctl daemon-reload`.

| Optimization | Default on this build | Disable |
| --- | --- | --- |
| Inkling Vulkan fusions and decode views | `all-v3` where eligible | See the [Inkling recipe](inkling2-mini.md#vulkan-profile-and-overrides) |
| Vulkan N-first dense MMQ | Eligible quantizations on AMD GCN with Shaderc | `GGML_VK_DISABLE_MMQ_N_FIRST=1` |
| Vulkan command buffer replay | Eligible Vulkan graphs | `GGML_VK_DISABLE_GRAPH_REPLAY=1` |
| CUDA HC-post/RMSNorm fusion | Matching patterns on `sm_60` | `GGML_CUDA_ENABLE_FUSE_HC_POST_RMS_NORM=0` |

The Vulkan `DISABLE` switches check for presence. Remove them to restore
the defaults. These variables are inherited by workers independently of
the `LLAMA_ARG_*` inheritance option.

## Qualification on the installed runtime

Capture the actual device table for this fingerprint. The report retains
`review_required` until independent discovery evidence is reviewed.

```sh
PYTHONPATH=src python3 scripts/device-inventory.py \
  --expected-fingerprint b13368-74d45976d0 --output /tmp/tllama-b13368-devices
```

- Check that native chat `system_fingerprint` and the authenticated
  `/tllama/memory` `runtime_fingerprint` agree with `--version`. Exercise
  Inkling chat, streaming and structured output, plus a short chat and an
  embedding request on the normal model set.
- On Vulkan, use the [physical-layer Inkling recipe](inkling2-mini.md) and
  check weight storage and placement through multiple loop visits. The
  [Memory V1 smoke](native-memory.md) can require known weight storage.
- On P100, compare the same Qwen3.5 model with embedded MTP and with a
  standalone MTP GGUF, plus a baseline without speculation. Include
  `GGML_CUDA_CONVERT_SCRATCH=1` in the scratch-enabled check. The corrective
  build is not yet qualified on physical P100 hardware. When all allocations and assignments are known, expect
  `placement.status` and `weight_storage.status` to be `known`. The external
  head has its own model owner with role `mtp`. Its placement describes the
  loaded head, with trunk layers accounted for by the main model.
- On ROCm 10.2, confirm the `.3-1` HIP plugin loads and runs inference.
- Exercise text Decision separately with the exact fingerprint using the
  [Decision API smoke](../scripts/decision-api-smoke.md). Review its own
  contract evidence before adding the build to the Decision audit list.

The native build accepts Qwen4 `qwen4exp`, exposes the `draft-dflash2` flag,
and has a MoE cache controlled by `--moe-cache-mib` and
`--moe-cache-cpu-share`, with size 0 MiB by default. Qwen4 loads, compatible
DFlash 2 pairs and MoE cache sizing each need their own model or hardware
checks. Chat reasoning budgets are described in [Thinking controls](thinking-controls.md).
