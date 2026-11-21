# TLlama 1.6.2 — Inkling native compatibility

The baseline is published TLlama 1.6.1, confirmed by the maintainer as tested
and used on several machines. This small update prepares adoption of native
`1.0.0~dev+b12359.3-1` / **`b12359-924e776a15`**. The separately maintained
native project provides Inkling text/vision/loop graphs and its dedicated
reasoning/tool parser. Native source tree
`64e058a20fc583153486e8525c66fdb6cc7c832e` matches the CPU-tested handoff.

## Application changes

- Admit the exact new identity for reviewed generation/embedding, text Decision
  and device-discovery contracts, retaining their separate older audit sets.
- Keep strict identity, live protocols, typed parsing and Memory V1 checks;
  do not expand independent load-log certification or image Decision support.
- Qualify thinking controls for the exact original Mini template and preserve
  template effort `none` through native preprocessing. Boolean-only disabling
  would otherwise leave the template at its default 0.9.
- Document the pinned physical-layout IQ4_NL/projector recipe, chat/SSE/tools/
  image checks, package requirements and the text-only generate limitation.

The [runtime audit](runtime-audit-inkling2-mini.md) records source comparisons,
retained identities and limits. [The model recipe](inkling2-mini.md) distinguishes
structured chat from raw completion. Text-only generate is not part of initial
Mini support: its local renderer cannot handle this original training template
and its raw result lacks the native Inkling parser. Use chat for Mini text.

## Upgrade and package boundary

No repository conversion, model reimport or cache reset is required. Existing
model definitions, UDS transport and inference defaults remain as before.
The global native Debian floor remains `1.0.0~dev+b12359.1-1`; `.3-1` is the
recommended set and is required specifically for the Inkling recipe. Installed
native core/backend packages must match one another. Larger audio/SDK/API work
remains separate from 1.6.2.

The application version is read from distribution metadata; Debian changelog
sets `1.6.2-1`. Until a release tag exists, build Python candidates with
`SETUPTOOLS_SCM_PRETEND_VERSION_FOR_TLLAMA=1.6.2`. The maintainer's native rebuild
is separate; do not restart it as part of this Python update.

## Validation and release checkpoint

First run focused changes:

```sh
pytest -q tests/test_runtime_fingerprint.py tests/test_native_memory.py \
  tests/test_native_memory_api.py tests/test_device_inventory.py \
  tests/test_inkling2_mini.py tests/test_thinking_controls.py \
  tests/test_thinking_controls_native.py tests/test_native_requests.py
```

Then, once on the final candidate and normal maintainer environment:

```sh
pytest -q
pytest -q debian/tests/test_smoke_paths.py
debuild -us -uc -b
```

Record environment restrictions separately; owned TCP stubs verify application
IPC, not native model inference or production UDS. Test the actual built wheel
with its own metadata, then compare source/wheel/sdist version and contents.
Do not attribute 1.6.1 results to this release.

After the separate native rebuild, record signatures and installed fingerprint,
then representative Mini text/SSE/none/low/tool continuation/image runs through
native and TLlama; Memory V1, cancel/reuse/unload/reload; and short regressions
for the available Bolt, Qwen/Ornith, embedding, text Decision and MTP/DFlash pair.
Record actual activation/acceptance for speculation. Unavailable device/mode
combinations remain explicitly untested; a whole new hardware catalog is not
required. Tags/publication follow the maintainer's final checkpoint. This
source preparation publishes neither application nor native packages.
