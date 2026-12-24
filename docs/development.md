# Development

The [documentation index](../TOC.md) links current contracts, and the
[feature source audit](feature-source-audit.md) records the source/version
boundaries behind public feature and hardware comparisons.

TLlama's Python application manages private native `tllama-server` workers.
The native runtime is developed and packaged separately; a Python
`llama-cpp-python` build is not required.

## Checkout and dependencies

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e '.[test,huggingface]'
python -m compileall -q src
pytest -q
```

The `huggingface` extra is optional outside pull tests/workflows. The client
REPL uses prompt_toolkit 3.0.51 or newer. Use a pytest-asyncio version compatible
with the installed pytest/Python, especially when treating resource warnings
as errors. Test-only native worker fakes let most tests run without GPU
hardware or real weights.

## Local daemon

```sh
python -m tllama.daemon --no-config --models-dir ./models \
  --runtime-path /absolute/path/to/tllama-server --log-level debug
python -m tllama list
python -m tllama run MODEL --verbose
```

Or select a server file with `--config PATH`; inspect with `--check-config`
and `--print-config` before starting. Relative paths use CWD. Details are in
[daemon.md](daemon.md). Development `--reload` replays the configuration in
replacement processes; it is not live model/config hot-reloading.

## Focused verification

For daemon configuration, startup and logging:

```sh
pytest -W error -q tests/test_daemon_config.py tests/test_daemon_cli.py \
  tests/test_cli_entry_points.py tests/test_config_from_env.py \
  tests/test_server_logging.py tests/test_cors.py
```

The daemon subprocess tests exercise normal and Uvicorn reload-process startup
with a separate model store, source precedence, CORS, and shutdown. Inspection
tests block imports of application/inference dependencies and assert no storage
creation. Run the full suite after changes affecting shared configuration or
stream ownership.

For imports and model management:

```sh
pytest -W error -q tests/test_model_create.py tests/test_model_copy.py \
  tests/test_model_uploads.py tests/test_client_mutations.py
```

Use the supplied [systemd instructions](systemd.md) to verify the unit on a real
host. `systemd-analyze verify` checks syntax/dependencies when the referenced
executable is installed; it does not exercise service permissions or GPU access.

## Models and caches

A copied GGUF needs a TOML definition before it can be listed/loaded.
Prefer the client import workflow:

```toml
[llm]
from = "./model.gguf"
```

```sh
tllama create my-model -f model.toml
tllama show my-model
tllama run my-model "Say hello."
```

Existing repositories require the stopped, offline
[format-2 converter](../tools/README.md). Local additions use `create`; raw GGUF
files in branches are no longer an import. See [model repositories](model-repositories.md).

To evaluate metadata caching, compare the first and repeated `tllama list`,
then repeat after a daemon restart. Use an isolated development model store
for destructive cache experiments. Replacing/touching a GGUF changes its
fingerprint and invalidates cached metadata/digests; a definition-only change
does not require rehashing shared weight bytes.

## Native and hardware smoke tests

The scripts in `scripts/` complement unit tests. Read each script's help and
adjacent Markdown before running; they need explicit runtime/model paths and
some consume substantial device memory. Use independent evidence directories.

| Area | Entry points |
| --- | --- |
| Worker configuration | `worker-config.py`, `worker-smoke.py` |
| Lifecycle and memory | `manager-smoke.py`, `memory-smoke.py` |
| Public API and tools | `api-smoke.py`, `tools-api-smoke.py` |
| Vision and embeddings | `vision-smoke.py`, `embeddings-api-smoke.py` |
| Decision heads | `decision-api-smoke.py` |
| MTP | `mtp-smoke.py` |
| Devices | `device-inventory.py` |

CPU/Vulkan tests and evidence do not certify CUDA/ROCm/Metal on untested hosts.
When comparing behavior with upstream native inference, retain the actual
runtime fingerprint, model definition, request, output and hardware details.
Keep upstream behavior such as `num_predict=0` unchanged pending the agreed
upstream report.

## Code and patch workflow

Use small, independently reviewable Conventional Commit changes (`fix:`,
`feat:`, `test:`, `docs:`). Keep code comments and commit messages in English.
Keep configuration, request validation, native serialization and response
ownership contracts explicit. Log through module loggers; let entry points
configure handlers. Do not execute client/model tool calls.

## Keep documentation in sync

For each user-visible change, update the affected current guide, examples,
CLI help/man pages where applicable and the release changelog. Search other
guides for obsolete restrictions, defaults and descriptions of the same
feature; replace contradictory text rather than merely adding a new paragraph.
Update [README](../README.md) and [features/comparison](features.md) when a
change adds a practical advantage over the reviewed Ollama or llama.cpp
interfaces. Attribute native features to their source, link comparison
evidence in the [feature audit](feature-source-audit.md), and date the review.
Distinguish implemented/protocol-tested features from native/HW/SDK
qualification and planned work. Preserve historical checkpoint evidence.

Before a release, check current route inventory, configuration precedence,
commands, examples, compatibility restrictions and local documentation links
against the source. Keep packaging/runtime pins aligned with the actual
release. This is a review requirement, not a claim that documentation is
automatically generated or exhaustively tested.

## Release changelog and builds

[CHANGELOG.md](../CHANGELOG.md) summarizes user-visible changes from Git, with
upgrade notes and release tag links. Keep implementation-only commits in the
Git history rather than copying every subject into the release summary. For a
review of the next release after 1.0.0:

```sh
git log --reverse --no-merges --format='%h %s' v1.0.0..HEAD
git diff --stat v1.0.0..HEAD
```

For subsequent releases, replace `v1.0.0` with the previous release tag. A full
text export, including commit bodies, can be generated separately when needed:

```sh
git log --reverse --no-merges --format='%h %cs %s%n%b' v1.0.0..HEAD > git-changelog.txt
```

Before tagging, update the upstream changelog and `debian/changelog`, run the
full pytest suite, and review the version in the release artifacts. Native
worker process tests need Unix-domain socket support; most tests do not need
GPU hardware. The [Debian package notes](../debian/README.Debian) describe the
offline package smoke and version handling. Build the Python wheel/source
archive from the final release tag so setuptools-scm derives the intended
version; Debian builds derive it from `debian/changelog`.

The [1.0.0 documentation review](https://github.com/ByCzech/TLlama/blob/59c607a0b313096b659791903fe44d61fca0ea75/docs/release-review-100.md) is a historical record,
not the current release checklist. Personal planning/handoff Markdown lives
outside the Git repository.
