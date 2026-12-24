# Repository format 2: implementation contract

The name codec, transactional data-group store, offline converter and ordinary
format-2 runtime are implemented. See [model-repositories.md](model-repositories.md)
for current usage and [the converter](../tools/README.md) for upgrades.
The [reservation layer](repository-reservations.md) now protects uploads and
download/publication jobs and worker generation snapshots across cooperating
daemons. Targeted physical reclamation and local `tllamad repo check` and
`tllamad repo prune`, `inspect` and `stats` are implemented.

## Definitions and data

Public model names remain unchanged. Their one/two/three components select
`Local`, `TLlama` and `HuggingFace` definition areas, respectively. A shared
codec maps each component to a readable portable filename. It escapes
`<>:"|?*%`, terminal dots/spaces and the initial character of a reserved Windows
basename. The actual filename includes `.toml` before encoding. Ordinary
Unicode, internal spaces and `+` remain literal. Percent escapes use uppercase
hexadecimal and decode exactly once. Paths inside TOML are literal physical
repository-relative POSIX paths, not URL-encoded logical names to decode.

Case/Unicode-normalization collisions must be rejected on every platform.
Normalization is only used for this conservative check, never to rewrite a
logical name. Encoded components are limited to 255 UTF-8 bytes and 255 UTF-16
code units; full path limits also depend on the repository root and host APIs.

Every complete group of weights lives under `data/<group-sha256>/`. A single
GGUF uses `weights.gguf`; shards use `weights-00001-of-NNNNN.gguf` and its
ordered siblings. A TOML references the first shard. Projectors and adapters
are independent groups so different models/quantizations can share them.

The directory hash of one file is its content SHA-256. Multiple files use the
existing versioned `tllama-gguf-shards-v1` canonical ordered-digest calculation
from model identity. Original filenames, source, aliases and TOML parameters
do not enter a data-group identity. Public model identity remains a separate
concept, combining these components with non-default parameters.

Group publication must validate complete GGUF headers and stable file hashes,
then publish atomically. Published groups are immutable. Merely calculating
paths is not validation or publication.

## Configured prefix and portable references

The manager and transactional store use one configured absolute prefix for
repository I/O, including definitions, data, caches, journals and reservations.
A relative configuration is anchored to the startup working directory once.
A symlink to the repository (or to its parent) keeps that configured spelling;
it does not produce a second identity for the same weights.

File change keys in manager RAM and definition snapshots use canonical
repository-relative paths, size and nanosecond mtime. Metadata/digest cache
documents and filenames retain their existing relative identities and schema
versions. This change needs no cache reset, repository conversion or weight
rehash. Standalone file-fingerprint callers outside the manager can still
capture an absolute path; cache writers accept both forms without replacing
the captured size or mtime with attributes from a newer file.

An enriched listing or metadata request can reuse a parsed TOML definition
within that request. Every reuse checks device/inode, size, nanosecond mtime
and ctime; a changed definition is reparsed. A parse is retained only after
its before/after attributes match. This state is local to one request and its
I/O threads, never shared between independent requests or persisted on disk.
Concurrent requests, errors and cancellation do not retain it in the manager.
Existing per-file error isolation and content-identity retry checks still apply.

Artifact inspection reuses the first shard's header within one group check;
the first shard's file revision is checked before/after inspection so a
concurrent replacement cannot hide behind that reuse. Projector capability
overrides consume the metadata that validated the projector. Size calculations
use one fresh inode inventory, counting hardlinks once without retaining file
stats between calls. Digest calculation freezes its local unique-file list
while preserving each role's ordered group identity.

Listing inventory and identity I/O threads are owned through cancellation:
the caller waits for the work to settle before returning cancellation and
releasing its request context. Publication, GC locks and reservation lifetimes
continue to use their existing transaction/ownership protocols.

Physical resolution remains necessary for containment checks and for freezing
native launch inputs before pinning/spawning. A separate physical root anchors
those checks; it is not the repository's general I/O prefix. Internal symlinks
are still rejected in managed publication/control directories. Do not retarget
the configured root symlink while a daemon is running; restart after changing
the root. Moving a stopped repository with its cache preserves valid entries.
The offline converter continues to resolve its root for its own stopped-world
safety checks; its plan/journal references remain relative and portable.

## Transition and ownership

Format 2 is explicitly recorded in `.tllama/repository.json`. The daemon has
one current format; it never infers encoding from `%HH` or automatically
converts an old store. Empty stores initialize automatically; populated unmarked
stores require the offline converter. Local files enter through `create`;
remote files through `pull`. Definition mutations and group publication use the
shared repository lock. `rebuildrepo` and physical-file-derived model naming
have been removed. Pulls stage complete groups privately, then register a
portable definition and source association; a repeated pull preserves edited
settings and stable aliases. No raw GGUF scan creates definitions.

The one-time converter is `tools/migrate-repository-v2.py`, outside the Python
wheel. Its Debian documentation installation is a separate packaging patch.
It preflights definitions/collisions,
defaults to a read-only plan, and applies only on explicit request with daemons
stopped. Preserve TOML comments, backups, file times and hard links; record a
recoverable migration journal. Move unreferenced weights without registering
new models. Remap `[llm].model`, `[mmproj].model` and `runtime.lora_path`.

Valid current metadata schema (10 in TLlama 2.0.0) and digest schema 2
caches can keep their payloads:
rewrite the relative `model.path`, rename the path-hashed cache entry and
preserve its file mtime matching the GGUF. Drop invalid entries individually.
Changing paths alone does not require a cache schema bump or rehashing.
Missing content digests require reading the weights once to address the group.
Migration must also accept repositories from releases older than 1.3.1;
upgrading through 1.3.1 first is not required. Reuse only independently valid,
recognized cache documents. Old/unknown schemas, legacy absolute-path or JSON
mtime formats, corrupt JSON and stale timestamps are cache misses, not reasons
to abort migration. Drop obsolete cache entries rather than carrying old cache
reader compatibility into the new runtime. A remotely claimed digest (source
`hf`) requires local measurement before content-addressed publication.

## Implemented data publication layer

`repository_store.prepare_group` validates complete ordered GGUF headers,
captures source signatures, and obtains actual local content hashes. Current
metadata payloads and locally measured digests may be reused from cache;
unrecognized caches are ignored. Preparation is read-only, including caches.

`RepositoryStore.publish` stages a whole group and atomically renames its
directory under `data/`. By default it copies into independent files and
verifies their bytes while copying. Trusted immutable repository-owned upload
or offline migration inputs may instead use `link_owned=True` to preserve
hard links without copying gigabytes. Inputs are not removed by publication:
the offline migration journal must own any subsequent source removal.
Source changes and incomplete, corrupt or symlinked existing groups are errors;
existing groups are verified and reused, never overwritten. Successful
publication warms the current metadata/digest caches at the final file paths.

The store uses an exclusive OS-backed `.tllama/repository.lock`, reentrant
within one store/thread and released on process exit. Windows uses a byte-range
lock; POSIX uses flock. The backing shared filesystem must honor locks across
all participating hosts. Locking a publication does not by itself implement
garbage collection. Definition transactions use this lock too; downloads,
uploads and worker snapshots hold OS-backed reservations. Physical deletion
consumes both definition references and these reservations atomically.

## Removal and maintenance

Ordinary `rm` deletes the definition and reclaims its now-unused groups,
including their shards and caches, without an extra flag. Protect all other
definitions, active/loading/retired workers and in-progress publications.
Coordinate mutations across all daemons sharing a store, not only tasks in
one Python process. If an unreadable definition prevents proving a group is
unused, keep the group and report the skipped cleanup. Apply the same targeted
cleanup after `create --force` or replacing a copy destination.

Retired candidates are durably recorded before definition mutation in
`.tllama/reclaim.json`. This is a retry queue, not an orphan inventory or a
deletion authorization. Every attempt rechecks all current TOMLs and pins.
Reserved groups remain queued; release and storage initialization retry them.
An interrupted unlink resumes using the complete canonical file list.
Groups still referenced by another definition leave the retry queue while
their files stay untouched, and are reconsidered only when that definition
is later removed/replaced.
Matching repository-owned upload hardlinks and path caches are removed with
the group. Independent upload copies, unrelated groups, download leftovers
and third-party caches require the separate maintenance policy.

Upgrade/restart every daemon sharing the repository before using a version
with physical reclamation. Older daemons and external readers without the
reservation protocol cannot be detected by filesystem locks.

The local daemon command `tllamad repo check` checks definitions, complete
groups, headers, caches, reservations and the deferred cleanup queue. Optional
`--hashes` independently verifies the content address of each valid group.
Checks never initialize storage, refresh caches, drain pending cleanup or
remove stale metadata. Full reads use a temporary reservation outside the
global lock, released without triggering GC. Concurrent changes are reported.
See [daemon commands](daemon.md#local-repository-integrity-check).

Whole-store [`tllamad repo prune`](repository-prune.md) defaults to a read-only
preview; `--apply` rechecks references and reservations under the repository lock
and removes complete valid orphan groups with their owned caches/upload aliases.
Local `inspect`/`stats` explain sharing, orphans, reservations and candidate
weight bytes without treating them as guaranteed freed disk space. See
[local inspection](daemon.md#local-repository-inspection-and-statistics).
Repository maintenance does not add public HTTP endpoints or client commands.
Public API expansion requires explicit prior agreement with the maintainer.

Basic `rm` must also work against Ollama: accept a successful empty HTTP
response, warn once per command on stderr that the server is probably Ollama,
preserve a successful exit status, and keep JSON stdout parseable. An empty
response is a clue, not server identification. Nonempty malformed responses
and HTTP failures remain errors.
