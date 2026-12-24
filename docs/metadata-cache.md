# Metadata Cache

TLlama uses a persistent JSON metadata cache for GGUF model metadata.

The cache exists because reading metadata from large GGUF model files can be slow, especially on large models, network storage, or slower disks.

The goal is simple:

```text
First metadata scan: may be slow
Next listing/show calls: fast
Next listing/show after restart: still fast
```

---

## Why Metadata Cache Exists

Metadata is used for listing, admission and request preparation. `/api/ps`
uses the already-admitted generation snapshot; polling does not rescan GGUFs.
Consumers include:

- `/api/tags`
- `/api/show`
- `/api/ps`
- prompt template handling
- reasoning format detection
- Ollama-compatible model details
- OpenAI-compatible model handling

Earlier metadata discovery could use:

```python
Llama(model_path=model_path, vocab_only=True, verbose=False)
```

That approach is fast for some models, but it can hang or fail for some architectures.

TLlama now reads metadata directly from GGUF files and stores the normalized result in a persistent JSON cache.

---

## Cache Location

The metadata cache is stored under the model repository root:

```text
<TLLAMA_MODELS>/.tllama/metadata-cache/
```

Example:

```text
/var/lib/tllama/models/.tllama/metadata-cache/
```

Each GGUF weight file has a cache entry; definitions sharing that file reuse
its header metadata. Definition-specific overrides and template provenance
are applied to a fresh result, not written into the shared GGUF cache.

The cache file name is derived from the resolved model path relative to the repository root, using `/` separators. The stored fingerprint uses the same relative path, so different mount points share one entry.

Example:

```text
/var/lib/tllama/models/.tllama/metadata-cache/03db1a2600145898458d5ccbf09bbd3bdbe9a995a2a530a6738b400f59f77e0d.json
```

The hash-like file name is not intended to be human-readable. The JSON content contains the actual model path and metadata.

---

## What Is Cached

The cache stores normalized metadata and scalar GGUF header fields used by
TLlama. Verbose arrays and tensor inventories are read on demand and are not
persisted. Schema 10 lazily refreshes older header entries; valid independent
content digests remain reusable.

Illustrative header-cache document (current header schema 10, independent digest
schema 2, cache envelope 2):

```json
{
  "cache_format_version": 2,
  "schema_version": 10,
  "created_at": "2026-04-26T02:20:27.679666+00:00",
  "model": {
    "name": "unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M",
    "path": "data/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/weights.gguf",
    "size": 2740937888
  },
  "metadata": {
    "arch": "qwen35",
    "params": 0,
    "parameter_size": "4B",
    "size_label": "4B",
    "bits": "Q4_K_M",
    "template": "...",
    "context_length": 262144,
    "display_name": "Qwen3.5-4B",
    "metadata_raw": {
      "general.architecture": "qwen35",
      "general.file_type": 15,
      "general.size_label": "4B"
    }
  }
}
```

The exact fields may change as the cache schema evolves.

---

## Cache Validation

TLlama validates cache entries using a lightweight file fingerprint:

```text
schema_version
cache_format_version
repository-relative model path
file size
cache-file mtime_ns == model-file mtime_ns
```

If any of these values no longer match, the cache entry is ignored and regenerated.

The JSON model object contains no `mtime_ns`. After writing a cache document,
TLlama sets the temporary cache file's modification time to the captured model
mtime and then publishes it atomically. Readers compare the model's mtime with
the mtime of the open cache inode, using exact integer nanoseconds without a
tolerance. The timestamp belongs to the scanned model snapshot, even if a
delayed write happens after the model has changed.

This means the cache is automatically invalidated when:

- the model file is replaced,
- the model file is updated,
- the model file size changes,
- the model modification time changes,
- the cache schema version changes.

Header extraction reads GGUF metadata without loading inference weights.
Content SHA-256 is a separate persistent digest cache: a cold listing/show may
compute it when no valid digest is available, which can read the entire file.
A verified download/upload digest can seed that cache. Header schema changes
do not invalidate valid content digests.

### Cache format version

`cache_format_version = 2` identifies the file-timestamp layout for both
metadata and digest caches, independently of their payload schema versions.
Records in the previous layout are ignored and regenerated on first use,
including a one-time full-file SHA-256 calculation for each uncached model.
New JSON records contain no model timestamp. Copying or backing up cache files
must preserve their modification times to keep them valid.

---

## When Cache Is Created

Metadata cache can be created in several situations.

### During model listing

When `ollama list` or `/api/tags` needs metadata for a model and no valid cache exists, TLlama creates it lazily.

Example:

```bash
OLLAMA_HOST=127.0.0.1:54800 ollama list
```

The first listing after adding large models may be slower. Later listings should be fast.

Concurrent cache misses in the same daemon share one header lookup/scan for
each repository-relative GGUF path, size and nanosecond timestamp. This also
covers model definitions sharing weights, model details and native worker
admission. Different files can be read independently. A failed scan can be
retried; an edited file is checked against its new fingerprint. This does not
change the cache schema or require a cache reset.

A cold request still has to wait for the missing header data. The coordination
is per daemon, not across multiple daemons sharing a repository, and does not
deduplicate verbose show inspections or full-file content hashing.

### During model details

When `ollama show` or `/api/show` is called for a model without a valid cache, TLlama creates the cache.

Example:

```bash
OLLAMA_HOST=127.0.0.1:54800 ollama show MODEL
```

### After model pull

When a model is downloaded through TLlama's pull workflow, TLlama creates metadata cache for the downloaded file.

This avoids paying the metadata scan cost during the first later listing.

### After manual Local model copy

If a GGUF file is copied manually into the `Local` repository area, TLlama creates metadata cache when the model is first listed or shown.

---

## In-Memory Cache vs Persistent Cache

TLlama uses two metadata cache layers:

```text
1. In-memory cache
2. Persistent JSON cache
```

### In-memory cache

The in-memory cache is fastest, but it only lives while TLlama is running.

It is controlled by:

```bash
export TLLAMA_METADATA_CACHE_TTL=18000
```

### Persistent JSON cache

The persistent JSON cache survives restarts.

It is stored under:

```text
<TLLAMA_MODELS>/.tllama/metadata-cache/
```

After the persistent cache exists, model listing can be fast even after restarting TLlama.

---

## Scan Duration

First-time metadata scanning of large GGUF files can be slow.

The scan time depends on:

- model file size,
- disk speed,
- network storage speed,
- operating system cache,
- GGUF reader behavior.

On fast NVMe storage, a large model may take seconds to scan. On network storage, a large model can take much longer.

A scan is therefore never cut short by a timeout: one that is abandoned leaves no cache entry behind, so the next request pays the same cost again. The wait happens once per file, and every later read comes from the cache.

---

## Removing the Cache

It is safe to remove the metadata cache.

```bash
rm -rf /var/lib/tllama/models/.tllama/metadata-cache
```

TLlama will recreate cache files on demand.

This can be useful after:

- changing metadata parsing code,
- changing cache schema,
- debugging model discovery,
- moving models manually.

---

## Inspecting Cache Files

Cache files are plain JSON.

Example:

```bash
python -m json.tool /var/lib/tllama/models/.tllama/metadata-cache/CACHE_FILE.json | less
```

Useful fields to inspect:

```text
schema_version
cache_format_version
model.name
model.path
model.size
metadata.arch
metadata.parameter_size
metadata.bits
metadata.context_length
metadata.template
```

---

## Troubleshooting

### First `ollama list` is slow

This is expected if metadata cache does not exist yet.

The first scan may read metadata from each GGUF file. Later calls should be fast.

### `ollama list` is slow after every restart

Check whether persistent cache files are being created:

```bash
find /var/lib/tllama/models/.tllama/metadata-cache -type f -name '*.json' | head
```

If no files are created, check permissions on the model directory.

### Cache does not update after replacing a model

Check the model file size and modification time.

TLlama invalidates cache using file size and exact equality of model/cache
modification times. If a file is replaced while preserving both size and
modification time at the filesystem's visible precision, TLlama may not detect
the change. Touching or copying a cache without preserving its mtime also
invalidates it, even when the JSON bytes are unchanged.

This is unusual in normal workflows.

### Cache contains old fields after a code update

Header schema changes normally refresh stale entries automatically, preserving
valid independent digest entries. If manual rebuilding is needed, removing the
whole directory also discards digest caches and may require full-file hashing:


```bash
rm -rf /var/lib/tllama/models/.tllama/metadata-cache
```

Then restart TLlama or call `ollama list` again.

---

## Design Notes

The metadata cache intentionally uses JSON instead of a binary format.

Reasons:

- easy to inspect manually,
- easy to debug,
- stable enough for small metadata payloads,
- safe compared to pickle,
- simple schema versioning,
- easy atomic writes through temporary files and replace.

The cache is not a substitute for the model file. It only stores small metadata needed by TLlama.

---

## Shared Repositories and Mount Points

Model listings are rebuilt from TOML definitions on every request. The cache
stores header metadata and content digests; it does not register models.

Cache identity is relative to the repository containing
`.tllama/metadata-cache/`. Moving that repository or mounting it at a different
path does not invalidate entries if file size and the model/cache modification
times still match. Repository symlinks are resolved; distinct relative weight paths remain
distinct. Files outside the repository are not cached here.

Old entries keyed by absolute paths are ignored. Headers and SHA-256 digests
are regenerated on first use, then reused at other mount points. Old cache
files are not converted or automatically removed. To avoid leaving unused
entries, stop the daemons and remove the cache directory before rebuilding it.
Upgrade all daemons sharing the repository to stop old versions creating
absolute keys.

Header and digest payload schema versions are unchanged by this path-format
change; their new filenames and relative fingerprints identify the new entries.

Shared cache files still require suitable filesystem/SMB permissions. This
change does not alter access modes, ACLs, mount caching or timestamp precision.
Each daemon retains its own temporary in-memory metadata cache, independently
of the persistent entries and the freshly scanned model list.

---

## Related Files

- `README.md`
- `docs/configuration.md`
- `docs/model-repositories.md`
- `docs/api-compatibility.md`
