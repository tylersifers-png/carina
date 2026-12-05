# SEC source archive

## Contract

Carina preserves complete SEC issuer responses in a dataset separate from the
curated company tables. The caller supplies a reviewed
`carina-sec-issuer-plan-1.0`; Carina does not infer index membership, issuer
continuity, or collection eligibility.

Stage 1 captures:

- the complete Company Facts JSON response, including every standard-taxonomy,
  entity-wide concept, unit, observation, and period returned by that API;
- the complete current submissions response; and
- every historical submissions index named by that response.

Original filing documents and filing-specific XBRL components are deliberately
out of scope until the filing-archive stage.

The SEC Company Facts API does not aggregate filer-created custom taxonomy
concepts or facts that do not apply to the entire filing entity. Preserving the
complete response therefore means preserving every concept the API returns—not
every concept reported in the underlying filings. Filing-specific custom
concepts, dimensions, linkbases, statements, and footnotes require the original
filing archive.

## Storage and identity

The caller's data root owns `staged/sec-source/`. Raw response bytes are gzip
compressed deterministically and stored at
`objects/sha256/<prefix>/<uncompressed-sha256>.json.gz`. The SHA-256 is over the
exact response bytes, so decompression reproduces the source byte for byte.
Unchanged content reuses one object; every successful retrieval still creates a
retrieval row. Changed content creates another immutable object and neither
version overwrites the other.

`retrievals.parquet` binds issuer ID, ten-digit CIK, source URL and kind,
timestamps, content type, sizes, HTTP metadata, source hash, run ID, and the
attempt-audit hash. `manifest.json` binds every archive file, the exact issuer
plan, capture/build code files, lineage, and relevant runtime versions.
`coverage.json` reports archive counts and sizes.

`attempts.parquet` retains the complete per-request attempt receipts, including
retry and failure metadata, and is hash-bound to each retrieval row.

`filing_index.parquet` projects accession discovery metadata from both current
and historical submissions responses, including form, filing/report dates,
acceptance timestamp, primary document, XBRL flags, and exact source lineage.
It is an index into the raw objects, not evidence that the original filing or all
of its components have been archived. Coverage reports that distinction.

Runs are resumable under `runs/sec-source/<run-id>/`. `capture` and `build` never
promote. `promote` is a separate explicit action. Drive synchronization is also
separate:

```text
carina sec-source estimate --issuer-plan PLAN.json
carina sec-source plan --run-id ID --issuer-plan PLAN.json
carina sec-source capture --run-id ID
carina sec-source build --run-id ID
carina sec-source verify DATA/runs/sec-source/ID/candidate
carina sec-source promote --run-id ID
carina sync status|pull|push sec-source
```

The archive and curated company dataset have independent manifests and sync
heads. Promoting the company dataset cannot delete the only archived raw copy.

## Shared-object-store migration candidate

`carina.object_store.SharedObjectStore` is the generic storage primitive for a
future migration from run-local object copies to one caller-owned store. It keys
the canonical path only by the SHA-256 of exact uncompressed bytes, writes
deterministic gzip through an atomic replacement while holding a process-safe
store lock, verifies existing bytes before reuse, and rejects symbolic links.
Legacy gzip objects can be imported only when their decompressed bytes match the
expected hash. Imports are ordinary copies: the module creates neither hard
links nor symbolic links and never removes the legacy source.

The primitive intentionally does not choose a data root, rewrite a manifest, or
change receipt and vintage records. Existing archives retain their current
layout and verification behavior until the caller separately authorizes a
migration, validates a resolver against all accepted manifests, and authorizes
cutover. Installing Carina therefore creates no store and performs no migration.

For offline evaluation, export a metadata-only Stage 1 candidate and verify it
with an explicitly supplied shared store:

```text
carina sec-source export-shared-candidate LEGACY NEW --shared-root SHARED
carina sec-source verify NEW --shared-root SHARED
```

Use separate paths for the legacy archive, new candidate, and store. The export
keeps the original manifest, retrievals, attempts, and other metadata byte for
byte. Verification resolves the manifest's object entries from the shared store
and checks their original compressed hashes as well as the source payloads.
An export with incompatible gzip packaging fails without changing the original.
The metadata candidate and store must be backed up together. This offline
format is for evaluation, outside the staged promotion and Drive sync commands.

For new budgeted development runs, set `"shared_objects": true` alongside
`collection_task` in the issuer plan. Use the task ID as the run ID. Capture
writes payloads under `DATA/sec-source-payloads/` and records each retrieval
in the run state. Builds keep only metadata in the candidate and bind the shared
payloads through their manifest. Verify the candidate with
`--shared-root DATA/sec-source-payloads`. Back up the store, candidate, run
state, and request ledger together while capture is idle. The shared layout
requires an explicit migration for existing staged archives.

To validate incremental capture, add a `refresh_baseline` to a new shared
issuer plan with its candidate `path` relative to the data root,
`manifest_sha256`, and `reconcile_after_days`. Capture scans submissions
first, reuses a verified index when its descriptor is unchanged, and inspects
changed indexes before deciding whether to refresh Company Facts. Changed
financial filing metadata, changed index bytes, or the reconciliation interval
trigger a refresh. Candidate manifests retain the baseline lineage and original
retrievals. Reuse decisions reference prior receipt IDs.

For an approval covering multiple batches, supply the same
`collection_scope_ciks` allowlist and `collection_task` in each batch plan.
The scope hash binds the entire sorted allowlist and each run's eligible CIKs
must be a subset. Run IDs identify individual batches. Keep all batches in
the same data root so the SQLite ledger charges every request and reserves
compressed bytes before publishing a new object. Identical objects reserve
space once per task. An interrupted write keeps its reservation, and a
completed run freezes its budget audit so a later batch cannot change its
candidate on replay.

Callers of the Python `capture`, `build`, and `verify` APIs can supply the
same read-only `legacy_objects` mapping of uncompressed SHA-256 values to
absolute paths of retained gzip objects. The shared store prefers its
canonical object and resolves a matching legacy object in place on a miss.
The candidate still binds the gzip bytes through its manifest. Keep the
mapping and referenced objects available for verification. The task's
compressed-byte allowance is reserved only for newly written payloads.

## Point-in-time boundary

A retrieval timestamp proves when Carina obtained a response. It does not prove
that every observation in today's Company Facts response was available at an
earlier date. Historical research must use filing acceptance time and a specific
reporting version, preserve amendments/restatements, and flag missing historical
availability rather than backdating current API content.

## Bounds and access

Collection uses the declared SEC User-Agent, a minimum 100 ms request interval,
bounded retries from the existing SEC client, a 64 MiB per-response limit, and a
512 MiB per-run raw limit. The process remains suitable for local execution when
hosted runners cannot reach SEC endpoints.
