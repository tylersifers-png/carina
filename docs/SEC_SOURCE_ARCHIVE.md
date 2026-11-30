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
