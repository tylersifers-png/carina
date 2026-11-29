# SEC original-filing archive

## Scope and authority

`sec-filings` captures an exact, caller-selected list of financial filing
accessions. Carina does not select issuers, forms, dates, or index membership.
Capture and build never promote the candidate.

The bounded Stage 2 archive retains:

- the accession directory `index.json` and its complete discovery metadata;
- the complete submission text file;
- the submissions-designated primary 10-K, 10-Q, amendment, or accepted legacy
  variant;
- filing-specific XBRL instance/schema, presentation, calculation, definition,
  and label files identified by `EX-101.*` types and known filenames; and
- directly referenced `xbrl.sec.gov` taxonomy entry points.

Every excluded directory item remains in `filing_components.parquet`. The
collector does not fetch unrelated exhibits, agreements, images, or ordinary
attachments. External XBRL.org/FASB resources and deeper shared taxonomy
dependencies are inventoried in `dependencies.parquet` when they are not
captured.

The implementation follows the SEC's documented accession-directory layout and
complete submission paths:
<https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data>.
The distinction between standard API facts and filing-specific custom
taxonomies follows:
<https://www.sec.gov/search-filings/edgar-application-programming-interfaces>
and the EDGAR XBRL Guide.

## Acquisition methods

The pilot measures three viable methods:

1. **Individual components.** Lowest relevant storage and easiest offline
   parsing, but the most requests and a greater risk of omitting a component.
2. **Complete submission text.** Two requests per accession when combined with
   the directory index and complete original dissemination, but SGML extraction
   is more complex and SEC-generated extracted instances may be absent.
3. **Hybrid.** Complete submission plus individual primary/XBRL files. This is
   the easiest to validate and the most expensive because content is duplicated.

SEC Company Facts and submissions bulk ZIPs reduce Stage 1 request counts, but
they do not contain original filing documents. Daily feeds and oldloads contain
complete disseminations but overcapture unrelated issuers and require date-based
SGML filtering. The Financial Statement Data Sets are compact derived data, not
a source-faithful substitute for filings, footnotes, MD&A, or custom dimensions.

## Reproducibility and validation

Raw bytes use deterministic gzip objects addressed by the SHA-256 of the
uncompressed payload. The manifest binds the exact filing plan, every object and
table, code hashes, and runtime versions. Attempt receipts and timestamps remain
hash-bound to each retrieval. Runs resume by source key and URL.

The build emits:

- `documents.parquet`
- `attempts.parquet`
- `filings.parquet`
- `filing_components.parquet`
- `dependencies.parquet`
- `offline_validation.parquet`
- `coverage.json`
- `acquisition_comparison.json`
- `plan.json` and `manifest.json`

Offline validation is deliberately limited. It demonstrates that retained bytes
can expose statement headings, footnotes, MD&A, custom extension concepts,
contexts, dimensions, segments, and linkbases. It does not claim successful
financial-statement normalization.

## Bounds

One plan may contain at most 50 accessions and is bound to a caller-approved
collection task. The task—not a run ID or implementation-specific plan hash—owns
the request and storage ceilings. Every retry is atomically charged before the
outbound attempt. Concurrent runs share one SQLite ledger, budget exhaustion is
resumable, and an increase requires a decision chained to the prior decision
hash. Run names, code versions, ordering, and incidental plan fields cannot reset
the ceiling.

Archived URL/hash-bound objects are reusable without consuming another request.
Candidates export the immutable budget audit; the mutable ledger remains
execution state in the caller-provided data root.

```text
carina sec-filings plan --run-id ID --filing-plan PLAN.json
carina sec-filings capture --run-id ID
carina sec-filings build --run-id ID
carina sec-filings verify DATA/runs/sec-filings/ID/candidate
```
