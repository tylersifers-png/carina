# Carina

Carina handles data ingestion up to staged parquet datasets. It covers source
capture, normalization, validation, quality flags, staging and promotion. It stores
no data and makes no decisions about data. The caller passes in both the data and
the decisions.

## Status

Version 0.7.0 maintains five datasets:

- **company**: daily market bars from Yahoo Finance for selected companies and
  benchmarks, and selected SEC companyfacts;
- **index**: daily bars of the benchmark series alone, with every revision kept. It is
  refreshed apart from the companies, so a company series that fails its checks never
  holds back the benchmarks, and each benchmark promotes or fails on its own;
- **SEC source archive**: complete, immutable issuer-level Company Facts and
  submissions responses, including referenced historical submission indexes;
- **index membership evidence**: bounded captures of configured official public
  index-announcement archives and newly discovered announcement pages, kept as
  unreviewed evidence (Carina makes no membership decision); and
- **macro**: FRED series (with a Federal Reserve download fallback), FINRA margin
  statistics and the Treasury par yield curve, with every revision kept.

The [SEC source archive](docs/SEC_SOURCE_ARCHIVE.md) is independent of the
curated company tables: it preserves complete responses for reproducible future
extraction while the existing company dataset continues to expose selected,
validated metrics. The bounded [original-filing archive](docs/SEC_FILING_ARCHIVE.md)
extends that raw layer with accession indexes, complete submissions, primary
financial documents, filing XBRL components, and explicit dependency coverage.

`object_store` provides the migration-safe primitive for a caller-owned shared
raw-object store: exact uncompressed payload bytes select one deterministic-gzip
object, concurrent writers serialize atomic creation, and legacy objects can be
verified and copied without altering their receipts or run metadata. Adoption is
explicit; existing run-local archives remain readable and no migration or
deletion occurs merely by installing this version.

Version 0.3.0 adds a resumable SEC financial refresh intended for a machine
that can reach `data.sec.gov`. The manually started workflow in `.github/workflows/refresh.yml`
is a backup that refreshes the macro series and, optionally, the market bars, then pushes
the datasets to Drive; it has no schedule, so it never overlaps a scheduled local refresh.
Hosted workflows do not refresh SEC financial facts.

Planned next:

- partitioning for intraday (minute) data;
- adapters for further public, proprietary and inbox sources.

## Use

```bash
make setup          # Python 3.12 virtual environment with uv
make test
carina --help
```

Every command reads two directories, set by flags or environment variables:

| Flag | Variable | Holds |
| --- | --- | --- |
| `--data` | `CARINA_DATA` | `staged/company/`, `staged/index/`, `staged/index-membership-evidence/`, `staged/macro/`, `staged/sec-source/`, `runs/`, `receipts/` |
| `--decisions` | `CARINA_DECISIONS` | `collection.json`, `thresholds.json`, `reviews.json` |

The decision files:

- `collection.json`: what to collect. Companies (symbol, CIK, name, sector,
  accounting profile, first requested date, and an optional `market_refresh_active`
  flag), benchmarks, configured public index-announcement sources
  (`index_membership_sources`), and the `macro` plan. A company without the flag is
  refreshed, as before; `false` keeps its history but stops extending its market
  series.
- `thresholds.json`: limits for the `financial` and `market` checks.
- `reviews.json`: `fact_quarantines`, `financial_acknowledgements`,
  `market_acknowledgements` and `market_events`.

```bash
carina --data DIR --decisions DIR refresh market   # stops for review with exit status 2
carina --data DIR refresh market --run-id ID --report   # the run's review as JSON; fetches nothing
carina --data DIR --decisions DIR refresh market --run-id ID --exclude A B --accept FILE
carina --data DIR --decisions DIR refresh sec      # scans submissions, fetches facts only when needed
carina --data DIR --decisions DIR macro refresh
carina --data DIR --decisions DIR index import-company  # once: seed from the company dataset's benchmark bars
carina --data DIR --decisions DIR index refresh    # exit 1 names any benchmark that failed; the rest promote
carina --data DIR index verify
carina --data DIR --decisions DIR index-membership capture --run-id scan-ID
carina --data DIR index-membership verify
carina --data DIR --decisions DIR sec-source plan --run-id ID --issuer-plan PLAN.json
carina --data DIR --decisions DIR sec-source capture --run-id ID
carina --data DIR --decisions DIR sec-source build --run-id ID
carina --data DIR --decisions DIR sec-filings plan --run-id ID --filing-plan PLAN.json
carina --data DIR --decisions DIR sec-filings capture --run-id ID
carina --data DIR --decisions DIR sec-filings build --run-id ID
carina sec-taxonomy propose STAGE2_CANDIDATE proposal.json
carina sec-normalize build STAGE2_CANDIDATE OUTPUT
carina --data DIR verify
carina sync push company --drive-root-id ID        # fast-forward only (also macro, index, sec-source)
carina export staged/macro --out DIR --limit 1000  # parquet to CSV for scratch analysis
carina export staged/company/daily_bars --out DIR --query "SELECT ... FROM daily_bars WHERE ..."
```

A stopped market refresh can be resolved by a reviewer's decision instead of
interactive commands. `--exclude` drops companies from the run in progress (repeating
it is harmless). `--accept FILE` replaces `--yes`: the file
(`{"schema": "carina-refresh-acceptance-1.0", "run_id": ..., "replacements": {"SYMBOL": "<sha256>"}}`)
names the exact full-history capture approved for each replacement, by the
`capture_sha256` that `--report` shows. The run promotes only when every replacement
matches and nothing else needs review; otherwise it stops with `ACCEPTANCE_MISMATCH`.

`carina export` writes each parquet file or dataset folder as `NAME.csv` plus
`NAME.schema.json` (column types, row counts, sizes and SHA-256 of each part). Dates
and timestamps are ISO 8601, decimals and integers are exact, nested values are JSON
text. Options: `--columns`, `--limit` (first N rows), `--max-mb` (split into parts)
and `--overwrite`. A folder must hold files of one schema; export mixed folders as
separate files or subfolders. The sources are never changed.

`--query SQL` (or `--query-file FILE`) exports the result of one SELECT instead. The
sources are DuckDB views named after them (`daily_bars`; a single source is also
`data`), and the result is written as `query.csv` unless `--name` says otherwise.
Rows come back in no fixed order unless the query says `ORDER BY`. The query runs in
memory and can read only the source files; it cannot write files, attach databases,
install extensions or change settings. The schema file records the query text.

Drive access uses `GOOGLE_SERVICE_ACCOUNT_JSON` when set, otherwise
`GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET` and `GOOGLE_REFRESH_TOKEN`. A service
account cannot create files in a personal Google Drive, only update existing ones.
SEC refreshes require `SEC_CONTACT_EMAIL`; it is included in the declared
User-Agent for fair-access identification and is not retained in datasets or
receipts.

## Layout

| Module | Role |
| --- | --- |
| `dataset` | Company dataset format: Hive-partitioned parquet, a manifest with per-file hashes and lineage, verified promotion |
| `refresh`, `sec_refresh` | Resumable market and SEC refreshes: plan, collect, inspect, build, verify, promote |
| `sec_source` | Complete issuer-level SEC source preservation, historical submissions discovery, content-addressed objects and capture vintages |
| `sec_filings` | Bounded original-filing, XBRL-component and dependency preservation with offline source validation |
| `sec_taxonomy` | Plans and verifies immutable version-specific XBRL taxonomy dependencies without making collection decisions |
| `index_membership` | Bounded capture of configured official announcement archives; records source evidence but makes no membership decision |
| `object_store` | Shared immutable content-addressed source objects with atomic writes and legacy import verification |
| `financial_normalization` | Offline issuer-level filing fact and statement normalization with reporting-version and availability evidence |
| `store`, `updates` | Capture, build and verify; selective expansion |
| `fundamentals`, `registry`, `profiles` | SEC fact normalization, company identity, accounting profiles |
| `quality`, `market_quality`, `audit` | Evidence-bound quality flags and audits |
| `macro` | Macro series and their revisions |
| `index` | Benchmark bars and their revisions, apart from the companies |
| `sync`, `drive` | Fast-forward-only Drive sync by lineage; the narrow Drive client |
| `export` | Parquet files or datasets as exact CSV with a schema file |
| `settings` | The data and decisions directories, and the decision files |

There is no license, and no one else is expected to use this code.
