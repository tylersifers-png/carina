# Carina

Carina handles data ingestion up to staged parquet datasets. It covers source
capture, normalization, validation, quality flags, staging and promotion. It stores
no data and makes no decisions about data. The caller passes in both the data and
the decisions.

## Status

Version 0.14.1 maintains eight datasets:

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
  statistics and the Treasury par yield curve, with every revision kept; and
- **Alpaca reference**: a second provider's unadjusted daily bars (consolidated
  feed) and corporate actions for the collected companies and listed benchmarks,
  with every revision and every raw HTTP response kept. It is evidence for
  comparing the other datasets and changes none of them; and
- **share classes**: SEC cover-page share counts by share class, from each
  periodic filing's XBRL instance, for issuers whose company facts hold no
  count because they report one per class; and
- **history**: closed daily price histories (for example of companies that no
  longer trade), each stitched from source segments the caller decides.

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
that can reach `data.sec.gov`.

Version 0.14.0 adds the history dataset (`carina history capture|build|verify`,
`staged/history/`). A history is a security the company dataset does not hold, put
together from segments: a source (`alpaca` or `yahoo`), the symbol it used and the
sessions it supplies. The segments and any change to a source's events (an event booked
as another kind, or refused) are the caller's decision, in `histories.json`; a history's
id is an opaque key. Carina captures each segment's raw bars and corporate actions once,
keeping every response, drops bars without trades, applies the event changes, stitches
the segments (`stitching`: a split or dividend in a later segment adjusts the earlier
ones) and stages the raw bars, each source's events, the merged events and the stitched
returns. It raises `REVIEW` flags (`SEGMENT_BREAK`, `UNCONFIRMED_SPLIT`,
`UNVALUED_DISTRIBUTION`, `SEGMENT_EMPTY`), which `history_acknowledgements` in
`reviews.json` decides, bound to each flag's evidence; flags never stop a promotion.
`build` rebuilds after a decision change without the network, and `verify` rebuilds
from the held data to compare.

Version 0.14.1 fixes two history capture failures found on the first real run:
- a one-session segment (and any one-day Alpaca window), which the exchange calendar
  refused because its start was not before its end;
- a Yahoo symbol with no prices no longer stops the capture. The segment is recorded
  under `failed` in the manifest, stays empty (flagged `SEGMENT_EMPTY`) and is tried
  again at the next capture.

Version 0.13.0 adds the share-class dataset (`carina share-classes capture|verify`,
`staged/share-classes/`). SEC company facts keep only facts without dimensions, so an
issuer that reports its cover-page share count once per class (on the class-of-stock
axis) has no count there at all. The capture reads each configured issuer's periodic
filings from SEC submissions, finds the XBRL instance through the filing index (the
`EX-101.INS` document, or the extracted instance of an inline filing), and keeps every
cover-page share-count fact of the registrant with its date and dimensions, as written.
Carina does not add classes together or convert between them; that is the caller's
decision. Each filing is read once; a filing whose download fails is tried again next
time. The capture keeps one receipt per request (URL, status, size and SHA-256) but
not the response bodies: SEC archive documents do not change once filed, so a fact can
be checked by fetching its `instance_url` again. It needs `SEC_CONTACT_EMAIL`.

Version 0.11.0 adds the `SOURCE_DISAGREEMENT` market-review rule. When the
`cross_source` section of `thresholds.json` has a `review_from` date, the market
review compares the company dataset with the Alpaca reference in the data directory
and raises one `REVIEW` flag per value (check, symbol and session) that differs on or
after that date. It never blocks a promotion; it is decided like any review flag, by
an entry in `market_acknowledgements` bound to the flag's evidence. A missing or
unverifiable reference is recorded in the assessment (`source_crosscheck`) and does
not stop it. The market-quality detector is now `company-market-quality-1.3`, so
existing assessments are recomputed.

Version 0.10.0 adds `carina crosscheck alpaca`: a JSON report of where the staged
Yahoo bars, splits and dividends differ from the Alpaca reference beyond the
tolerances in `thresholds.json` (`cross_source`). It reads the datasets in place and
changes nothing. Session coverage, Close, total return, splits and dividends are
`review` findings; Open, High, Low and Volume are `report` findings. Prices are
compared after Yahoo's own split adjustments, and total return over Yahoo's own
dividends, so a split or dividend the sources disagree on is reported once, as a
split or dividend finding. Alpaca keys corporate actions by the ticker in use at the
time, so a renamed symbol's actions are compared only from its rename.

Version 0.9.0 adds the Alpaca reference dataset (`carina alpaca`). The first
capture backfills from the configured session; later ones fetch a few sessions of
overlap, so a provider revision is recorded, and corporate actions in a window of
process dates around the capture. Alpaca's free plan refuses consolidated data newer
than 15 minutes, so a capture ends at the latest session completed at least 16
minutes earlier. It needs `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY`, which are never
written to the dataset.

Version 0.8.0 is local-only: Carina reads and writes only the directories it is
given. The Drive client (`carina sync`, `carina drive`) and the hosted refresh
workflow are removed; copying the data directory elsewhere is the caller's job.

Planned next:

- partitioning for intraday (minute) data;
- adapters for further public, proprietary and inbox sources.

## Use

```bash
make setup          # Python 3.12 virtual environment with uv
make test           # installs any dependency pyproject.toml added since setup, then runs the tests
carina --help
```

Every command reads two directories, set by flags or environment variables:

| Flag | Variable | Holds |
| --- | --- | --- |
| `--data` | `CARINA_DATA` | `staged/company/`, `staged/index/`, `staged/index-membership-evidence/`, `staged/macro/`, `staged/reference/alpaca/`, `staged/sec-source/`, `staged/share-classes/`, `staged/history/`, `runs/`, `receipts/` |
| `--decisions` | `CARINA_DECISIONS` | `collection.json`, `thresholds.json`, `reviews.json`, and `histories.json` for `history` |

The decision files:

- `collection.json`: what to collect. Companies (symbol, CIK, name, sector,
  accounting profile, first requested date, and an optional `market_refresh_active`
  flag), benchmarks, configured public index-announcement sources
  (`index_membership_sources`), the `macro` plan, and the Alpaca reference capture
  (`alpaca_reference`: `feed`, `bars_start`, `corporate_actions_start`,
  `overlap_sessions`, `action_lookback_days`, `action_lookahead_days` and
  `corporate_action_types`), and the share-class capture (`share_classes`: the
  company `symbols` to read, `first_filed` and the periodic `forms`; each symbol's
  CIK and `predecessor_ciks` come from its company row). A company without the flag is
  refreshed, as before; `false` keeps its history but stops extending its market
  series.
  - `market_only: true` marks an extra share class of an issuer already held in
    full (for example a second listed class). It must share its CIK with exactly
    one full company row. It gets daily bars, a `securities` row and a
    `companies` row under that issuer, but no SEC capture, financial rows or
    financial checks of its own; `refresh sec` skips it.
  - `predecessor_ciks: [CIK, ...]` lists registrants the issuer filed under before
    a reorganization into a new registrant (`issuer_cik`). A full capture also
    fetches each predecessor's submissions and companyfacts; their facts are
    normalized against their own receipts and take the current issuer id.
    Incremental SEC refreshes fetch only the current registrant. Changing a
    company's `issuer_cik` stops every update for it with
    `ISSUER_CHANGED_REQUIRES_FULL_REFRESH` until an explicit full refresh
    (`collect --companies SYMBOL --no-add-companies --full-refresh`) rewrites its
    rows.
- `thresholds.json`: limits for the `financial` and `market` checks, and the
  `cross_source` tolerances (`close_relative`, `close_absolute`, `total_return`,
  `price_relative`, `volume_relative`, `dividend_relative`, `dividend_absolute`, and
  optionally `review_from`, the first session the market review flags), and the
  `history` limits (`boundary_move`, the largest move from one segment's last close to
  the next segment's first, and `split_move`, the adjusted move beyond which a split
  the closes do not show is flagged).
- `reviews.json`: `fact_quarantines`, `financial_acknowledgements`,
  `market_acknowledgements`, `market_events`, `market_corrections` and
  `history_acknowledgements` (`flag_id`, `evidence_sha256`, `rationale`). A market
  correction replaces one intraday field (`Open`, `High`, `Low` or `Volume`) of
  one vendor bar that fails validation: `symbol`, `session_date`, `field`, the
  exact `vendor_value`, the `corrected_value`, its `source`, `evidence_refs` and a
  `rationale`. It applies only while the vendor still returns that value, is
  ignored once the vendor returns the corrected value, and stops the capture
  (`MARKET_CORRECTION_STALE`) on any other value. Close and Adj Close are never
  corrected. Applied corrections are listed in the run's coverage
  (`corrected_fields`).
- `histories.json` (schema `carina-histories-1.0`): a `capture` section
  (`alpaca_feed`, `alpaca_action_types`, `action_lookahead_days`,
  `spin_off_child_days`, `min_interval_seconds`) and `histories`, each with an `id`,
  `segments` (`source`, `symbol`, `start`, `end`, not overlapping), optional
  `event_changes` (`source`, `symbol`, `session_date`, `kind`, `action` `rebook` with
  `to_kind`, or `refuse`; each must match exactly one event) and optional `cik`,
  `name`, `evidence` and `decided`, which Carina keeps but does not use.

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
carina --data DIR --decisions DIR alpaca capture   # needs APCA_API_KEY_ID and APCA_API_SECRET_KEY
carina --data DIR alpaca verify
carina --data DIR --decisions DIR history capture   # fetches only segments not held; --refetch for all
carina --data DIR --decisions DIR history build     # after a decision change; no network
carina --data DIR history verify
carina --data DIR --decisions DIR crosscheck alpaca --out FILE   # report only; exit 0 whatever it finds
carina --data DIR --decisions DIR sec-source plan --run-id ID --issuer-plan PLAN.json
carina --data DIR --decisions DIR sec-source capture --run-id ID
carina --data DIR --decisions DIR sec-source build --run-id ID
carina --data DIR --decisions DIR sec-filings plan --run-id ID --filing-plan PLAN.json
carina --data DIR --decisions DIR sec-filings capture --run-id ID
carina --data DIR --decisions DIR sec-filings build --run-id ID
carina sec-taxonomy propose STAGE2_CANDIDATE proposal.json
carina sec-normalize build STAGE2_CANDIDATE OUTPUT
carina --data DIR verify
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
| `alpaca` | A second provider's unadjusted daily bars and corporate actions, with revisions and raw responses, as reference evidence |
| `history`, `stitching` | Closed price histories stitched from decided source segments, with review flags |
| `export` | Parquet files or datasets as exact CSV with a schema file |
| `settings` | The data and decisions directories, and the decision files |

There is no license, and no one else is expected to use this code.
