# SEC filing-level financial normalization

## Contract

`sec-normalize` is an offline workflow over a verified original-filing archive
and, when available, a verified taxonomy archive. It emits issuer-level facts,
contexts, dimensions, units, presentation networks, calculation relationships,
parse issues, and pre-XBRL feasibility assessments. It does not replace the
curated company dataset or promote automatically.

Arelle 2.47.4 is pinned in the optional `xbrl` dependency. Carina translates
Arelle models into parser-neutral Parquet tables and runs sessions serially.
Unmapped URLs fail closed; parsing never authorizes network access.

Large text blocks are stored once as compressed content-addressed objects. Fact
rows keep the source lexical value when bounded or the text-object hash when
large. Filing accession and acceptance time preserve reporting versions and
point-in-time eligibility.

## Statements and availability

Presentation and calculation structures remain separate from facts. Calculation
arcs are validation evidence and never create values. A statement can be parsed,
identified, reconstructed, or validated independently.

`facts_as_of` returns all fact versions with a known filing acceptance timestamp
at or before the requested timezone-aware timestamp. It does not collapse
amendments, comparative disclosures, dimensions, or contexts. Retrieval and
normalization timestamps are provenance, not historical availability.

## Taxonomy dependencies

`sec-taxonomy propose` inventories exact unresolved dependency URLs and writes a
non-authorizing acquisition proposal. `capture` requires a separate approval
bound to that proposal's hash and uses the persistent, concurrency-safe request
budget before every request, retry, or redirect. Captures retain immutable
content-addressed objects and every attempt receipt. Only same-path HTTP-to-HTTPS
redirects on the same host, plus the documented `xbrl.us` to
`taxonomies.xbrl.us` relocation, are followed automatically.

`build` scans acquired XML offline, deduplicates dependencies already present in
the filing archive, and emits any newly discovered transitive URLs for separate
approval. It never fetches them. Newer taxonomy versions are never substituted
for historical references. A separately approved transitive task can build on a
verified parent archive with `--parent-archive`; the resulting archive retains
the parent's resources and request-budget audit while enforcing the new task's
budget independently. Arelle receives only a pre-populated local WebCache and
runs with network access disabled. Exact same-host, same-path HTTP and HTTPS
cache aliases are materialized only from the same verified bytes; this is an
offline locator alias, not a source-version substitution.

```text
carina sec-taxonomy propose STAGE2_CANDIDATE proposal.json
carina sec-taxonomy capture proposal.json approval.json --data DATA --run-id ID
carina sec-taxonomy build proposal.json approval.json ARCHIVE --data DATA --run-id ID --stage2 STAGE2_CANDIDATE
carina sec-taxonomy propose-transitive ARCHIVE transitive-proposal.json
carina sec-taxonomy build transitive-proposal.json approval.json COMBINED_ARCHIVE --data DATA --run-id ID --stage2 STAGE2_CANDIDATE --parent-archive ARCHIVE
carina sec-taxonomy verify TAXONOMY_ARCHIVE
carina sec-normalize build STAGE2_CANDIDATE OUTPUT [--taxonomy ARCHIVE]
carina sec-normalize verify OUTPUT
carina sec-normalize as-of OUTPUT 2026-11-28T20:00:00Z
carina sec-normalize as-of-session OUTPUT 2026-11-30
```
