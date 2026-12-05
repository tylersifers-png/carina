import gzip
import json
from pathlib import Path

import pandas as pd
import pytest

from carina import common as sec, financial_normalization as normalization, sec_taxonomy


def _stage2(path: Path) -> Path:
    path.mkdir()
    raw = b"""<html><body><h1>Consolidated Balance Sheets</h1>
    <h1>Consolidated Statements of Operations</h1><table><tr><td>Revenue</td></tr></table>
    </body></html>"""
    sha = sec.digest(raw)
    object_path = f"objects/sha256/{sha[:2]}/{sha}.gz"
    target = path / object_path
    target.parent.mkdir(parents=True)
    target.write_bytes(gzip.compress(raw, mtime=0))
    pd.DataFrame([
        {
            "accession": "0000000001-01-000001", "role": "primary_document",
            "document_name": "legacy.htm", "source_url": "https://www.sec.gov/legacy.htm",
            "source_sha256": sha, "object_path": object_path, "retrieved_at": "2026-01-01T00:00:00+00:00",
        },
        {
            "accession": "0000000001-24-000001", "role": "primary_document",
            "document_name": "modern.htm", "source_url": "https://www.sec.gov/modern.htm",
            "source_sha256": sha, "object_path": object_path, "retrieved_at": "2026-01-01T00:00:00+00:00",
        },
    ]).to_parquet(path / "documents.parquet", index=False)
    pd.DataFrame([
        {
            "issuer_id": "sec:0000000001", "cik": "0000000001",
            "accession": "0000000001-01-000001", "form": "10-K",
            "filing_date": "2001-03-01", "report_date": "2000-12-31",
            "acceptance_datetime": "2001-03-01T20:00:00Z", "cohorts": ["pre_xbrl"],
        },
        {
            "issuer_id": "sec:0000000001", "cik": "0000000001",
            "accession": "0000000001-24-000001", "form": "10-K",
            "filing_date": "2024-03-01", "report_date": "2023-12-31",
            "acceptance_datetime": "2024-03-01T20:00:00Z", "cohorts": ["recent_inline_xbrl"],
        },
    ]).to_parquet(path / "filings.parquet", index=False)
    pd.DataFrame([
        {
            "reason": "EXTERNAL_DEPENDENCY_NOT_CAPTURED",
            "source_accession": "0000000001-24-000001", "source_sha256": "",
            "status": "MISSING", "url": "https://www.xbrl.org/2003/xbrl-instance-2003-12-31.xsd",
        }
    ]).to_parquet(path / "dependencies.parquet", index=False)
    (path / "manifest.json").write_bytes(sec.encoded({"schema": "carina-sec-filing-archive-1.0"}))
    return path


def _complete_xbrl_stage2(path: Path) -> Path:
    path.mkdir()
    instance = b'''<?xml version="1.0"?>
<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"
 xmlns:link="http://www.xbrl.org/2003/linkbase" xmlns:xlink="http://www.w3.org/1999/xlink"
 xmlns:ex="http://example.com/2024">
 <link:schemaRef xlink:type="simple" xlink:href="example.xsd"/>
 <xbrli:context id="c1"><xbrli:entity><xbrli:identifier scheme="http://www.sec.gov/CIK">0000000001</xbrli:identifier></xbrli:entity><xbrli:period><xbrli:instant>2024-12-31</xbrli:instant></xbrli:period></xbrli:context>
 <xbrli:unit id="u1"><xbrli:measure>xbrli:pure</xbrli:measure></xbrli:unit>
 <ex:CustomMetric contextRef="c1" unitRef="u1" decimals="0">100</ex:CustomMetric><ex:CustomMetric contextRef="c1" unitRef="u1" decimals="0">100</ex:CustomMetric>
</xbrli:xbrl>'''
    html = b"<html><body>Rendered filing</body></html>"
    base = b'''<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema" targetNamespace="http://www.xbrl.org/2003/instance" xmlns:xbrli="http://www.xbrl.org/2003/instance" elementFormDefault="qualified">
 <xs:attribute name="periodType" type="xs:string"/><xs:element name="item" abstract="true"/>
</xs:schema>'''
    schema = b'''<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema" xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:ex="http://example.com/2024" targetNamespace="http://example.com/2024" elementFormDefault="qualified">
 <xs:import namespace="http://www.xbrl.org/2003/instance" schemaLocation="xbrl-instance.xsd"/>
 <xs:element name="CustomMetric" type="xs:decimal" substitutionGroup="xbrli:item" xbrli:periodType="instant"/>
</xs:schema>'''
    rows = []
    for name, role, raw in (
        ("report.htm", "primary_document", html),
        ("report.xml", "filing_xbrl_component", instance),
        ("example.xsd", "filing_xbrl_component", schema),
        ("xbrl-instance.xsd", "accession_dependency", base),
    ):
        sha = sec.digest(raw)
        object_path = f"objects/sha256/{sha[:2]}/{sha}.gz"
        target = path / object_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(gzip.compress(raw, mtime=0))
        rows.append({
            "accession": "0000000001-24-000001", "role": role,
            "document_name": name, "source_url": "https://www.sec.gov/" + name,
            "source_sha256": sha, "object_path": object_path,
            "retrieved_at": "2026-01-01T00:00:00+00:00",
        })
    pd.DataFrame(rows).to_parquet(path / "documents.parquet", index=False)
    pd.DataFrame([{
        "issuer_id": "sec:0000000001", "cik": "0000000001",
        "accession": "0000000001-24-000001", "form": "10-K",
        "filing_date": "2025-03-01", "report_date": "2024-12-31",
        "acceptance_datetime": "2025-03-01T20:00:00Z",
        "cohorts": ["standalone_xbrl"],
    }]).to_parquet(path / "filings.parquet", index=False)
    pd.DataFrame(columns=["reason", "source_accession", "source_sha256", "status", "url"]).to_parquet(
        path / "dependencies.parquet", index=False
    )
    (path / "manifest.json").write_bytes(sec.encoded({"schema": "carina-sec-filing-archive-1.0"}))
    return path


def test_offline_candidate_classifies_xbrl_blocker_and_pre_xbrl_feasibility(tmp_path):
    candidate = normalization.build(_stage2(tmp_path / "stage2"), tmp_path / "normalized")
    report = normalization.verify(candidate)
    assert report["status"] == "VERIFIED_WITH_DEPENDENCY_BLOCKERS"
    filings = pd.read_parquet(candidate / "filings.parquet")
    assert set(filings["parse_status"]) == {
        "PRE_XBRL_FEASIBILITY_ONLY", "BLOCKED_MISSING_DEPENDENCIES",
    }
    feasibility = pd.read_parquet(candidate / "pre_xbrl_assessments.parquet").iloc[0]
    assert feasibility["income_statement_identified"]
    assert feasibility["balance_sheet_identified"]
    assert feasibility["tables_identified"] == 1
    assert json.loads((candidate / "coverage.json").read_text())["network_requests"] == 0


def test_dependency_proposal_is_exact_bounded_and_non_authorizing(tmp_path):
    stage2 = _stage2(tmp_path / "stage2")
    value = sec_taxonomy.proposal(stage2)
    assert value["unique_urls"] == 1
    assert value["proposed_budget"]["authorized"] is False
    assert value["dependencies"][0]["affected_accessions"] == ["0000000001-24-000001"]


def test_arelle_adapter_extracts_a_complete_offline_custom_fact(tmp_path):
    pytest.importorskip("arelle", reason="needs the optional xbrl extra: uv pip install -e '.[dev,xbrl]'")
    candidate = normalization.build(
        _complete_xbrl_stage2(tmp_path / "stage2"), tmp_path / "normalized"
    )
    filings = pd.read_parquet(candidate / "filings.parquet")
    facts = pd.read_parquet(candidate / "facts.parquet")
    assert filings.loc[0, "parse_status"] == "PARSED"
    assert facts.loc[0, "concept"] == "CustomMetric"
    assert facts.loc[0, "parsed_value"] == "100"
    assert facts.loc[0, "period_end"] == "2024-12-31"
    assert len(facts) == 2
    assert facts["fact_id"].is_unique


def test_as_of_requires_timezone_and_prevents_later_amendment_leakage(tmp_path):
    root = tmp_path / "candidate"
    root.mkdir()
    rows = []
    for fact_id, accepted in (("original", "2024-03-01T20:00:00Z"), ("amended", "2024-04-01T20:00:00Z")):
        row = {column: "" for column in normalization.TABLE_COLUMNS["facts"]}
        row.update(
            fact_id=fact_id, issuer_id="sec:0000000001", accession=fact_id,
            filing_accepted_at=accepted,
        )
        rows.append(row)
    pd.DataFrame(rows, columns=normalization.TABLE_COLUMNS["facts"]).to_parquet(
        root / "facts.parquet", index=False
    )
    frame = normalization.facts_as_of(root, "2024-03-15T00:00:00Z")
    assert frame["fact_id"].tolist() == ["original"]
    with pytest.raises(normalization.NormalizationError, match="timezone"):
        normalization.facts_as_of(root, "2024-03-15T00:00:00")


def test_after_close_filing_becomes_available_at_next_xnys_open(tmp_path):
    root = tmp_path / "candidate"
    root.mkdir()
    row = {column: "" for column in normalization.TABLE_COLUMNS["facts"]}
    row.update(
        fact_id="after-close", issuer_id="sec:0000000001", accession="after-close",
        filing_accepted_at="2024-03-01T21:30:00Z",
    )
    pd.DataFrame([row], columns=normalization.TABLE_COLUMNS["facts"]).to_parquet(
        root / "facts.parquet", index=False
    )
    friday, _ = normalization.facts_at_session_open(root, "2024-03-01")
    monday, cutoff = normalization.facts_at_session_open(root, "2024-03-04")
    assert friday.empty
    assert monday["fact_id"].tolist() == ["after-close"]
    assert cutoff == "2024-03-04T14:30:00+00:00"


def test_taxonomy_cache_preserves_exact_same_path_http_https_aliases(tmp_path):
    raw = b"<schema/>"
    normalization._write_same_path_scheme_aliases(
        tmp_path, "https://xbrl.sec.gov/dei/2026/dei-2026.xsd", raw
    )
    assert normalization._cache_path(
        tmp_path, "https://xbrl.sec.gov/dei/2026/dei-2026.xsd"
    ).read_bytes() == raw
    assert normalization._cache_path(
        tmp_path, "http://xbrl.sec.gov/dei/2026/dei-2026.xsd"
    ).read_bytes() == raw


@pytest.mark.parametrize(
    ("definition", "expected"),
    [
        ("1001000 - Statement - Consolidated Statements of Income", "INCOME_STATEMENT"),
        ("1003000 - Statement - Consolidated Balance Sheets", "BALANCE_SHEET"),
        ("1005000 - Statement - Consolidated Statements of Cash Flows", "CASH_FLOW_STATEMENT"),
        (
            "1004000 - Statement - Consolidated Statements of Changes in "
            "Stockholders' Equity and Comprehensive Income",
            "EQUITY_STATEMENT",
        ),
        (
            "2405404 - Disclosure - Derivative Instruments - Impact on Balance Sheet",
            "FOOTNOTE",
        ),
        ("2130100 - Schedule - Schedule II: Valuation and Qualifying Accounts", "SUPPLEMENTAL_SCHEDULE"),
        ("http://example.com/role/ConsolidatedBalanceSheets", "UNKNOWN"),
    ],
)
def test_statement_roles_keep_disclosures_and_schedules_out_of_primary_statements(
    definition, expected
):
    assert normalization._statement_class(definition) == expected


def test_global_stage2_taxonomy_resource_is_materialized_for_each_filing(tmp_path):
    stage2, target = tmp_path / "stage2", tmp_path / "materialized"
    stage2.mkdir()
    target.mkdir()
    rows = []
    for accession, role, name, url, raw in (
        ("a", "primary_document", "report.htm", "https://www.sec.gov/report.htm", b"<html/>"),
        ("", "taxonomy_dependency", "dei.xsd", "https://xbrl.sec.gov/dei/2026/dei-2026.xsd", b"<schema/>"),
    ):
        sha = sec.digest(raw)
        object_path = f"objects/sha256/{sha[:2]}/{sha}.gz"
        path = stage2 / object_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(raw, mtime=0))
        rows.append({
            "accession": accession, "role": role, "document_name": name,
            "source_url": url, "source_sha256": sha, "object_path": object_path,
        })
    entry, _ = normalization._materialize(
        stage2, "a", pd.DataFrame(rows), target, None, pd.DataFrame()
    )
    assert entry.name == "report.htm"
    assert normalization._cache_path(
        target / "cache", "http://xbrl.sec.gov/dei/2026/dei-2026.xsd"
    ).read_bytes() == b"<schema/>"


def test_normalization_replays_deterministically_with_a_bound_execution_time(tmp_path):
    stage2 = _stage2(tmp_path / "stage2")
    first = normalization.build(
        stage2, tmp_path / "first", normalized_at="2026-11-28T20:45:00+00:00"
    )
    second = normalization.build(
        stage2, tmp_path / "second", normalized_at="2026-11-28T20:45:00+00:00"
    )
    assert (first / "manifest.json").read_bytes() == (second / "manifest.json").read_bytes()


def test_complete_xbrl_replays_byte_for_byte(tmp_path):
    stage2 = _complete_xbrl_stage2(tmp_path / "stage2")
    first = normalization.build(
        stage2, tmp_path / "first", normalized_at="2026-11-29T16:55:00+00:00"
    )
    second = normalization.build(
        stage2, tmp_path / "second", normalized_at="2026-11-29T16:55:00+00:00"
    )
    assert (first / "manifest.json").read_bytes() == (second / "manifest.json").read_bytes()
