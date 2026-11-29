import json
from pathlib import Path
import shutil
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

from carina import common as sec, request_budget, sec_filings


CIK = "0000320193"
ACCESSION = "0000320193-24-000001"


def _plan(path: Path, *, max_requests=1000, max_bytes=1024 * 1024 * 1024):
    accession = {
        "issuer_id": f"sec:{CIK}", "cik": CIK, "accession": ACCESSION,
        "form": "10-K", "filing_date": "2024-10-31",
        "acceptance_datetime": "2024-10-31T18:00:00.000Z",
        "report_date": "2024-09-28", "primary_document": "report.htm",
        "cohorts": ["recent_inline", "annual", "non_bank"],
    }
    scope_sha = sec.digest(sec.encoded({
        "source_archive_manifest_sha256": "a" * 64,
        "accessions": [{key: accession[key] for key in ("issuer_id", "cik", "accession", "form")}],
    }))
    decision = sec.digest(sec.encoded({"scope": scope_sha, "limit": max_requests}))
    path.write_text(json.dumps({
        "schema": sec_filings.PLAN_SCHEMA,
        "source_archive_manifest_sha256": "a" * 64,
        "limits": {"max_requests": max_requests, "max_compressed_bytes": max_bytes},
        "collection_task": {
            "schema": request_budget.TASK_SCHEMA,
            "task_id": "fixture-task",
            "scope_sha256": scope_sha,
            "request_limit": max_requests,
            "storage_limit_bytes": max_bytes,
            "decision_id": "fixture-decision",
            "decision_sha256": decision,
            "approved_at": "2026-11-28T12:00:00+00:00",
        },
        "accessions": [accession],
    }))
    return path


def _receipt(url, raw):
    return {
        "source_url": url,
        "requested_at": "2026-11-27T12:00:00+00:00",
        "retrieved_at": "2026-11-27T12:00:01+00:00",
        "http_status": 200,
        "bytes": len(raw),
        "sha256": sec.digest(raw),
        "etag": None,
        "last_modified": None,
        "content_type": "application/json" if url.endswith("index.json") else "text/plain",
    }


def _provider(calls):
    base = "https://www.sec.gov/Archives/edgar/data/320193/000032019324000001/"
    index = {
        "directory": {
            "item": [
                {"name": f"{ACCESSION}.txt", "type": "text/plain", "size": 500},
                {"name": "report.htm", "type": "text/html", "size": 400},
                {"name": "aapl-2024.xsd", "type": "text/xml", "size": 200},
                {"name": "aapl-2024_pre.xml", "type": "text/xml", "size": 200},
                {"name": "unrelated-exhibit.htm", "type": "text/html", "size": 100},
            ]
        }
    }
    complete = f"""<SEC-DOCUMENT>
<DOCUMENT><TYPE>10-K\n<SEQUENCE>1\n<FILENAME>report.htm\n<DESCRIPTION>Annual report\n<TEXT>primary</TEXT></DOCUMENT>
<DOCUMENT><TYPE>EX-101.SCH\n<SEQUENCE>2\n<FILENAME>aapl-2024.xsd\n<DESCRIPTION>Schema</DESCRIPTION></DOCUMENT>
<DOCUMENT><TYPE>EX-101.PRE\n<SEQUENCE>3\n<FILENAME>aapl-2024_pre.xml\n<DESCRIPTION>Presentation</DESCRIPTION></DOCUMENT>
<DOCUMENT><TYPE>EX-10.1\n<SEQUENCE>4\n<FILENAME>unrelated-exhibit.htm\n<DESCRIPTION>Agreement</DESCRIPTION></DOCUMENT>
</SEC-DOCUMENT>""".encode()
    primary = b"""<html xmlns:ix="http://www.xbrl.org/2013/inlineXBRL" xmlns:xlink="http://www.w3.org/1999/xlink">
<body><link rel="schemaRef" href="aapl-2024.xsd"/><link rel="schemaRef" href="https://example.com/external.xsd"/>
Management's Discussion and Analysis. Consolidated Statements of Operations.
Consolidated Balance Sheets. Statements of Cash Flows. Statements of Stockholders' Equity.
Notes to Consolidated Financial Statements. Segment information.
<ix:nonFraction name="aapl:CustomMetric" contextRef="c1">1</ix:nonFraction>
<xbrli:context xmlns:xbrli="http://www.xbrl.org/2003/instance" id="c1"><xbrli:entity><xbrli:segment>
<xbrldi:explicitMember xmlns:xbrldi="http://xbrl.org/2006/xbrldi" dimension="us-gaap:StatementBusinessSegmentsAxis">aapl:ProductsSegmentMember</xbrldi:explicitMember>
</xbrli:segment></xbrli:entity></xbrli:context></body></html>"""
    schema = b"""<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema" targetNamespace="http://www.apple.com/2024">
<xs:import schemaLocation="https://xbrl.sec.gov/us-gaap/2024/us-gaap-2024.xsd"/>
<xs:element name="CustomMetric" type="xs:decimal"/></xs:schema>"""
    presentation = b"<linkbase/>"
    standard = b"""<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
<xs:import schemaLocation="https://www.xbrl.org/2003/xbrl-instance-2003-12-31.xsd"/>
</xs:schema>"""
    values = {
        base + "index.json": json.dumps(index).encode(),
        base + f"{ACCESSION}.txt": complete,
        base + "report.htm": primary,
        base + "aapl-2024.xsd": schema,
        base + "aapl-2024_pre.xml": presentation,
        "https://xbrl.sec.gov/us-gaap/2024/us-gaap-2024.xsd": standard,
    }

    def fetch(url, _agent, *, max_body):
        calls.append(url)
        raw = values[url]
        return raw, [_receipt(url, raw)]

    return fetch


class NoWait:
    def wait(self):
        pass


def test_plan_enforces_hard_limits_and_identity(tmp_path):
    state = sec_filings.initialize(tmp_path / "data", "pilot", _plan(tmp_path / "plan.json"))
    assert len(state["plan"]["accessions"]) == 1
    with pytest.raises(sec_filings.SecFilingError, match="request limit"):
        sec_filings.initialize(
            tmp_path / "other", "pilot", _plan(tmp_path / "invalid.json", max_requests=0)
        )


def test_dependency_urls_drop_query_and_concept_fragments():
    raw = b'''<a href="schema.xsd#One"/><a href="schema.xsd#Two"/><a href="schema.xsd?v=1#Three"/><a href="ordinary.htm"/><x schemaLocation="http://example.com/ns https://example.com/taxonomy.xsd"/>'''
    assert sec_filings._discover_dependencies(raw, "https://example.com/a/") == {
        "https://example.com/a/schema.xsd",
        "https://example.com/taxonomy.xsd",
    }


def test_capture_archives_complete_and_selected_components_but_excludes_exhibit(tmp_path):
    root = tmp_path / "data"
    sec_filings.initialize(root, "pilot", _plan(tmp_path / "plan.json"))
    calls = []
    state = sec_filings.capture(root, "pilot", fetch=_provider(calls), limiter=NoWait())
    assert not state["errors"]
    assert state["completed_accessions"] == [ACCESSION]
    assert len(calls) == 6
    assert not any("unrelated-exhibit" in url for url in calls)
    components = state["discoveries"][ACCESSION]["components"]
    excluded = next(item for item in components if item["name"] == "unrelated-exhibit.htm")
    assert excluded["selection_reason"] == "OUTSIDE_FINANCIAL_ARCHIVE_SCOPE"
    assert any(
        item["reason"] == "EXTERNAL_DEPENDENCY_NOT_CAPTURED"
        for item in state["dependencies"].values()
    )
    assert any(
        item["reason"] == "TRANSITIVE_STANDARD_TAXONOMY_DEPENDENCY_NOT_CAPTURED"
        for item in state["dependencies"].values()
    )
    sec_filings.capture(root, "pilot", fetch=_provider(calls), limiter=NoWait())
    assert len(calls) == 6


def test_build_verifies_offline_features_acquisition_comparison_and_tampering(tmp_path):
    root = tmp_path / "data"
    sec_filings.initialize(root, "pilot", _plan(tmp_path / "plan.json"))
    sec_filings.capture(root, "pilot", fetch=_provider([]), limiter=NoWait())
    candidate = sec_filings.build(root, "pilot")
    report = sec_filings.verify(candidate)
    assert report["status"] == "VERIFIED_WITH_DOCUMENTED_GAPS"
    assert report["accessions"] == 1
    offline = pd.read_parquet(candidate / "offline_validation.parquet").iloc[0]
    assert offline["income_statement_identified"]
    assert offline["balance_sheet_identified"]
    assert offline["cash_flow_statement_identified"]
    assert offline["equity_statement_identified"]
    assert offline["footnotes_identified"]
    assert offline["mda_identified"]
    assert offline["segment_disclosure_identified"]
    assert offline["custom_concepts"] >= 1
    assert offline["dimensional_members"] >= 1
    comparison = json.loads((candidate / "acquisition_comparison.json").read_text())
    assert comparison["methods"]["complete_submission"]["requests"] == 2
    components = pd.read_parquet(candidate / "filing_components.parquet")
    assert components.loc[components["name"].eq("unrelated-exhibit.htm"), "capture_status"].item() == "EXCLUDED"
    document = pd.read_parquet(candidate / "documents.parquet").iloc[0]
    path = candidate / document["object_path"]
    path.write_bytes(path.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        sec_filings.verify(candidate)


def test_build_is_deterministic_for_identical_capture_state(tmp_path):
    root = tmp_path / "data"
    sec_filings.initialize(root, "pilot", _plan(tmp_path / "plan.json"))
    sec_filings.capture(root, "pilot", fetch=_provider([]), limiter=NoWait())
    candidate = sec_filings.build(root, "pilot")
    first = (candidate / "manifest.json").read_bytes()
    saved = tmp_path / "saved"
    shutil.move(candidate, saved)
    second = sec_filings.build(root, "pilot")
    assert (second / "manifest.json").read_bytes() == first


def test_failed_fetch_is_resumable_and_visible(tmp_path):
    root = tmp_path / "data"
    sec_filings.initialize(root, "pilot", _plan(tmp_path / "plan.json"))
    good = _provider([])
    calls = 0

    def interrupted(url, agent, *, max_body):
        nonlocal calls
        calls += 1
        if calls == 2:
            return None, [{
                "source_url": url,
                "requested_at": "2026-11-27T12:00:00+00:00",
                "retrieved_at": "2026-11-27T12:00:01+00:00",
                "http_status": 503,
                "bytes": 0,
                "sha256": sec.digest(b""),
                "content_type": "text/plain",
            }]
        return good(url, agent, max_body=max_body)

    state = sec_filings.capture(root, "pilot", fetch=interrupted, limiter=NoWait())
    assert state["errors"]
    assert len(state["captures"]) == 1
    state = sec_filings.capture(root, "pilot", fetch=good, limiter=NoWait())
    assert not state["errors"]
    assert state["completed_accessions"] == [ACCESSION]


def test_request_limit_is_atomic_across_runs_and_incidental_plan_changes(tmp_path):
    root = tmp_path / "data"
    plan = _plan(tmp_path / "plan.json", max_requests=5)
    first = sec_filings.initialize(root, "first", plan)
    changed = json.loads(plan.read_text())
    changed["accessions"][0]["cohorts"] = ["annual", "recent_inline"]
    changed_path = tmp_path / "changed.json"
    changed_path.write_text(json.dumps(changed))
    second = sec_filings.initialize(root, "second", changed_path)
    assert first["plan"]["collection_task"] == second["plan"]["collection_task"]

    def attempt(index):
        try:
            return request_budget.authorize(root, "fixture-task", f"run-{index}", f"https://example.com/{index}")
        except request_budget.BudgetExhausted:
            return "BLOCKED"

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(attempt, range(10)))
    assert results.count("BLOCKED") == 5
    audit = request_budget.audit(root, "fixture-task")
    assert audit["attempts_consumed"] == 5
    assert audit["task"]["status"] == "BLOCKED_BUDGET_EXHAUSTED"


def test_budget_increase_requires_a_chained_decision(tmp_path):
    root = tmp_path / "data"
    plan = _plan(tmp_path / "plan.json", max_requests=1)
    state = sec_filings.initialize(root, "pilot", plan)
    task = state["plan"]["collection_task"]
    request_budget.authorize(root, task["task_id"], "pilot", "https://example.com/one")
    with pytest.raises(request_budget.BudgetExhausted):
        request_budget.authorize(root, task["task_id"], "pilot", "https://example.com/two")
    increase = {
        "schema": request_budget.INCREASE_SCHEMA,
        "task_id": task["task_id"],
        "scope_sha256": task["scope_sha256"],
        "request_limit": 2,
        "decision_id": "increase-1",
        "decision_sha256": "b" * 64,
        "predecessor_decision_sha256": task["decision_sha256"],
        "approved_at": "2026-11-28T13:00:00+00:00",
        "rationale": "Fixture approval",
    }
    request_budget.increase(root, increase)
    assert request_budget.authorize(
        root, task["task_id"], "pilot", "https://example.com/two"
    )


def test_existing_task_artifacts_are_reused_across_runs_without_requests(tmp_path):
    root = tmp_path / "data"
    plan = _plan(tmp_path / "plan.json")
    sec_filings.initialize(root, "first", plan)
    first_calls = []
    sec_filings.capture(root, "first", fetch=_provider(first_calls), limiter=NoWait())
    assert first_calls
    before = request_budget.audit(root, "fixture-task")["attempts_consumed"]

    sec_filings.initialize(root, "second", plan)
    second_calls = []
    state = sec_filings.capture(
        root, "second", fetch=_provider(second_calls), limiter=NoWait()
    )
    assert not second_calls
    assert state["request_count"] == 0
    assert all(item.get("reused_without_request") for item in state["captures"])
    assert request_budget.audit(root, "fixture-task")["attempts_consumed"] == before
