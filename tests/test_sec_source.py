import gzip
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from carina import common as sec, sec_source


CIK = "0000320193"
ISSUER = f"sec:{CIK}"


def _plan(path: Path, *, eligible=True):
    path.write_text(
        json.dumps(
            {
                "schema": sec_source.PLAN_SCHEMA,
                "issuers": [
                    {
                        "issuer_id": ISSUER,
                        "cik": CIK,
                        "canonical_name": "Apple Inc.",
                        "sec_refresh_eligible": eligible,
                        "collection_reason": "validation_pilot",
                    }
                ],
            }
        )
    )
    return path


def _receipt(url, raw, retrieved="2026-11-25T12:00:01+00:00"):
    return {
        "source_url": url,
        "requested_at": "2026-11-25T12:00:00+00:00",
        "retrieved_at": retrieved,
        "http_status": 200,
        "bytes": len(raw),
        "sha256": sec.digest(raw),
        "etag": '"test"',
        "last_modified": None,
        "content_type": "application/json; charset=utf-8",
    }


def _provider(calls, *, fact_value=1, retrieved="2026-11-25T12:00:01+00:00"):
    historical = f"CIK{CIK}-submissions-001.json"

    def fetch(url, _agent, *, max_body):
        calls.append((url, max_body))
        if "companyfacts" in url:
            value = {
                "cik": int(CIK),
                "entityName": "Apple Inc.",
                "facts": {
                    "us-gaap": {"Assets": {"units": {"USD": [{"val": fact_value}]}}},
                    "srt": {"StandardFact": {"units": {"USD": [{"val": 2}]}}},
                },
            }
        elif url.endswith(f"CIK{CIK}.json"):
            value = {
                "cik": CIK,
                "name": "Apple Inc.",
                "tickers": ["AAPL"],
                "filings": {
                    "recent": {"accessionNumber": []},
                    "files": [{"name": historical, "filingCount": 1000}],
                },
            }
        else:
            value = {
                "accessionNumber": ["0000320193-20-000001"],
                "form": ["10-K"],
                "filingDate": ["2020-10-30"],
                "reportDate": ["2020-09-26"],
                "acceptanceDateTime": ["2020-10-29T18:06:25.000Z"],
                "primaryDocument": ["aapl-20200926.htm"],
            }
        raw = json.dumps(value, sort_keys=True).encode()
        return raw, [_receipt(url, raw, retrieved)]

    return fetch


class NoWait:
    def wait(self):
        pass


def test_plan_is_issuer_level_and_rejects_ineligible_only_plan(tmp_path):
    plan = _plan(tmp_path / "plan.json")
    state = sec_source.initialize(tmp_path / "data", "pilot", plan)
    assert state["plan"]["issuers"] == [
        {
            "issuer_id": ISSUER,
            "cik": CIK,
            "canonical_name": "Apple Inc.",
            "collection_reason": "validation_pilot",
        }
    ]
    with pytest.raises(sec_source.SecSourceError, match="no eligible issuers"):
        sec_source.initialize(
            tmp_path / "other", "pilot", _plan(tmp_path / "no.json", eligible=False)
        )


def test_capture_preserves_complete_sources_historical_indexes_and_resumes(tmp_path):
    root = tmp_path / "data"
    plan = _plan(tmp_path / "plan.json")
    sec_source.initialize(root, "pilot", plan)
    calls = []
    state = sec_source.capture(root, "pilot", fetch=_provider(calls), limiter=NoWait())
    assert not state["errors"]
    assert [item["source_kind"] for item in state["captures"]] == [
        "submissions",
        "companyfacts",
        "historical_submissions",
    ]
    assert len(calls) == 3
    companyfacts = next(
        item for item in state["captures"] if item["source_kind"] == "companyfacts"
    )
    raw = gzip.decompress(
        (root / sec_source.RUNS / "pilot" / companyfacts["object_path"]).read_bytes()
    )
    assert "StandardFact" in json.loads(raw)["facts"]["srt"]
    sec_source.capture(root, "pilot", fetch=_provider(calls), limiter=NoWait())
    assert len(calls) == 3


def test_build_verify_deduplicates_objects_and_detects_tampering(tmp_path):
    root = tmp_path / "data"
    plan = _plan(tmp_path / "plan.json")
    sec_source.initialize(root, "pilot", plan)
    sec_source.capture(root, "pilot", fetch=_provider([]), limiter=NoWait())
    candidate = sec_source.build(root, "pilot")
    report = sec_source.verify(candidate)
    assert report["status"] == "VERIFIED"
    assert report["issuers"] == 1
    assert report["retrievals"] == 3
    assert report["unique_source_objects"] == 3
    filings = pd.read_parquet(candidate / "filing_index.parquet")
    assert filings[["form", "accessionNumber"]].to_dict("records") == [
        {"form": "10-K", "accessionNumber": "0000320193-20-000001"}
    ]
    coverage = json.loads((candidate / "coverage.json").read_text())
    assert coverage["financial_filings_discovered"] == 1
    assert coverage["financial_acceptance_timestamps_available"] == 1
    retrievals = pd.read_parquet(candidate / "retrievals.parquet")
    attempts = pd.read_parquet(candidate / "attempts.parquet")
    assert len(attempts) == 3
    assert set(attempts["retrieval_id"]) == set(retrievals["retrieval_id"])
    path = candidate / retrievals.iloc[0]["object_path"]
    path.write_bytes(path.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        sec_source.verify(candidate)


def test_build_replays_deterministically_from_the_same_capture(tmp_path):
    root = tmp_path / "data"
    plan = _plan(tmp_path / "plan.json")
    sec_source.initialize(root, "pilot", plan)
    sec_source.capture(root, "pilot", fetch=_provider([]), limiter=NoWait())
    first = sec_source.build(root, "pilot")
    snapshot = tmp_path / "first-candidate"
    shutil.move(first, snapshot)

    second = sec_source.build(root, "pilot")

    first_manifest = (snapshot / "manifest.json").read_bytes()
    second_manifest = (second / "manifest.json").read_bytes()
    assert first_manifest == second_manifest
    assert sec_source.verify(snapshot) == sec_source.verify(second)


def test_capture_failure_is_visible_and_blocks_build(tmp_path):
    root = tmp_path / "data"
    plan = _plan(tmp_path / "plan.json")
    sec_source.initialize(root, "pilot", plan)

    def failed(url, _agent, *, max_body):
        return None, [
            {
                "source_url": url,
                "requested_at": "2026-11-25T12:00:00+00:00",
                "retrieved_at": "2026-11-25T12:00:01+00:00",
                "http_status": 503,
                "bytes": 0,
                "sha256": sec.digest(b""),
            }
        ]

    state = sec_source.capture(root, "pilot", fetch=failed, limiter=NoWait())
    assert state["errors"]
    assert next(iter(state["errors"].values()))["attempts"][0]["http_status"] == 503
    with pytest.raises(sec_source.SecSourceError, match="unresolved errors"):
        sec_source.build(root, "pilot")


def test_estimate_is_bounded_and_offline(tmp_path):
    result = sec_source.estimate(_plan(tmp_path / "plan.json"))
    assert result["issuers"] == 1
    assert result["minimum_requests"] == 2
    assert result["maximum_run_bytes"] == 512 * 1024 * 1024


def test_incremental_promotion_keeps_changed_and_unchanged_capture_vintages(tmp_path):
    root = tmp_path / "data"
    plan = _plan(tmp_path / "plan.json")
    sec_source.initialize(root, "first", plan)
    sec_source.capture(root, "first", fetch=_provider([]), limiter=NoWait())
    sec_source.build(root, "first")
    sec_source.promote(root, "first")

    sec_source.initialize(root, "second", plan)
    sec_source.capture(
        root,
        "second",
        fetch=_provider(
            [], fact_value=2, retrieved="2026-11-26T12:00:01+00:00"
        ),
        limiter=NoWait(),
    )
    candidate = sec_source.build(root, "second")
    report = sec_source.verify(candidate)
    assert report["retrievals"] == 6
    assert report["unique_source_objects"] == 4
    retrievals = pd.read_parquet(candidate / "retrievals.parquet")
    facts = retrievals.loc[retrievals["source_kind"].eq("companyfacts")]
    assert len(facts) == 2
    assert facts["source_sha256"].nunique() == 2
    assert len(json.loads((candidate / "manifest.json").read_text())["lineage"]) == 1
