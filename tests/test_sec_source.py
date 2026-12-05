import gzip
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from carina import common as sec, request_budget, sec_source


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


def test_shared_export_retains_original_manifest_and_receipts(tmp_path):
    root = tmp_path / "data"
    plan = _plan(tmp_path / "plan.json")
    sec_source.initialize(root, "pilot", plan)
    sec_source.capture(root, "pilot", fetch=_provider([]), limiter=NoWait())
    original = sec_source.build(root, "pilot")
    shared = tmp_path / "shared"
    export = tmp_path / "export"

    expected = sec_source.verify(original)
    assert sec_source.export_shared_candidate(original, export, shared) == expected
    assert not (export / "objects").exists()
    for name in ("manifest.json", "retrievals.parquet", "attempts.parquet"):
        assert (export / name).read_bytes() == (original / name).read_bytes()

    second = tmp_path / "second"
    sec_source.export_shared_candidate(original, second, shared)
    assert len(list(shared.rglob("*.gz"))) == expected["unique_source_objects"]
    stored = next(shared.rglob("*.gz"))
    stored.write_bytes(stored.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="checksum mismatch"):
        sec_source.verify(export, shared_root=shared)
    assert sec_source.verify(original) == expected


@pytest.mark.parametrize("attempts,storage,error", [
    (1, 16 * 1024**2, "BudgetExhausted"),
    (9, 1, "SecSourceError"),
])
def test_budgeted_capture_blocks_before_exceeding_limits(tmp_path, attempts, storage, error):
    path = _plan(tmp_path / "plan.json")
    plan = json.loads(path.read_bytes())
    run = "budgeted"
    plan["collection_task"] = {
        "schema": request_budget.TASK_SCHEMA,
        "task_id": run,
        "scope_sha256": sec.digest(sec.encoded({"workflow": "sec-source", "ciks": [CIK]})),
        "request_limit": attempts,
        "storage_limit_bytes": storage,
        "decision_id": "test-budget",
        "decision_sha256": "a" * 64,
        "approved_at": "2026-11-25T12:00:00+00:00",
    }
    path.write_bytes(sec.encoded(plan))
    root = tmp_path / "data"
    sec_source.initialize(root, run, path)
    calls = []
    fixture = _provider(calls)

    def fetch(url, agent, *, max_body, attempt_authorizer, attempt_recorder):
        attempt = attempt_authorizer(url)
        raw, receipts = fixture(url, agent, max_body=max_body)
        attempt_recorder(attempt, "HTTP_RESPONSE", receipts[-1])
        return raw, receipts

    result = sec_source.capture(root, run, fetch=fetch, limiter=NoWait())
    assert next(iter(result["errors"].values()))["type"] == error
    assert len(calls) == request_budget.audit(root, run)["attempts_consumed"] == 1
    assert sum(p.stat().st_size for p in root.rglob("*.gz")) <= storage
    if attempts == 1:
        sec_source.capture(root, run, fetch=fetch, limiter=NoWait())
        assert len(calls) == 1
    sec_source.initialize(root, "another-run", path)
    with pytest.raises(ValueError, match="must match its task ID"):
        sec_source.capture(root, "another-run", fetch=fetch, limiter=NoWait())
    assert len(calls) == 1


@pytest.mark.parametrize("incremental", [False, True])
def test_budgeted_shared_capture_reuses_payloads_across_runs(tmp_path, incremental):
    root = tmp_path / "data"
    references = []
    for run in ("first", "second"):
        path = _plan(tmp_path / f"{run}.json")
        plan = json.loads(path.read_bytes())
        plan["shared_objects"] = True
        plan["collection_task"] = {
            "schema": request_budget.TASK_SCHEMA,
            "task_id": run,
            "scope_sha256": sec.digest(sec.encoded({"workflow": "sec-source", "ciks": [CIK]})),
            "request_limit": 3,
            "storage_limit_bytes": 1 if run == "second" else 16 * 1024**2,
            "decision_id": run,
            "decision_sha256": sec.digest(run.encode()),
            "approved_at": "2026-11-25T12:00:00+00:00",
        }
        if incremental and references:
            plan["refresh_baseline"] = {
                "path": candidate.relative_to(root).as_posix(),
                "manifest_sha256": sec.digest((candidate / "manifest.json").read_bytes()),
                "reconcile_after_days": 30,
            }
        path.write_bytes(sec.encoded(plan))
        sec_source.initialize(root, run, path)
        fixture = _provider([], retrieved=f"2026-11-{25 + len(references)}T12:00:01+00:00")

        def fetch(url, agent, *, max_body, attempt_authorizer, attempt_recorder):
            attempt = attempt_authorizer(url)
            raw, receipts = fixture(url, agent, max_body=max_body)
            attempt_recorder(attempt, "HTTP_RESPONSE", receipts[-1])
            return raw, receipts

        result = sec_source.capture(root, run, fetch=fetch, limiter=NoWait())
        assert not result["errors"]
        sec_source.capture(root, run, fetch=fetch, limiter=NoWait())
        reused = incremental and bool(references)
        assert request_budget.audit(root, run)["attempts_consumed"] == (1 if reused else 3)
        if run == "second":
            assert result.get("object_reservations", {}) == {}
        else:
            assert result.get("object_reservations", {})
        candidate = sec_source.build(root, run)
        shared = root / sec_source.SHARED_ROOT
        assert sec_source.verify(candidate, shared_root=shared)["retrievals"] == (4 if reused else 3)
        assert not list((root / sec_source.RUNS / run).rglob("*.gz"))
        references.append(pd.read_parquet(candidate / "retrievals.parquet"))

    assert set(references[0].source_sha256) == set(references[1].source_sha256)
    if incremental:
        assert set(references[0].retrieval_id) < set(references[1].retrieval_id)
    else:
        assert set(references[0].retrieval_id).isdisjoint(references[1].retrieval_id)
    assert len(list(shared.rglob("*.gz"))) == 3


def test_shared_incremental_capture_reads_mapped_legacy_objects_without_reserving_them(tmp_path):
    root = tmp_path / "data"
    baseline_plan = _plan(tmp_path / "baseline-plan.json")
    sec_source.initialize(root, "baseline", baseline_plan)
    baseline_result = sec_source.capture(
        root, "baseline", fetch=_provider([]), limiter=NoWait()
    )
    assert not baseline_result["errors"]
    baseline = sec_source.build(root, "baseline")
    retrievals = pd.read_parquet(baseline / "retrievals.parquet")
    legacy_objects = {
        row.source_sha256: (baseline / row.object_path).absolute()
        for row in retrievals.itertuples(index=False)
    }

    task_id = "legacy-reuse"
    plan_path = _plan(tmp_path / "incremental-plan.json")
    plan = json.loads(plan_path.read_bytes())
    plan.update(shared_objects=True, collection_scope_ciks=[CIK])
    plan["collection_task"] = {
        "schema": request_budget.TASK_SCHEMA,
        "task_id": task_id,
        "scope_sha256": sec.digest(sec.encoded({"workflow": "sec-source", "ciks": [CIK]})),
        "request_limit": 3,
        "storage_limit_bytes": 1,
        "decision_id": task_id,
        "decision_sha256": sec.digest(task_id.encode()),
        "approved_at": "2026-11-26T12:00:00+00:00",
    }
    plan["refresh_baseline"] = {
        "path": baseline.relative_to(root).as_posix(),
        "manifest_sha256": sec.digest((baseline / "manifest.json").read_bytes()),
        "reconcile_after_days": 30,
    }
    plan_path.write_bytes(sec.encoded(plan))
    sec_source.initialize(root, task_id, plan_path)
    calls = []
    fixture = _provider(calls, retrieved="2026-11-26T12:00:01+00:00")

    def fetch(url, agent, *, max_body, attempt_authorizer, attempt_recorder):
        attempt = attempt_authorizer(url)
        raw, receipts = fixture(url, agent, max_body=max_body)
        attempt_recorder(attempt, "HTTP_RESPONSE", receipts[-1])
        return raw, receipts

    result = sec_source.capture(
        root,
        task_id,
        fetch=fetch,
        limiter=NoWait(),
        legacy_objects=legacy_objects,
    )

    assert not result["errors"]
    assert len(calls) == request_budget.audit(root, task_id)["attempts_consumed"] == 1
    assert request_budget.reserved_bytes(root, task_id) == 0
    shared = root / sec_source.SHARED_ROOT
    candidate = sec_source.build(
        root, task_id, legacy_objects=legacy_objects
    )
    assert sec_source.verify(
        candidate, shared_root=shared, legacy_objects=legacy_objects
    )["retrievals"] == 4
    assert not list(shared.rglob("*.gz"))


def test_shared_capture_fails_closed_for_corrupt_mapped_legacy_object(tmp_path):
    raw = _provider([])(f"https://data.sec.gov/submissions/CIK{CIK}.json", "test", max_body=1024 * 1024)[0]
    digest = sec.digest(raw)
    legacy = tmp_path / "corrupt.gz"
    legacy.write_bytes(gzip.compress(b"wrong payload", mtime=0))
    plan_path = _plan(tmp_path / "plan.json")
    plan = json.loads(plan_path.read_bytes())
    plan["shared_objects"] = True
    plan["collection_task"] = {
        "schema": request_budget.TASK_SCHEMA,
        "task_id": "corrupt-mapping",
        "scope_sha256": sec.digest(sec.encoded({"workflow": "sec-source", "ciks": [CIK]})),
        "request_limit": 3,
        "storage_limit_bytes": 4096,
        "decision_id": "corrupt-mapping",
        "decision_sha256": sec.digest(b"corrupt-mapping"),
        "approved_at": "2026-11-26T12:00:00+00:00",
    }
    plan_path.write_bytes(sec.encoded(plan))
    root = tmp_path / "data"
    sec_source.initialize(root, "corrupt-mapping", plan_path)
    fixture = _provider([])

    def fetch(url, agent, *, max_body, attempt_authorizer, attempt_recorder):
        attempt = attempt_authorizer(url)
        raw, receipts = fixture(url, agent, max_body=max_body)
        attempt_recorder(attempt, "HTTP_RESPONSE", receipts[-1])
        return raw, receipts

    result = sec_source.capture(
        root,
        "corrupt-mapping",
        fetch=fetch,
        limiter=NoWait(),
        legacy_objects={digest: legacy.absolute()},
    )

    assert next(iter(result["errors"].values()))["type"] == "ObjectStoreError"
    assert not list((root / sec_source.SHARED_ROOT).rglob("*.gz"))


def test_submissions_first_detects_amendments_and_periodic_refresh():
    def submissions(accessions, forms, count):
        return {"cik": CIK, "filings": {
            "recent": {"accessionNumber": accessions, "form": forms},
            "files": [{"name": f"CIK{CIK}-submissions-001.json", "filingCount": count}],
        }}

    before = submissions(["a"], ["10-Q"], 3)
    args = {"facts_retrieved_at": "2026-11-25T00:00:00Z", "reconcile_after_days": 30}
    unchanged = sec_source.refresh_decision(before, before, scanned_at="2026-11-26T00:00:00Z", **args)
    assert not unchanged["companyfacts_refresh"]
    assert unchanged["historical_indexes_eligible_for_reuse"] == [f"CIK{CIK}-submissions-001.json"]
    after = submissions(["a", "b", "c"], ["10-Q", "10-Q/A", "8-K"], 4)
    change = sec_source.refresh_decision(before, after, scanned_at="2026-11-26T00:00:00Z", **args)
    assert change["financial_accessions_to_check"] == ["b"]
    assert change["historical_indexes_to_check"] == [f"CIK{CIK}-submissions-001.json"]
    overdue = sec_source.refresh_decision(before, before, scanned_at="2026-12-25T00:00:00Z", **args)
    assert overdue["reasons"] == ["PERIODIC_RECONCILIATION_DUE"]


def test_disjoint_batches_share_request_and_payload_limits(tmp_path):
    root = tmp_path / "data"
    other_cik = "0000789019"
    cohorts = [CIK, other_cik]
    scope = sec.digest(sec.encoded({"workflow": "sec-source", "ciks": cohorts}))
    task = {
        "schema": request_budget.TASK_SCHEMA, "task_id": "shared-approval",
        "scope_sha256": scope, "request_limit": 3, "storage_limit_bytes": 4096,
        "decision_id": "aggregate", "decision_sha256": "e" * 64,
        "approved_at": "2026-11-25T12:00:00+00:00",
    }
    calls = []
    fixture = _provider(calls)

    def fetch(url, agent, *, max_body, attempt_authorizer, attempt_recorder):
        attempt = attempt_authorizer(url)
        raw, receipts = fixture(url, agent, max_body=max_body)
        attempt_recorder(attempt, "HTTP_RESPONSE", receipts[-1])
        return raw, receipts

    for number, cik in enumerate(cohorts):
        path = _plan(tmp_path / f"plan-{number}.json")
        plan = json.loads(path.read_bytes())
        plan.update(collection_task=task, shared_objects=True, collection_scope_ciks=cohorts)
        plan["issuers"][0].update(cik=cik, issuer_id=f"sec:{cik}")
        path.write_bytes(sec.encoded(plan))
        run = f"batch-{number}"
        sec_source.initialize(root, run, path)
        result = sec_source.capture(root, run, fetch=fetch, limiter=NoWait())
        if number == 0:
            assert not result["errors"]
            first_candidate = sec_source.build(root, run)
            first_manifest = (first_candidate / "manifest.json").read_bytes()
        else:
            assert next(iter(result["errors"].values()))["type"] == "BudgetExhausted"

    assert len(calls) == 3
    assert request_budget.audit(root, "shared-approval")["attempts_consumed"] == 3
    used = request_budget.reserved_bytes(root, "shared-approval")
    assert 0 < used < 4096
    with pytest.raises(request_budget.BudgetError, match="storage limit"):
        request_budget.reserve_object(root, "shared-approval", "f" * 64, 4097 - used)
    assert request_budget.reserved_bytes(root, "shared-approval") == used
    replay = sec_source.build(root, "batch-0", output=tmp_path / "replay")
    assert (replay / "manifest.json").read_bytes() == first_manifest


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
