import json
from pathlib import Path

import pytest

from carina import common as sec, sec_taxonomy


class _Response:
    status_code = 200
    headers = {"Content-Type": "application/xml"}

    def __init__(self, raw):
        self.raw = raw

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def iter_content(self, _):
        yield self.raw


def _decision(tmp_path: Path):
    urls = [f"https://www.xbrl.org/test/dependency-{index:02}.xsd" for index in range(39)]
    proposal = {
        "schema": sec_taxonomy.PROPOSAL_SCHEMA,
        "status": "REVIEW_REQUIRED_NO_NETWORK_AUTHORIZED",
        "stage2_manifest_sha256": "a" * 64,
        "stage2_manifest_schema": "carina-sec-filing-archive-1.0",
        "dependency_scope_sha256": sec.digest(sec.encoded(urls)),
        "unique_urls": 39,
        "references": 39,
        "affected_accessions": 1,
        "hosts": {"www.xbrl.org": 39},
        "source_restrictions": {},
        "proposed_budget": {
            "max_attempts": 117,
            "max_compressed_bytes": 256 * 1024 * 1024,
        },
        "phases": [],
        "package_strategy": {},
        "dependencies": [
            {
                "url": url, "host": "www.xbrl.org", "scheme": "https",
                "references": 1, "affected_accessions": ["0000000001-24-000001"],
                "reasons": ["EXTERNAL_DEPENDENCY_NOT_CAPTURED"],
                "status": "AWAITING_APPROVAL", "expected_sha256": "",
                "expected_bytes": None,
            }
            for url in urls
        ],
    }
    proposal_path = tmp_path / "proposal.json"
    proposal_path.write_bytes(sec.encoded(proposal))
    approval = {
        "schema": sec_taxonomy.APPROVAL_SCHEMA,
        "decision_id": "fixture-taxonomy-approval",
        "approved_at": "2026-11-29T00:00:00Z",
        "proposal_sha256": sec.digest(proposal_path.read_bytes()),
        "dependency_scope_sha256": proposal["dependency_scope_sha256"],
        "approved_urls": 39,
        "request_limit": 117,
        "compressed_storage_limit_bytes": 256 * 1024 * 1024,
        "exact_historical_versions_only": True,
        "transitive_dependencies_require_separate_approval": True,
        "authorized_scope": "TAXONOMY_DEPENDENCIES_ONLY",
    }
    approval_path = tmp_path / "approval.json"
    approval_path.write_bytes(sec.encoded(approval))
    return proposal_path, approval_path


def test_approved_capture_is_budgeted_reusable_and_offline_inspected(tmp_path, monkeypatch):
    proposal, approval = _decision(tmp_path)
    raw = b'''<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"
      targetNamespace="https://www.xbrl.org/test/2026"/>'''
    calls = []

    def get(url, **_):
        calls.append(url)
        return _Response(raw)

    monkeypatch.setattr(sec_taxonomy.requests, "get", get)
    first = sec_taxonomy.capture(tmp_path, "first", proposal, approval)
    assert first["captured"] == 39
    assert first["attempts_consumed"] == 39
    second = sec_taxonomy.capture(tmp_path, "second", proposal, approval)
    assert second["captured"] == 39
    assert second["attempts_consumed"] == 39
    assert len(calls) == 39

    archive = sec_taxonomy.build_archive(
        tmp_path, "second", proposal, approval, tmp_path / "archive"
    )
    report = sec_taxonomy.verify_archive(archive)
    assert report["status"] == "VERIFIED"
    assert report["resources"] == 39
    assert report["remaining_dependencies"] == 0
    assert report["attempts"] == 39


def test_approval_is_bound_to_exact_proposal(tmp_path):
    proposal, approval = _decision(tmp_path)
    value = json.loads(proposal.read_text())
    value["references"] = 40
    proposal.write_bytes(sec.encoded(value))
    with pytest.raises(sec_taxonomy.TaxonomyError, match="another proposal"):
        sec_taxonomy.capture(tmp_path, "bad", proposal, approval)


def test_only_same_resource_http_to_https_redirect_is_automatic():
    assert sec_taxonomy._verified_redirect(
        "http://www.xbrl.org/a.xsd", "https://www.xbrl.org/a.xsd"
    )
    assert sec_taxonomy._verified_redirect(
        "http://xbrl.us/a.xsd", "https://taxonomies.xbrl.us/a.xsd"
    )
    assert not sec_taxonomy._verified_redirect(
        "http://www.xbrl.org/a.xsd", "https://xbrl.sec.gov/a.xsd"
    )
    assert not sec_taxonomy._verified_redirect(
        "http://www.xbrl.org/a.xsd", "https://www.xbrl.org/newer.xsd"
    )
