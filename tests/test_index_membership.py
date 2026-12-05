import json

import pytest

from carina import index_membership


SOURCE = {
    "source_id": "official-index-news",
    "archive_url": "https://press.example.test/archive",
    "allowed_host": "press.example.test",
    "match_terms": ["S&P 500", "S-P-500"],
    "max_bytes": 100_000,
}


def fake_fetch(url, *, max_bytes, allowed_host):
    assert allowed_host == "press.example.test" and max_bytes == 100_000
    if url.endswith("/archive"):
        raw = b"""<html><body>
        <a href="/2026-11-20-One-Set-to-Join-S-P-500">One joins</a>
        <a href="/other">Unrelated release</a>
        <a href="https://evil.test/S-P-500">Wrong host</a>
        </body></html>"""
    else:
        raw = b"<html><body>One will replace Two before trading opens.</body></html>"
    return raw, {
        "requested_url": url,
        "final_url": url,
        "retrieved_at": "2026-11-21T12:00:00+00:00",
        "content_type": "text/html",
        "bytes": len(raw),
        "sha256": index_membership.digest(raw),
        "status": 200,
    }


def test_capture_preserves_evidence_and_deduplicates_urls(tmp_path, monkeypatch):
    monkeypatch.setattr(index_membership, "sources", lambda: [SOURCE])
    first = index_membership.capture(tmp_path, "first", fake_fetch)
    assert first["new_announcements"] == 1
    staged = tmp_path / index_membership.STAGED
    assert index_membership.verify(staged) == {"status": "VERIFIED", "announcements": 1}
    catalog = json.loads((staged / "announcements.json").read_text())
    assert catalog[0]["acceptance_status"] == "UNREVIEWED_SOURCE_EVIDENCE"
    assert (staged / catalog[0]["capture_path"]).read_bytes().startswith(b"<html>")

    second = index_membership.capture(tmp_path, "second", fake_fetch)
    assert second["new_announcements"] == 0
    manifest = json.loads((staged / "manifest.json").read_text())
    assert manifest["lineage"] == [first["manifest_sha256"]]


def test_capture_is_immutable_and_tampering_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(index_membership, "sources", lambda: [SOURCE])
    index_membership.capture(tmp_path, "first", fake_fetch)
    with pytest.raises(ValueError, match="already exists"):
        index_membership.capture(tmp_path, "first", fake_fetch)
    staged = tmp_path / index_membership.STAGED
    catalog = json.loads((staged / "announcements.json").read_text())
    (staged / catalog[0]["capture_path"]).write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        index_membership.verify(staged)


def test_source_configuration_is_https_allowlisted(monkeypatch):
    bad = dict(SOURCE, archive_url="http://press.example.test/archive")
    monkeypatch.setattr(
        index_membership.settings,
        "collection",
        lambda: {"index_membership_sources": [bad]},
    )
    with pytest.raises(ValueError, match="allowlisted HTTPS"):
        index_membership.sources()
