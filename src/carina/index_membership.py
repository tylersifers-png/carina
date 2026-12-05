"""Capture official public index-announcement evidence without accepting membership."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
from urllib.parse import urljoin, urlparse

from lxml import html
import requests

from carina import common, dataset, settings


SCHEMA = "index-membership-evidence-1.0"
STAGED = "staged/index-membership-evidence"
RUNS = "runs/index-membership"


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sources() -> list[dict]:
    rows = settings.collection().get("index_membership_sources", [])
    identifiers = [row.get("source_id") for row in rows]
    if not rows or len(identifiers) != len(set(identifiers)):
        raise ValueError("index_membership_sources must be nonempty and unique")
    required = {"source_id", "archive_url", "allowed_host", "match_terms", "max_bytes"}
    for row in rows:
        if set(row) != required:
            raise ValueError("Invalid index-membership source configuration")
        parsed = urlparse(row["archive_url"])
        if parsed.scheme != "https" or parsed.hostname != row["allowed_host"]:
            raise ValueError("Index-membership archive must use its allowlisted HTTPS host")
        if not row["match_terms"] or row["max_bytes"] <= 0:
            raise ValueError("Invalid source match terms or byte bound")
    return rows


def fetch(url: str, *, max_bytes: int, allowed_host: str) -> tuple[bytes, dict]:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != allowed_host:
        raise ValueError("Refusing non-allowlisted announcement URL")
    response = requests.get(
        url,
        timeout=30,
        headers={"User-Agent": "Carina index evidence capture contact@example.invalid"},
        stream=True,
    )
    response.raise_for_status()
    final = urlparse(response.url)
    if final.scheme != "https" or final.hostname != allowed_host:
        raise ValueError("Index source redirected outside the allowlisted HTTPS host")
    content_type = response.headers.get("Content-Type", "").split(";", 1)[0].lower()
    if content_type not in {"text/html", "application/xhtml+xml"}:
        raise ValueError("Index source returned an unsupported content type")
    length = response.headers.get("Content-Length")
    if length and int(length) > max_bytes:
        raise ValueError("Index source violated the byte bound")
    chunks = []
    size = 0
    for chunk in response.iter_content(chunk_size=64 * 1024):
        size += len(chunk)
        if size > max_bytes:
            raise ValueError("Index source violated the byte bound")
        chunks.append(chunk)
    raw = b"".join(chunks)
    if not raw:
        raise ValueError("Index source violated the byte bound")
    return raw, {
        "requested_url": url,
        "final_url": response.url,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "content_type": content_type,
        "bytes": len(raw),
        "sha256": digest(raw),
        "status": response.status_code,
    }


def _normalized(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())


def discover(raw: bytes, archive_url: str, terms: list[str], allowed_host: str) -> list[dict]:
    document = html.fromstring(raw)
    wanted = [_normalized(term) for term in terms]
    found = {}
    for anchor in document.xpath("//a[@href]"):
        url = urljoin(archive_url, anchor.get("href"))
        parsed = urlparse(url)
        title = " ".join(anchor.text_content().split())
        searchable = _normalized(title + " " + parsed.path)
        if (
            parsed.scheme == "https"
            and parsed.hostname == allowed_host
            and any(term in searchable for term in wanted)
        ):
            found[url] = {"url": url, "archive_title": title}
    return [found[url] for url in sorted(found)]


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(common.encoded(value))


def verify(root: Path) -> dict:
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_bytes())
    if manifest.get("schema") != SCHEMA or manifest.get("status") != "VERIFIED":
        raise ValueError("Invalid index-membership evidence manifest")
    dataset.verify_files(root, manifest)
    catalog = json.loads((root / "announcements.json").read_bytes())
    urls = [row["url"] for row in catalog]
    if len(urls) != len(set(urls)):
        raise ValueError("Duplicate announcement URL")
    for row in catalog:
        raw = (root / row["capture_path"]).read_bytes()
        if digest(raw) != row["sha256"]:
            raise ValueError("Announcement capture hash mismatch")
    return {"status": "VERIFIED", "announcements": len(catalog)}


def capture(root: Path, run_id: str, fetcher=fetch) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", run_id or ""):
        raise ValueError("Invalid index-membership run ID")
    root = Path(root)
    run = root / RUNS / run_id
    if run.exists():
        raise ValueError("Index-membership run already exists")
    run.mkdir(parents=True)
    staged = root / STAGED
    dataset.recover(staged)
    candidate = run / "candidate"
    prior_head = None
    if staged.exists():
        verify(staged)
        prior_head = dataset.manifest_digest(staged)
        shutil.copytree(staged, candidate)
        (candidate / "manifest.json").unlink()
        catalog = json.loads((candidate / "announcements.json").read_bytes())
    else:
        candidate.mkdir()
        catalog = []
    known = {row["url"] for row in catalog}
    scans = []
    added = []
    for source in sources():
        archive_raw, archive_receipt = fetcher(
            source["archive_url"],
            max_bytes=source["max_bytes"],
            allowed_host=source["allowed_host"],
        )
        archive_path = f"scans/{run_id}/{source['source_id']}.html"
        receipt_path = f"scans/{run_id}/{source['source_id']}.receipt.json"
        (candidate / archive_path).parent.mkdir(parents=True, exist_ok=True)
        (candidate / archive_path).write_bytes(archive_raw)
        _write(candidate / receipt_path, archive_receipt)
        discovered = discover(
            archive_raw,
            source["archive_url"],
            source["match_terms"],
            source["allowed_host"],
        )
        scans.append(
            {
                "source_id": source["source_id"],
                "archive_capture_path": archive_path,
                "archive_receipt_path": receipt_path,
                "discovered": len(discovered),
            }
        )
        for item in discovered:
            if item["url"] in known:
                continue
            raw, receipt = fetcher(
                item["url"],
                max_bytes=source["max_bytes"],
                allowed_host=source["allowed_host"],
            )
            object_hash = digest(raw)
            capture_path = f"objects/{object_hash}.html"
            receipt_object_path = (
                f"objects/{object_hash}.{digest(item['url'].encode())[:12]}.receipt.json"
            )
            (candidate / "objects").mkdir(exist_ok=True)
            (candidate / capture_path).write_bytes(raw)
            _write(candidate / receipt_object_path, receipt)
            row = {
                "source_id": source["source_id"],
                "url": item["url"],
                "archive_title": item["archive_title"],
                "capture_path": capture_path,
                "receipt_path": receipt_object_path,
                "sha256": object_hash,
                "retrieved_at": receipt["retrieved_at"],
                "acceptance_status": "UNREVIEWED_SOURCE_EVIDENCE",
            }
            catalog.append(row)
            added.append(row)
            known.add(item["url"])
    catalog.sort(key=lambda row: row["url"])
    _write(candidate / "announcements.json", catalog)
    _write(candidate / f"scans/{run_id}/scan.json", {"run_id": run_id, "sources": scans, "new": len(added)})
    manifest = {
        "schema": SCHEMA,
        "status": "VERIFIED",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "lineage": [prior_head] if prior_head else [],
        "files": dataset.inventory(candidate),
    }
    _write(candidate / "manifest.json", manifest)
    verify(candidate)
    staged.parent.mkdir(parents=True, exist_ok=True)
    dataset.swap_in(candidate, staged)
    result = {
        "status": "VERIFIED",
        "run_id": run_id,
        "new_announcements": len(added),
        "total_announcements": len(catalog),
        "manifest_sha256": dataset.manifest_digest(staged),
    }
    _write(run / "receipt.json", result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    capture_parser = sub.add_parser("capture")
    capture_parser.add_argument("--run-id", required=True)
    sub.add_parser("verify")
    args = parser.parse_args(argv)
    if args.command == "capture":
        result = capture(settings.data(), args.run_id)
    else:
        result = verify(settings.data() / STAGED)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
