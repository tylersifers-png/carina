"""Plan, capture, build, and verify immutable XBRL taxonomy dependencies."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import gzip
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import time
from urllib.parse import urljoin, urlparse

from lxml import etree
import pandas as pd
import requests

from carina import common as sec, dataset, request_budget, store


PROPOSAL_SCHEMA = "carina-sec-taxonomy-acquisition-proposal-1.0"
APPROVAL_SCHEMA = "carina-sec-taxonomy-acquisition-approval-1.0"
RUN_SCHEMA = "carina-sec-taxonomy-run-1.0"
ARCHIVE_SCHEMA = "carina-sec-taxonomy-archive-1.0"
REMAINING_SCHEMA = "carina-sec-taxonomy-remaining-dependencies-1.0"
TRANSITIVE_PROPOSAL_SCHEMA = "carina-sec-taxonomy-transitive-proposal-1.0"
RUNS = "runs/sec-taxonomy"
OBJECT_PREFIX = "objects/sha256"
ALLOWED_HOSTS = {
    "xbrl.sec.gov", "xbrl.fasb.org", "xbrl.us", "taxonomies.xbrl.us",
    "www.xbrl.org",
}
ALLOWED_CONTENT_TYPES = {
    "application/xml", "application/xsd+xml", "application/octet-stream",
    "text/plain", "text/xml",
}
MAX_PROPOSED_ATTEMPTS = 117
MAX_PROPOSED_COMPRESSED_BYTES = 256 * 1024 * 1024
MAX_RESOURCE_BYTES = 64 * 1024 * 1024
MAX_REDIRECTS_AND_RETRIES = 3
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
VERIFIED_HOST_RELOCATIONS = {("xbrl.us", "taxonomies.xbrl.us")}


class TaxonomyError(ValueError):
    """A taxonomy proposal, capture, or archive is unsafe or inconsistent."""


def _read(path: Path) -> dict:
    value = json.loads(Path(path).read_bytes())
    if not isinstance(value, dict):
        raise TaxonomyError(f"Expected JSON object: {path}")
    return value


def _safe_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.netloc not in ALLOWED_HOSTS:
        raise TaxonomyError("Unapproved taxonomy dependency URL")
    if parsed.query or parsed.fragment or not parsed.path.endswith((".xsd", ".xml")):
        raise TaxonomyError("Taxonomy URL is not a canonical XML dependency")


def _version(value: str) -> str:
    for part in reversed([item for item in value.rstrip("/").split("/") if item]):
        if any(character.isdigit() for character in part):
            return part.rsplit(".", 1)[0]
    return ""


def _runtime() -> dict[str, str]:
    result = {"python": os.sys.version.split()[0], "carina": sec.code_version()}
    for package in ("pandas", "pyarrow", "lxml", "requests"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "missing"
    return result


def _code_binding() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {
        name: sec.digest((root / name).read_bytes())
        for name in ("sec_taxonomy.py", "request_budget.py", "dataset.py", "common.py")
    }


def proposal(stage2: Path) -> dict:
    stage2 = Path(stage2)
    manifest = _read(stage2 / "manifest.json")
    dependencies = pd.read_parquet(stage2 / "dependencies.parquet")
    missing = dependencies.loc[dependencies["status"].ne("CAPTURED")].copy()
    rows = []
    for url, group in missing.groupby("url", sort=True):
        _safe_url(url)
        parsed = urlparse(url)
        rows.append(
            {
                "url": url,
                "host": parsed.netloc,
                "scheme": parsed.scheme,
                "references": len(group),
                "affected_accessions": sorted(group["source_accession"].unique()),
                "reasons": sorted(group["reason"].unique()),
                "status": "AWAITING_APPROVAL",
                "expected_sha256": "",
                "expected_bytes": None,
            }
        )
    scope_sha = sec.digest(sec.encoded([row["url"] for row in rows]))
    return {
        "schema": PROPOSAL_SCHEMA,
        "status": "REVIEW_REQUIRED_NO_NETWORK_AUTHORIZED",
        "stage2_manifest_sha256": sec.digest((stage2 / "manifest.json").read_bytes()),
        "stage2_manifest_schema": manifest.get("schema"),
        "dependency_scope_sha256": scope_sha,
        "unique_urls": len(rows),
        "references": int(missing.shape[0]),
        "affected_accessions": int(missing["source_accession"].nunique()),
        "hosts": dict(Counter(row["host"] for row in rows)),
        "source_restrictions": {
            "allowed_hosts": sorted(ALLOWED_HOSTS),
            "preserve_exact_historical_version": True,
            "allow_http_to_https_equivalence_only_with_evidence": True,
            "uncontrolled_recursive_fetch": False,
        },
        "proposed_budget": {
            "first_attempts": len(rows),
            "max_attempts": MAX_PROPOSED_ATTEMPTS,
            "max_attempts_per_url": MAX_REDIRECTS_AND_RETRIES,
            "max_compressed_bytes": MAX_PROPOSED_COMPRESSED_BYTES,
            "authorized": False,
        },
        "phases": [
            {
                "phase": 1,
                "description": "Capture the exact currently known dependency URLs or proven exact-version official packages.",
                "authorization": "REQUIRED",
            },
            {
                "phase": 2,
                "description": "Scan Phase 1 bytes offline and submit newly discovered transitive URLs for a separate decision.",
                "authorization": "SEPARATE_DECISION_REQUIRED",
            },
        ],
        "package_strategy": {
            "preferred": "Exact-version official taxonomy packages with catalog mappings",
            "fallback": "Direct capture of each exact referenced URL",
            "note": "A package may replace direct requests only when its version and URL mapping are proven exact.",
        },
        "dependencies": rows,
    }


def write_proposal(stage2: Path, output: Path) -> dict:
    output = Path(output)
    if output.exists():
        raise TaxonomyError("Dependency proposal destination already exists")
    value = proposal(stage2)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(sec.encoded(value))
    return value


def _approval(proposal_path: Path, approval_path: Path) -> tuple[dict, dict, str, dict]:
    proposal_value = _read(proposal_path)
    approval = _read(approval_path)
    proposal_sha = sec.digest(Path(proposal_path).read_bytes())
    approval_sha = sec.digest(Path(approval_path).read_bytes())
    required = {
        "schema", "decision_id", "approved_at", "proposal_sha256",
        "dependency_scope_sha256", "approved_urls", "request_limit",
        "compressed_storage_limit_bytes", "exact_historical_versions_only",
        "transitive_dependencies_require_separate_approval", "authorized_scope",
    }
    if set(approval) != required or approval.get("schema") != APPROVAL_SCHEMA:
        raise TaxonomyError("Unexpected taxonomy approval")
    proposal_schema = proposal_value.get("schema")
    if proposal_schema not in {PROPOSAL_SCHEMA, TRANSITIVE_PROPOSAL_SCHEMA}:
        raise TaxonomyError("Unexpected taxonomy proposal")
    if approval["proposal_sha256"] != proposal_sha:
        raise TaxonomyError("Taxonomy approval is bound to another proposal")
    if approval["dependency_scope_sha256"] != proposal_value["dependency_scope_sha256"]:
        raise TaxonomyError("Taxonomy approval scope mismatch")
    if approval["approved_urls"] != proposal_value["unique_urls"]:
        raise TaxonomyError("Taxonomy approval URL count mismatch")
    proposed_budget = proposal_value.get("proposed_budget", {})
    if (
        approval["request_limit"] != proposed_budget.get("max_attempts")
        or approval["compressed_storage_limit_bytes"]
        != proposed_budget.get("max_compressed_bytes")
    ):
        raise TaxonomyError("Taxonomy approval budget mismatch")
    if approval["exact_historical_versions_only"] is not True or approval["transitive_dependencies_require_separate_approval"] is not True:
        raise TaxonomyError("Taxonomy approval weakened historical dependency controls")
    if approval["authorized_scope"] != "TAXONOMY_DEPENDENCIES_ONLY":
        raise TaxonomyError("Taxonomy approval scope is not acquisition-only")
    stamp = datetime.fromisoformat(str(approval["approved_at"]).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise TaxonomyError("Taxonomy approval timestamp lacks timezone")
    task_id = (
        "sec-taxonomy-stage3-pilot-2026-11-29"
        if proposal_schema == PROPOSAL_SCHEMA
        else "sec-taxonomy-stage3-transitive-2026-11-29"
    )
    task = request_budget.normalize_task(
        {
            "schema": request_budget.TASK_SCHEMA,
            "task_id": task_id,
            "scope_sha256": proposal_sha,
            "request_limit": approval["request_limit"],
            "storage_limit_bytes": approval["compressed_storage_limit_bytes"],
            "decision_id": approval["decision_id"],
            "decision_sha256": approval_sha,
            "approved_at": approval["approved_at"],
        },
        proposal_sha,
    )
    return proposal_value, approval, approval_sha, task


def _run_path(root: Path, run_id: str) -> Path:
    if not RUN_ID.fullmatch(run_id):
        raise TaxonomyError("Invalid taxonomy run ID")
    return store.path_for(Path(root), f"{RUNS}/{run_id}")


def _state(root: Path, run_id: str, proposal_path: Path, approval_path: Path) -> dict:
    _, _, approval_sha, task = _approval(proposal_path, approval_path)
    request_budget.register(root, task)
    path = _run_path(root, run_id) / "state.json"
    if path.exists():
        state = _read(path)
        expected = (sec.digest(Path(proposal_path).read_bytes()), approval_sha, task["task_id"])
        actual = (state.get("proposal_sha256"), state.get("approval_sha256"), state.get("task_id"))
        if state.get("schema") != RUN_SCHEMA or actual != expected:
            raise TaxonomyError("Taxonomy run is bound to another approved task")
        return state
    run = path.parent
    if run.exists() and any(run.iterdir()):
        raise TaxonomyError("Taxonomy run destination is not empty")
    run.mkdir(parents=True, exist_ok=True)
    state = {
        "schema": RUN_SCHEMA,
        "run_id": run_id,
        "proposal_sha256": sec.digest(Path(proposal_path).read_bytes()),
        "approval_sha256": approval_sha,
        "task_id": task["task_id"],
        "created_at": sec.now(),
        "updated_at": sec.now(),
        "status": "CAPTURE_PENDING",
        "results": {},
    }
    store.replace_generated(path, sec.encoded(state))
    return state


def _save_state(root: Path, run_id: str, state: dict) -> None:
    state["updated_at"] = sec.now()
    store.replace_generated(_run_path(root, run_id) / "state.json", sec.encoded(state))


def _object_relative(sha256: str) -> str:
    sec.identity(sha256)
    return f"{OBJECT_PREFIX}/{sha256[:2]}/{sha256}.xml.gz"


def _xml_metadata(raw: bytes, source_url: str) -> tuple[str, str]:
    parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)
    try:
        root = etree.fromstring(raw, parser=parser)
    except etree.XMLSyntaxError as exc:
        raise TaxonomyError("Taxonomy response is not secure, well-formed XML") from exc
    namespace = str(root.get("targetNamespace") or etree.QName(root).namespace or "")
    return namespace, _version(namespace or source_url)


def _content_type(headers) -> str:
    return str(headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()


def _verified_redirect(source_url: str, target_url: str) -> bool:
    source, target = urlparse(source_url), urlparse(target_url)
    return (
        source.scheme == "http" and target.scheme == "https"
        and (
            source.netloc == target.netloc
            or (source.netloc, target.netloc) in VERIFIED_HOST_RELOCATIONS
        )
        and source.path == target.path
        and not target.query and not target.fragment
    )


def _request(
    root: Path, state: dict, source_url: str, user_agent: str,
    max_attempts: int = MAX_REDIRECTS_AND_RETRIES,
) -> dict:
    current = source_url
    attempts = []
    for _ in range(max_attempts):
        _safe_url(current)
        attempt_id = request_budget.authorize(root, state["task_id"], state["run_id"], current)
        started = sec.now()
        receipt = {"source_url": source_url, "requested_url": current, "requested_at": started}
        try:
            with requests.get(
                current,
                headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
                timeout=(10, 45), stream=True, allow_redirects=False,
            ) as response:
                raw = bytearray()
                for chunk in response.iter_content(65536):
                    raw.extend(chunk)
                    if len(raw) > MAX_RESOURCE_BYTES:
                        raise TaxonomyError("Taxonomy response exceeds per-resource bound")
                receipt.update(
                    retrieved_at=sec.now(), http_status=response.status_code,
                    bytes=len(raw), sha256=sec.digest(raw),
                    content_type=response.headers.get("Content-Type"),
                    etag=response.headers.get("ETag"),
                    last_modified=response.headers.get("Last-Modified"),
                    location=response.headers.get("Location"),
                )
                request_budget.record_outcome(root, attempt_id, "HTTP_RESPONSE", receipt)
                attempts.append(receipt)
                if response.status_code in {301, 302, 307, 308}:
                    target = urljoin(current, response.headers.get("Location") or "")
                    if not _verified_redirect(current, target):
                        return {"status": "UNVERIFIED_RELOCATION", "attempts": attempts, "final_url": current}
                    current = target
                    continue
                if response.status_code == 200:
                    content_type = _content_type(response.headers)
                    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
                        return {"status": "INVALID_CONTENT_TYPE", "attempts": attempts, "final_url": current}
                    namespace, version = _xml_metadata(bytes(raw), source_url)
                    return {
                        "status": "CAPTURED", "attempts": attempts,
                        "final_url": current, "raw": bytes(raw),
                        "taxonomy_namespace": namespace, "taxonomy_version": version,
                    }
                if response.status_code not in {429, 500, 502, 503, 504}:
                    return {"status": f"HTTP_{response.status_code}", "attempts": attempts, "final_url": current}
                retry_after = response.headers.get("Retry-After", "")
                delay = int(retry_after) if retry_after.isdigit() else 2
                if delay > 30:
                    return {"status": "DEFERRED_RETRY_AFTER", "attempts": attempts, "final_url": current}
        except (requests.RequestException, TaxonomyError) as exc:
            receipt.update(retrieved_at=sec.now(), error_type=type(exc).__name__, error=str(exc)[:1000])
            request_budget.record_outcome(root, attempt_id, "REQUEST_ERROR", receipt)
            attempts.append(receipt)
        if len(attempts) < max_attempts:
            time.sleep(2)
    return {"status": "ATTEMPTS_EXHAUSTED", "attempts": attempts, "final_url": current}


def _reuse_result(root: Path, state: dict, source_url: str) -> dict | None:
    runs = store.path_for(root, RUNS)
    if not runs.exists():
        return None
    for state_path in sorted(runs.glob("*/state.json")):
        other = _read(state_path)
        if other.get("run_id") == state["run_id"] or other.get("task_id") != state["task_id"]:
            continue
        result = other.get("results", {}).get(source_url)
        if not result or result.get("status") != "CAPTURED":
            continue
        source = state_path.parent / result["object_path"]
        compressed = source.read_bytes()
        raw = gzip.decompress(compressed)
        if sec.digest(raw) != result["source_sha256"]:
            raise TaxonomyError("Reusable taxonomy object failed verification")
        target = _run_path(root, state["run_id"]) / result["object_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        sec.write(target, compressed)
        reused = dict(result)
        reused["reused_from_run_id"] = other["run_id"]
        reused["reused_without_request"] = True
        return reused
    return None


def capture(
    root: Path, run_id: str, proposal_path: Path, approval_path: Path,
    user_agent: str = sec.UA,
) -> dict:
    root = Path(root)
    state = _state(root, run_id, proposal_path, approval_path)
    proposal_value = _read(proposal_path)
    run = _run_path(root, run_id)
    for dependency in proposal_value["dependencies"]:
        source_url = dependency["url"]
        if state["results"].get(source_url, {}).get("status") == "CAPTURED":
            continue
        reused = _reuse_result(root, state, source_url)
        if reused is not None:
            state["results"][source_url] = reused
            _save_state(root, run_id, state)
            continue
        try:
            prior = state["results"].get(source_url, {})
            prior_attempts = prior.get("attempts", [])
            remaining_attempts = MAX_REDIRECTS_AND_RETRIES - len(prior_attempts)
            if remaining_attempts <= 0:
                prior["status"] = "ATTEMPTS_EXHAUSTED"
                state["results"][source_url] = prior
                _save_state(root, run_id, state)
                continue
            result = _request(
                root, state, source_url, user_agent,
                max_attempts=remaining_attempts,
            )
            result["attempts"] = [*prior_attempts, *result.get("attempts", [])]
        except request_budget.BudgetExhausted:
            state["status"] = "BLOCKED_BUDGET_EXHAUSTED"
            _save_state(root, run_id, state)
            break
        raw = result.pop("raw", None)
        if raw is not None:
            sha256 = sec.digest(raw)
            compressed = gzip.compress(raw, compresslevel=9, mtime=0)
            existing_bytes = sum(
                path.stat().st_size for path in (run / OBJECT_PREFIX).rglob("*.gz")
            ) if (run / OBJECT_PREFIX).exists() else 0
            target = run / _object_relative(sha256)
            added = 0 if target.exists() else len(compressed)
            storage_limit = int(
                request_budget.audit(root, state["task_id"])["task"]["storage_limit_bytes"]
            )
            if existing_bytes + added > storage_limit:
                result["status"] = "BLOCKED_STORAGE_LIMIT"
                state["status"] = "BLOCKED_STORAGE_LIMIT"
            else:
                if target.exists():
                    if gzip.decompress(target.read_bytes()) != raw:
                        raise TaxonomyError("Content-addressed taxonomy object collision")
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    sec.write(target, compressed)
                result.update(
                    source_sha256=sha256, object_path=_object_relative(sha256),
                    bytes=len(raw), compressed_bytes=len(compressed),
                )
        state["results"][source_url] = result
        _save_state(root, run_id, state)
        if state.get("status", "").startswith("BLOCKED_"):
            break
    if not state.get("status", "").startswith("BLOCKED_"):
        done = len(state["results"])
        captured = sum(item.get("status") == "CAPTURED" for item in state["results"].values())
        state["status"] = "CAPTURE_COMPLETE" if done == proposal_value["unique_urls"] else "CAPTURE_PARTIAL"
        if captured != done:
            state["status"] = "CAPTURE_COMPLETE_WITH_FAILURES"
        _save_state(root, run_id, state)
    audit = request_budget.audit(root, state["task_id"])
    return {
        "status": state["status"], "run_id": run_id,
        "results": len(state["results"]),
        "captured": sum(item.get("status") == "CAPTURED" for item in state["results"].values()),
        "attempts_consumed": audit["attempts_consumed"], "attempts_remaining": audit["remaining"],
    }


def _dependency_urls(raw: bytes, parent_url: str) -> list[tuple[str, str]]:
    parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)
    root = etree.fromstring(raw, parser=parser)
    found = set()
    for element in root.iter():
        for attribute, value in element.attrib.items():
            local = etree.QName(attribute).localname if attribute.startswith("{") else attribute
            if local not in {"schemaLocation", "href"}:
                continue
            candidates = value.split()
            if local == "schemaLocation" and len(candidates) > 1:
                candidates = candidates[1::2]
            for candidate in candidates:
                child = urljoin(parent_url, candidate)
                parsed = urlparse(child)
                if parsed.scheme in {"http", "https"} and parsed.path.endswith((".xsd", ".xml")):
                    found.add((child.split("#", 1)[0], local))
    return sorted(found)


def build_archive(
    root: Path, run_id: str, proposal_path: Path, approval_path: Path, output: Path,
    stage2: Path | None = None, parent_archive: Path | None = None,
) -> Path:
    root, output = Path(root), Path(output)
    if output.exists() and any(output.iterdir()):
        raise TaxonomyError("Taxonomy archive destination must be empty")
    output.mkdir(parents=True, exist_ok=True)
    state = _state(root, run_id, proposal_path, approval_path)
    proposal_value, _, approval_sha, _ = _approval(proposal_path, approval_path)
    run = _run_path(root, run_id)
    resource_rows, receipt_rows = [], []
    parent_manifest_sha256 = ""
    if parent_archive is not None:
        parent_archive = Path(parent_archive)
        parent_report = verify_archive(parent_archive)
        parent_manifest_sha256 = parent_report["manifest_sha256"]
        expected_parent = proposal_value.get("parent_archive_manifest_sha256")
        if expected_parent and expected_parent != parent_manifest_sha256:
            raise TaxonomyError("Transitive proposal is bound to another parent archive")
        resource_rows.extend(
            pd.read_parquet(parent_archive / "resources.parquet").to_dict("records")
        )
        receipt_rows.extend(
            pd.read_parquet(parent_archive / "receipts.parquet").to_dict("records")
        )
        for row in resource_rows:
            source = parent_archive / row["object_path"]
            target = output / row["object_path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            sec.write(target, source.read_bytes())
    result_by_url = state["results"]
    for dependency in proposal_value["dependencies"]:
        source_url = dependency["url"]
        result = result_by_url.get(source_url, {"status": "NOT_ATTEMPTED", "attempts": []})
        for index, attempt in enumerate(result.get("attempts", []), start=1):
            receipt_rows.append({
                "source_url": source_url, "attempt": index,
                "requested_url": attempt.get("requested_url", ""),
                "requested_at": attempt.get("requested_at", ""),
                "retrieved_at": attempt.get("retrieved_at", ""),
                "http_status": attempt.get("http_status"),
                "content_type": attempt.get("content_type", ""),
                "bytes": attempt.get("bytes", 0), "sha256": attempt.get("sha256", ""),
                "location": attempt.get("location", ""),
                "error_type": attempt.get("error_type", ""),
            })
        if result.get("status") != "CAPTURED":
            continue
        source = run / result["object_path"]
        target = output / result["object_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        sec.write(target, source.read_bytes())
        resource_rows.append({
            "source_url": source_url, "resolved_url": result["final_url"],
            "source_sha256": result["source_sha256"], "object_path": result["object_path"],
            "taxonomy_family": urlparse(source_url).netloc,
            "taxonomy_namespace": result.get("taxonomy_namespace", ""),
            "taxonomy_version": result.get("taxonomy_version", ""),
            "retrieved_at": result["attempts"][-1].get("retrieved_at", ""),
            "content_type": result["attempts"][-1].get("content_type", ""),
            "bytes": result["bytes"], "compressed_bytes": result["compressed_bytes"],
            "references": dependency.get("references", len(dependency.get("parents", []))),
            "affected_accessions": dependency["affected_accessions"],
            "redirect_history": [item.get("location") for item in result["attempts"] if item.get("location")],
        })
    current_urls = {item["url"] for item in proposal_value["dependencies"]}
    current_resources = [row for row in resource_rows if row["source_url"] in current_urls]
    captured_urls = {row["source_url"] for row in resource_rows} | {row["resolved_url"] for row in resource_rows}
    stage2_manifest_sha256 = ""
    if stage2 is not None:
        stage2 = Path(stage2)
        stage2_manifest_sha256 = sec.digest((stage2 / "manifest.json").read_bytes())
        expected_stage2 = proposal_value.get("stage2_manifest_sha256")
        if expected_stage2 is None and parent_archive is not None:
            expected_stage2 = _read(parent_archive / "manifest.json").get("stage2_manifest_sha256")
        if stage2_manifest_sha256 != expected_stage2:
            raise TaxonomyError("Taxonomy build Stage 2 manifest mismatch")
        documents = pd.read_parquet(stage2 / "documents.parquet")
        captured_urls.update(
            documents.loc[documents["role"].eq("taxonomy_dependency"), "source_url"]
        )
    edges, remaining = [], []
    for dependency in proposal_value["dependencies"]:
        status = "CAPTURED" if dependency["url"] in captured_urls else result_by_url.get(dependency["url"], {}).get("status", "NOT_ATTEMPTED")
        edges.append({
            "parent_url": "", "child_url": dependency["url"], "relationship": "filing_reference",
            "depth": 0, "status": status, "affected_accessions": dependency["affected_accessions"],
        })
        if status != "CAPTURED":
            remaining.append({
                "parent_url": "", "url": dependency["url"], "relationship": "filing_reference",
                "reason": status, "affected_accessions": dependency["affected_accessions"],
            })
    scan_items = []
    for row in resource_rows:
        scan_items.append((
            row["source_url"],
            gzip.decompress((output / row["object_path"]).read_bytes()),
            list(row["affected_accessions"]),
        ))
    if stage2 is not None:
        taxonomy_documents = documents.loc[documents["role"].eq("taxonomy_dependency")]
        for source_url, group in taxonomy_documents.groupby("source_url", sort=True):
            first = next(group.itertuples(index=False))
            compressed = (stage2 / first.object_path).read_bytes()
            raw = gzip.decompress(compressed)
            if sec.digest(raw) != first.source_sha256:
                raise TaxonomyError("Stage 2 taxonomy object failed verification")
            scan_items.append((source_url, raw, sorted(group["accession"].unique())))
    for parent_url, raw, affected_accessions in scan_items:
        for child, relationship in _dependency_urls(raw, parent_url):
            status = "CAPTURED" if child in captured_urls else "MISSING_TRANSITIVE_APPROVAL_REQUIRED"
            edges.append({
                "parent_url": parent_url, "child_url": child,
                "relationship": relationship, "depth": 1, "status": status,
                "affected_accessions": affected_accessions,
            })
            if status != "CAPTURED":
                remaining.append({
                    "parent_url": parent_url, "url": child,
                    "relationship": relationship, "reason": status,
                    "affected_accessions": affected_accessions,
                })
    resources = pd.DataFrame(resource_rows, columns=[
        "source_url", "resolved_url", "source_sha256", "object_path", "taxonomy_family",
        "taxonomy_namespace", "taxonomy_version", "retrieved_at", "content_type", "bytes",
        "compressed_bytes", "references", "affected_accessions", "redirect_history",
    ])
    receipts = pd.DataFrame(receipt_rows, columns=[
        "source_url", "attempt", "requested_url", "requested_at", "retrieved_at",
        "http_status", "content_type", "bytes", "sha256", "location", "error_type",
    ])
    edge_frame = pd.DataFrame(edges, columns=[
        "parent_url", "child_url", "relationship", "depth", "status", "affected_accessions",
    ]).drop_duplicates(subset=["parent_url", "child_url", "relationship", "status"])
    remaining_frame = pd.DataFrame(remaining, columns=[
        "parent_url", "url", "relationship", "reason", "affected_accessions",
    ])
    if not remaining_frame.empty:
        remaining_frame = remaining_frame.groupby(
            ["parent_url", "url", "relationship", "reason"], as_index=False, sort=True
        )["affected_accessions"].agg(lambda values: sorted({item for value in values for item in value}))
    resources.to_parquet(output / "resources.parquet", index=False, compression="zstd")
    receipts.to_parquet(output / "receipts.parquet", index=False, compression="zstd")
    edge_frame.to_parquet(output / "dependency_edges.parquet", index=False, compression="zstd")
    remaining_frame.to_parquet(output / "remaining_dependencies.parquet", index=False, compression="zstd")
    audit = request_budget.audit(root, state["task_id"])
    (output / "budget_audit.json").write_bytes(sec.encoded(audit))
    if parent_archive is not None:
        parent_audit = _read(parent_archive / "budget_audit.json")
        (output / "parent_budget_audit.json").write_bytes(sec.encoded(parent_audit))
    remaining_report = {
        "schema": REMAINING_SCHEMA,
        "status": "COMPLETE" if remaining_frame.empty else "ADDITIONAL_APPROVAL_REQUIRED",
        "unique_urls": int(remaining_frame["url"].nunique()) if not remaining_frame.empty else 0,
        "references": len(remaining_frame),
        "affected_accessions": len({item for values in remaining_frame.get("affected_accessions", []) for item in values}),
        "estimated_additional_attempts": int(remaining_frame["url"].nunique() * 3) if not remaining_frame.empty else 0,
        "additional_acquisition_authorized": False,
    }
    (output / "remaining_dependencies.json").write_bytes(sec.encoded(remaining_report))
    status = (
        "VERIFIED"
        if len(current_resources) == proposal_value["unique_urls"] and remaining_frame.empty
        else "VERIFIED_WITH_DOCUMENTED_GAPS"
    )
    current_compressed = int(
        pd.DataFrame(current_resources).drop_duplicates("source_sha256")["compressed_bytes"].sum()
    ) if current_resources else 0
    manifest = {
        "schema": ARCHIVE_SCHEMA, "status": status, "created_at": sec.now(),
        "proposal_sha256": sec.digest(Path(proposal_path).read_bytes()),
        "approval_sha256": approval_sha,
        "stage2_manifest_sha256": stage2_manifest_sha256,
        "parent_archive_manifest_sha256": parent_manifest_sha256,
        "dependency_scope_sha256": proposal_value["dependency_scope_sha256"],
        "task_id": state["task_id"],
        "request_limit": int(audit["task"]["request_limit"]),
        "storage_limit_bytes": int(audit["task"]["storage_limit_bytes"]),
        "current_task_compressed_bytes": current_compressed,
        "budget_compliant": (
            audit["attempts_consumed"] <= int(audit["task"]["request_limit"])
            and current_compressed <= int(audit["task"]["storage_limit_bytes"])
        ),
        "runtime": _runtime(), "code": _code_binding(),
        "files": dataset.inventory(output),
    }
    (output / "manifest.json").write_bytes(sec.encoded(manifest))
    verify_archive(output)
    return output


def verify_archive(path: Path) -> dict:
    path = Path(path)
    manifest = _read(path / "manifest.json")
    if manifest.get("schema") != ARCHIVE_SCHEMA or manifest.get("status") not in {"VERIFIED", "VERIFIED_WITH_DOCUMENTED_GAPS"}:
        raise TaxonomyError("Unexpected taxonomy archive manifest")
    dataset.verify_files(path, manifest)
    resources = pd.read_parquet(path / "resources.parquet")
    edges = pd.read_parquet(path / "dependency_edges.parquet")
    required = {
        "source_url", "resolved_url", "source_sha256", "object_path", "taxonomy_family",
        "taxonomy_namespace", "taxonomy_version", "retrieved_at", "content_type", "bytes",
        "compressed_bytes", "references", "affected_accessions", "redirect_history",
    }
    if not required.issubset(resources.columns):
        raise TaxonomyError("Taxonomy resource table is incomplete")
    compressed = 0
    seen_objects = set()
    for row in resources.itertuples(index=False):
        _safe_url(row.source_url)
        sec.identity(row.source_sha256)
        stamp = datetime.fromisoformat(str(row.retrieved_at).replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            raise TaxonomyError("Taxonomy retrieval timestamp lacks timezone")
        object_path = path / row.object_path
        stored = object_path.read_bytes()
        raw = gzip.decompress(stored)
        if sec.digest(raw) != row.source_sha256 or len(raw) != row.bytes or len(stored) != row.compressed_bytes:
            raise TaxonomyError("Taxonomy object hash or size mismatch")
        _xml_metadata(raw, row.source_url)
        if row.source_sha256 not in seen_objects:
            compressed += len(stored)
            seen_objects.add(row.source_sha256)
    if not {"parent_url", "child_url", "relationship", "depth", "status"}.issubset(edges.columns):
        raise TaxonomyError("Taxonomy dependency edge table is incomplete")
    audit = _read(path / "budget_audit.json")
    request_limit = int(manifest.get("request_limit", MAX_PROPOSED_ATTEMPTS))
    storage_limit = int(manifest.get("storage_limit_bytes", MAX_PROPOSED_COMPRESSED_BYTES))
    current_compressed = int(manifest.get("current_task_compressed_bytes", compressed))
    if audit.get("attempts_consumed", request_limit + 1) > request_limit:
        raise TaxonomyError("Taxonomy request budget exceeded")
    if current_compressed > storage_limit:
        raise TaxonomyError("Taxonomy storage budget exceeded")
    if (path / "parent_budget_audit.json").exists():
        parent_audit = _read(path / "parent_budget_audit.json")
        if parent_audit["attempts_consumed"] > int(parent_audit["task"]["request_limit"]):
            raise TaxonomyError("Parent taxonomy request budget exceeded")
    return {
        "status": manifest["status"],
        "manifest_sha256": sec.digest((path / "manifest.json").read_bytes()),
        "resources": len(resources), "edges": len(edges),
        "remaining_dependencies": len(pd.read_parquet(path / "remaining_dependencies.parquet")),
        "attempts": audit["attempts_consumed"], "compressed_bytes": compressed,
    }


def write_transitive_proposal(archive: Path, output: Path) -> dict:
    archive, output = Path(archive), Path(output)
    if output.exists():
        raise TaxonomyError("Transitive proposal destination already exists")
    verified = verify_archive(archive)
    remaining = pd.read_parquet(archive / "remaining_dependencies.parquet")
    rows = []
    for url, group in remaining.groupby("url", sort=True):
        _safe_url(url)
        rows.append({
            "url": url,
            "parents": sorted(group["parent_url"].unique()),
            "relationships": sorted(group["relationship"].unique()),
            "reasons": sorted(group["reason"].unique()),
            "affected_accessions": sorted({
                accession for values in group["affected_accessions"] for accession in values
            }),
            "status": "AWAITING_SEPARATE_APPROVAL",
        })
    observed = pd.read_parquet(archive / "resources.parquet")
    mean_compressed = int(observed["compressed_bytes"].mean()) if len(observed) else 0
    estimate = sum(max(65536, mean_compressed * 4) for _ in rows)
    value = {
        "schema": TRANSITIVE_PROPOSAL_SCHEMA,
        "status": "REVIEW_REQUIRED_NO_NETWORK_AUTHORIZED",
        "parent_archive_manifest_sha256": verified["manifest_sha256"],
        "dependency_scope_sha256": sec.digest(sec.encoded([row["url"] for row in rows])),
        "unique_urls": len(rows),
        "affected_accessions": len({
            accession for row in rows for accession in row["affected_accessions"]
        }),
        "estimated_compressed_bytes": estimate,
        "proposed_budget": {
            "max_attempts": len(rows) * 3,
            "max_attempts_per_url": 3,
            "max_compressed_bytes": max(16 * 1024 * 1024, estimate * 4),
            "authorized": False,
        },
        "note": "Only these newly discovered transitive URLs are proposed; no acquisition is authorized.",
        "dependencies": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(sec.encoded(value))
    return value


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="carina sec-taxonomy", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    propose = sub.add_parser("propose")
    propose.add_argument("stage2", type=Path)
    propose.add_argument("output", type=Path)
    capture_parser = sub.add_parser("capture")
    capture_parser.add_argument("proposal", type=Path)
    capture_parser.add_argument("approval", type=Path)
    capture_parser.add_argument("--data", type=Path, required=True)
    capture_parser.add_argument("--run-id", required=True)
    capture_parser.add_argument("--user-agent", default=sec.UA)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("proposal", type=Path)
    build_parser.add_argument("approval", type=Path)
    build_parser.add_argument("output", type=Path)
    build_parser.add_argument("--data", type=Path, required=True)
    build_parser.add_argument("--run-id", required=True)
    build_parser.add_argument("--stage2", type=Path)
    build_parser.add_argument("--parent-archive", type=Path)
    verify = sub.add_parser("verify")
    verify.add_argument("path", type=Path)
    transitive = sub.add_parser("propose-transitive")
    transitive.add_argument("archive", type=Path)
    transitive.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "propose":
        result = write_proposal(args.stage2, args.output)
    elif args.command == "capture":
        result = capture(args.data, args.run_id, args.proposal, args.approval, args.user_agent)
    elif args.command == "build":
        result = verify_archive(build_archive(
            args.data, args.run_id, args.proposal, args.approval, args.output,
            args.stage2, args.parent_archive,
        ))
    elif args.command == "verify":
        result = verify_archive(args.path)
    else:
        result = write_transitive_proposal(args.archive, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
