"""Preserve complete SEC Company Facts and submissions responses by issuer.

This archive is deliberately separate from the curated company dataset.  It
stores immutable source bytes and retrieval evidence; it does not decide which
issuers to collect and it does not claim that today's Company Facts response was
historically available in its present form.

    carina sec-source plan --run-id ID --issuer-plan FILE
    carina sec-source capture --run-id ID
    carina sec-source build --run-id ID
    carina sec-source verify PATH
    carina sec-source promote --run-id ID
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from datetime import datetime, timedelta
import fcntl
from functools import partial
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import time
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import pandas as pd

from carina import common as sec, dataset, object_store, request_budget, settings, store


PLAN_SCHEMA = "carina-sec-issuer-plan-1.0"
RUN_SCHEMA = "carina-sec-source-run-1.0"
ARCHIVE_SCHEMA = "carina-sec-source-archive-1.0"
STAGED = "staged/sec-source"
RUNS = "runs/sec-source"
OBJECT_PREFIX = "objects/sha256"
SHARED_ROOT = "sec-source-payloads"
MAX_RESPONSE_BYTES = 64 * 1024 * 1024
MAX_RUN_BYTES = 512 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {
    "application/json",
    "application/octet-stream",
    "text/json",
    "text/plain",
}
HISTORICAL_NAME = re.compile(r"CIK\d{10}-submissions-\d{3}\.json")
CIK = re.compile(r"\d{10}")
FINANCIAL_FORMS = {
    "10-K", "10-K/A", "10-Q", "10-Q/A", "10-K405", "10-K405/A",
    "10-KT", "10-KT/A", "10KSB", "10KSB/A", "10-QSB", "10-QSB/A",
}


class SecSourceError(ValueError):
    """A raw SEC archive contract or integrity failure."""


class SecFetchError(SecSourceError):
    """A source failure that retains every provider attempt receipt."""

    def __init__(self, message: str, attempts: list[dict[str, Any]]):
        super().__init__(message)
        self.attempts = attempts


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise SecSourceError(f"Invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise SecSourceError(f"Expected JSON object: {path}")
    return value


def _replace(path: Path, value: Any) -> None:
    store.replace_generated(path, sec.encoded(value))


def _run_dir(root: Path, run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", run_id):
        raise SecSourceError("Invalid run id")
    return store.path_for(Path(root), f"{RUNS}/{run_id}")


def _state_path(root: Path, run_id: str) -> Path:
    return _run_dir(root, run_id) / "state.json"


def _normalize_plan(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    plan = json.loads(raw)
    if plan.get("schema") != PLAN_SCHEMA or not isinstance(plan.get("issuers"), list):
        raise SecSourceError(f"Issuer plan must use {PLAN_SCHEMA}")
    allowed = {
        "issuer_id",
        "cik",
        "canonical_name",
        "sec_refresh_eligible",
        "collection_reason",
    }
    issuers = []
    for item in plan["issuers"]:
        if not isinstance(item, dict) or set(item) - allowed:
            raise SecSourceError("Unexpected issuer-plan fields")
        cik = str(item.get("cik", "")).zfill(10)
        issuer_id = str(item.get("issuer_id", ""))
        if not CIK.fullmatch(cik) or issuer_id != f"sec:{cik}":
            raise SecSourceError("Issuer plan CIK/issuer identity mismatch")
        if item.get("sec_refresh_eligible") is not True:
            continue
        if not str(item.get("canonical_name", "")).strip():
            raise SecSourceError("Issuer plan needs a canonical name")
        issuers.append(
            {
                "issuer_id": issuer_id,
                "cik": cik,
                "canonical_name": item["canonical_name"],
                "collection_reason": item.get("collection_reason", "approved_refresh"),
            }
        )
    if not issuers:
        raise SecSourceError("Issuer plan has no eligible issuers")
    if len({item["issuer_id"] for item in issuers}) != len(issuers):
        raise SecSourceError("Duplicate issuer in issuer plan")
    issuers.sort(key=lambda item: item["issuer_id"])
    normalized = {
        "schema": PLAN_SCHEMA,
        "issuers": issuers,
        "source_plan_sha256": sec.digest(raw),
    }
    if "collection_task" in plan:
        ciks = [item["cik"] for item in issuers]
        if "collection_scope_ciks" in plan:
            allowed = plan["collection_scope_ciks"]
            if (
                plan.get("shared_objects") is not True
                or not isinstance(allowed, list) or not allowed
                or any(not isinstance(cik, str) or not CIK.fullmatch(cik) for cik in allowed)
                or len(allowed) != len(set(allowed))
                or not set(ciks).issubset(allowed)
            ):
                raise SecSourceError("Issuer batch is outside the approved shared collection scope")
            ciks = sorted(allowed)
            normalized["collection_scope_ciks"] = ciks
        scope = sec.digest(sec.encoded({
            "workflow": "sec-source",
            "ciks": ciks,
        }))
        normalized["collection_task"] = request_budget.normalize_task(
            plan["collection_task"], scope
        )
    if "shared_objects" in plan:
        if plan["shared_objects"] is not True or "collection_task" not in normalized:
            raise SecSourceError("Shared capture requires an approved collection task")
        normalized["shared_objects"] = True
    if "refresh_baseline" in plan:
        baseline = plan["refresh_baseline"]
        if (
            not normalized.get("shared_objects")
            or not isinstance(baseline, dict)
            or set(baseline) != {"path", "manifest_sha256", "reconcile_after_days"}
            or type(baseline["reconcile_after_days"]) is not int
            or not 1 <= baseline["reconcile_after_days"] <= 365
        ):
            raise SecSourceError("Invalid shared refresh baseline configuration")
        dataset.safe_relative(baseline["path"])
        sec.identity(baseline["manifest_sha256"])
        normalized["refresh_baseline"] = baseline
    return normalized, sec.digest(sec.encoded(normalized))


def initialize(root: Path, run_id: str, issuer_plan: Path) -> dict[str, Any]:
    """Create or resume a run bound to one exact normalized issuer plan."""
    root = Path(root)
    state_path = _state_path(root, run_id)
    plan, plan_sha = _normalize_plan(Path(issuer_plan))
    if state_path.exists():
        state = _read_json(state_path)
        if state.get("schema") != RUN_SCHEMA or state.get("plan_sha256") != plan_sha:
            raise SecSourceError("Existing run is bound to a different issuer plan")
        return state
    run = state_path.parent
    if run.exists() and any(run.iterdir()):
        raise SecSourceError("Run destination must be empty")
    run.mkdir(parents=True, exist_ok=True)
    state = {
        "schema": RUN_SCHEMA,
        "run_id": run_id,
        "plan": plan,
        "plan_sha256": plan_sha,
        "created_at": sec.now(),
        "updated_at": sec.now(),
        "captures": [],
        "completed_sources": [],
        "errors": {},
    }
    _replace(state_path, state)
    return state


def load(root: Path, run_id: str) -> dict[str, Any]:
    state = _read_json(_state_path(Path(root), run_id))
    if state.get("schema") != RUN_SCHEMA or state.get("run_id") != run_id:
        raise SecSourceError("SEC source run identity mismatch")
    return state


def _source_key(issuer_id: str, kind: str, name: str = "") -> str:
    return "|".join((issuer_id, kind, name))


def _url(cik: str, kind: str, name: str = "") -> str:
    if kind == "companyfacts":
        return f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    if kind == "submissions":
        return f"https://data.sec.gov/submissions/CIK{cik}.json"
    if kind == "historical_submissions" and HISTORICAL_NAME.fullmatch(name):
        return f"https://data.sec.gov/submissions/{name}"
    raise SecSourceError("Unknown or unsafe SEC source")


def _content_type(receipt: dict[str, Any]) -> str:
    return str(receipt.get("content_type") or "").split(";", 1)[0].strip().lower()


def _validate_response(
    raw: bytes, receipt: dict[str, Any], url: str, cik: str, kind: str
) -> dict[str, Any]:
    sec.receipt_valid(receipt, raw, url)
    content_type = _content_type(receipt)
    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
        raise SecSourceError(f"Unexpected SEC content type: {content_type}")
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SecSourceError("SEC source is not valid JSON") from exc
    if not isinstance(value, dict):
        raise SecSourceError("SEC source is not a JSON object")
    if kind in {"companyfacts", "submissions"}:
        found = str(value.get("cik", "")).zfill(10)
        if found != cik:
            raise SecSourceError("SEC source CIK mismatch")
    return value


def _object_relative(sha256: str) -> str:
    sec.identity(sha256)
    return f"{OBJECT_PREFIX}/{sha256[:2]}/{sha256}.json.gz"


def _write_object(run: Path, raw: bytes) -> tuple[str, int]:
    sha256 = sec.digest(raw)
    relative = _object_relative(sha256)
    path = run / relative
    compressed = gzip.compress(raw, compresslevel=6, mtime=0)
    if path.exists():
        if gzip.decompress(path.read_bytes()) != raw:
            raise SecSourceError("Content-addressed object collision")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        sec.write(path, compressed)
    return relative, len(compressed)


def _fetch_one(fetch, url: str, user_agent: str):
    raw, attempts = fetch(url, user_agent, max_body=MAX_RESPONSE_BYTES)
    if raw is None:
        latest = attempts[-1] if attempts else {}
        reason = latest.get("http_status", latest.get("error_type", "no receipt"))
        raise SecFetchError(f"SEC source unavailable: {reason}", attempts)
    return raw, attempts[-1], attempts


def _shared_store(root, state, legacy_objects=None):
    if state["plan"].get("shared_objects"):
        return object_store.SharedObjectStore(
            store.path_for(root, SHARED_ROOT), legacy_objects=legacy_objects
        )
    return None


def _capture_object(root, run_id, shared, item):
    digest = item["source_sha256"]
    relative = _object_relative(digest)
    if item["object_path"] != relative:
        raise SecSourceError("Capture object path/hash mismatch")
    if shared:
        payload = shared.read_compressed(digest)
    else:
        path = store.path_for(_run_dir(root, run_id), relative)
        payload = path.read_bytes()
    raw = gzip.decompress(payload)
    if sec.digest(raw) != digest or len(raw) != item["bytes"] or len(payload) != item["compressed_bytes"]:
        raise SecSourceError("Capture object hash or size mismatch")
    return raw, payload


def _refresh_baseline(root, state, shared, legacy_objects=None):
    baseline = state["plan"].get("refresh_baseline")
    if not baseline:
        return None, {}
    path = store.path_for(root, baseline["path"])
    if dataset.manifest_digest(path) != baseline["manifest_sha256"]:
        raise SecSourceError("Refresh baseline manifest mismatch")
    manifest = _read_json(path / "manifest.json")
    object_files = [
        relative for relative in manifest.get("files", {})
        if _object_digest(relative) is not None
    ]
    local_objects_complete = all((path / relative).is_file() for relative in object_files)
    if local_objects_complete:
        verify(path)
    else:
        verify(path, shared_root=shared.root, legacy_objects=legacy_objects)
    rows = pd.read_parquet(path / "retrievals.parquet").sort_values("retrieved_at", kind="stable")
    return path, {
        _source_key(row["issuer_id"], row["source_kind"], row["source_name"]): row
        for row in rows.to_dict("records")
    }


def _record_capture(
    root: Path,
    run_id: str,
    state: dict[str, Any],
    issuer: dict[str, Any],
    kind: str,
    name: str,
    raw: bytes,
    receipt: dict[str, Any],
    attempts: list[dict[str, Any]],
    shared: object_store.SharedObjectStore | None,
) -> dict[str, Any]:
    url = _url(issuer["cik"], kind, name)
    value = _validate_response(raw, receipt, url, issuer["cik"], kind)
    task = state["plan"].get("collection_task")
    if shared:
        digest = sec.digest(raw)
        path = shared.path(digest)
        canonical_reuse = path.exists()
        legacy_reuse = not canonical_reuse and digest in shared.legacy_objects
        if canonical_reuse or legacy_reuse:
            shared.read(digest)
            size = len(shared.read_compressed(digest))
        else:
            size = len(gzip.compress(raw, compresslevel=6, mtime=0))
        if "collection_scope_ciks" in state["plan"] and not (canonical_reuse or legacy_reuse):
            request_budget.reserve_object(root, task["task_id"], digest, size)
        elif not (canonical_reuse or legacy_reuse):
            reserved = state.setdefault("object_reservations", {})
            if sum(reserved.values()) + (size if digest not in reserved else 0) > task["storage_limit_bytes"]:
                raise SecSourceError("SEC source task compressed storage limit exceeded")
            reserved[digest] = size
            _replace(_state_path(root, run_id), state)
        reference = shared.put(raw)
        if reference.compressed_bytes != size:
            raise SecSourceError("Shared compressed size differs from its reservation")
        relative, compressed_bytes = _object_relative(digest), size
    elif task:
        objects = _run_dir(root, run_id) / OBJECT_PREFIX
        existing_bytes = sum(path.stat().st_size for path in objects.rglob("*.gz"))
        target = _run_dir(root, run_id) / _object_relative(sec.digest(raw))
        added_bytes = 0 if target.exists() else len(gzip.compress(raw, compresslevel=6, mtime=0))
        if existing_bytes + added_bytes > task["storage_limit_bytes"]:
            raise SecSourceError("SEC source task compressed storage limit exceeded")
    if shared is None:
        relative, compressed_bytes = _write_object(_run_dir(root, run_id), raw)
    item = {
        "issuer_id": issuer["issuer_id"],
        "cik": issuer["cik"],
        "source_kind": kind,
        "source_name": name,
        "source_url": url,
        "source_sha256": sec.digest(raw),
        "object_path": relative,
        "bytes": len(raw),
        "compressed_bytes": compressed_bytes,
        "content_type": _content_type(receipt),
        "requested_at": receipt["requested_at"],
        "retrieved_at": receipt["retrieved_at"],
        "etag": receipt.get("etag"),
        "last_modified": receipt.get("last_modified"),
        "http_status": receipt["http_status"],
        "attempts": attempts,
    }
    state["captures"].append(item)
    state["completed_sources"].append(
        _source_key(issuer["issuer_id"], kind, name)
    )
    state["errors"].pop(_source_key(issuer["issuer_id"], kind, name), None)
    state["updated_at"] = sec.now()
    _replace(_state_path(root, run_id), state)
    return value


class RateLimiter:
    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self.last: float | None = None

    def wait(self) -> None:
        now = time.monotonic()
        if self.last is not None and now - self.last < self.interval:
            time.sleep(self.interval - (now - self.last))
        self.last = time.monotonic()


def capture(
    root: Path,
    run_id: str,
    *,
    fetch=None,
    limiter=None,
    legacy_objects: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """Capture complete current responses and every referenced historical index."""
    root = Path(root)
    state = load(root, run_id)
    task = state["plan"].get("collection_task")
    if task is None:
        return _capture(
            root, run_id, state, fetch=fetch, limiter=limiter,
            legacy_objects=legacy_objects,
        )
    # One run owns the retained-byte budget. Serialize resumes and reject
    # alternate run IDs under the same approval before any network request.
    if run_id != task["task_id"] and "collection_scope_ciks" not in state["plan"]:
        raise SecSourceError("Budgeted SEC source run ID must match its task ID")
    lock_path = store.path_for(root, f"{RUNS}/{run_id}/capture.lock")
    with lock_path.open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = load(root, run_id)
        request_budget.register(root, task)
        if state.get("completed_budget_audit") is not None:
            return state
        return _capture(
            root, run_id, state, fetch=fetch, limiter=limiter,
            legacy_objects=legacy_objects,
        )


def _capture(root, run_id, state, *, fetch, limiter, legacy_objects=None):
    provider = fetch or sec.fetch
    user_agent = store.sec_user_agent(require_contact=fetch is None)
    limiter = limiter or RateLimiter()
    task = state["plan"].get("collection_task")
    shared = _shared_store(root, state, legacy_objects)
    if task:
        def authorize(url):
            limiter.wait()
            return request_budget.authorize(root, task["task_id"], run_id, url)

        provider = partial(
            provider,
            attempt_authorizer=authorize,
            attempt_recorder=partial(request_budget.record_outcome, root),
        )
    _, prior_rows = _refresh_baseline(root, state, shared, legacy_objects)
    completed = {
        _source_key(item["issuer_id"], item["source_kind"], item["source_name"]): item
        for item in state["captures"]
    }
    total = sum(int(item["bytes"]) for item in state["captures"])
    key = "submissions"

    def capture_source(issuer, kind, name=""):
        nonlocal key, total
        key = _source_key(issuer["issuer_id"], kind, name)
        if key in completed:
            item = completed[key]
            return json.loads(_capture_object(root, run_id, shared, item)[0]), item
        limiter.wait()
        url = _url(issuer["cik"], kind, name)
        raw, receipt, attempts = _fetch_one(provider, url, user_agent)
        if total + len(raw) > MAX_RUN_BYTES:
            raise SecSourceError("SEC source run exceeds bounded raw size")
        value = _record_capture(
            root, run_id, state, issuer, kind, name, raw, receipt, attempts,
            shared=shared,
        )
        item = state["captures"][-1]
        completed[key] = item
        total += len(raw)
        return value, item

    try:
        for issuer in state["plan"]["issuers"]:
            submissions, scan = capture_source(issuer, "submissions")
            identity = issuer["issuer_id"]
            prior_submission = prior_rows.get(_source_key(identity, "submissions"))
            prior_facts = prior_rows.get(_source_key(identity, "companyfacts"))
            decision = None
            if prior_submission and prior_facts:
                previous = json.loads(_capture_object(root, run_id, shared, prior_submission)[0])
                decision = refresh_decision(
                    previous, submissions,
                    facts_retrieved_at=prior_facts["retrieved_at"],
                    scanned_at=scan["retrieved_at"],
                    reconcile_after_days=state["plan"]["refresh_baseline"]["reconcile_after_days"],
                )
            else:
                capture_source(issuer, "companyfacts")
            files = submissions.get("filings", {}).get("files", [])
            if not isinstance(files, list):
                raise SecSourceError("Invalid historical submissions index")
            reused = {}
            changed_index_payload = False
            for metadata in files:
                name = metadata.get("name", "") if isinstance(metadata, dict) else ""
                if not HISTORICAL_NAME.fullmatch(name) or not name.startswith(f"CIK{issuer['cik']}-"):
                    raise SecSourceError("Unsafe historical submissions filename")
                prior = prior_rows.get(_source_key(identity, "historical_submissions", name))
                if decision and prior and name in decision["historical_indexes_eligible_for_reuse"]:
                    reused[name] = prior["retrieval_id"]
                else:
                    _, found = capture_source(issuer, "historical_submissions", name)
                    changed_index_payload |= not prior or found["source_sha256"] != prior["source_sha256"]
            if decision:
                if changed_index_payload:
                    decision["reasons"].append("HISTORICAL_INDEX_PAYLOAD_CHANGED")
                    decision["companyfacts_refresh"] = True
                if decision["companyfacts_refresh"]:
                    capture_source(issuer, "companyfacts")
                state.setdefault("refresh_decisions", {})[identity] = {
                    **decision, "historical_indexes_reused": reused,
                    "companyfacts_reused": (
                        None if decision["companyfacts_refresh"] else prior_facts["retrieval_id"]
                    ),
                }
        state["errors"].clear()
        if task and "collection_scope_ciks" in state["plan"]:
            state["completed_budget_audit"] = {
                **request_budget.audit(root, task["task_id"]),
                "compressed_bytes_reserved": request_budget.reserved_bytes(root, task["task_id"]),
            }
        _replace(_state_path(root, run_id), state)
    except KeyboardInterrupt as exc:
        _replace(_state_path(root, run_id), state)
        raise SystemExit(130) from exc
    except Exception as exc:
        key = locals().get("key", "unknown")
        state["errors"][key] = {"type": type(exc).__name__, "message": str(exc)}
        if isinstance(exc, SecFetchError):
            state["errors"][key]["attempts"] = exc.attempts
        state["updated_at"] = sec.now()
        _replace(_state_path(root, run_id), state)
    return state


def _runtime() -> dict[str, str]:
    result = {"python": os.sys.version.split()[0], "carina": sec.code_version()}
    for package in ("pandas", "pyarrow"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "missing"
    return result


def _code_binding() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {
        name: sec.digest((root / name).read_bytes())
        for name in ("sec_source.py", "common.py", "dataset.py", "store.py")
    }


def _inventory(path: Path) -> dict[str, dict[str, Any]]:
    return dataset.inventory(path)


def _copy_existing(
    staged: Path, destination: Path
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    if not (staged / "manifest.json").exists():
        return pd.DataFrame(), pd.DataFrame(), []
    previous = _read_json(staged / "manifest.json")
    verify(staged)
    for item in staged.rglob("*"):
        if not item.is_file() or item.name == "manifest.json":
            continue
        relative = item.relative_to(staged)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item, target)
    retrievals = pd.read_parquet(staged / "retrievals.parquet")
    attempts = pd.read_parquet(staged / "attempts.parquet")
    raw = (staged / "manifest.json").read_bytes()
    return retrievals, attempts, [*previous.get("lineage", []), sec.digest(raw)]


def _filing_rows(capture: dict[str, Any], raw: bytes) -> list[dict[str, Any]]:
    """Project complete submissions arrays into accession discovery metadata."""
    source = json.loads(raw)
    filings = (
        source.get("filings", {}).get("recent", {})
        if capture["source_kind"] == "submissions"
        else source
    )
    if not isinstance(filings, dict):
        raise SecSourceError("Invalid submissions filing metadata")
    arrays = {key: value for key, value in filings.items() if isinstance(value, list)}
    accessions = arrays.get("accessionNumber", [])
    if any(len(value) != len(accessions) for value in arrays.values()):
        raise SecSourceError("Misaligned submissions filing metadata")
    result = []
    fields = (
        "accessionNumber", "filingDate", "reportDate", "acceptanceDateTime",
        "act", "form", "fileNumber", "filmNumber", "items", "size",
        "isXBRL", "isInlineXBRL", "primaryDocument", "primaryDocDescription",
    )
    for index, accession in enumerate(accessions):
        row = {
            field: arrays.get(field, [None] * len(accessions))[index]
            for field in fields
        }
        row.update(
            issuer_id=capture["issuer_id"],
            cik=capture["cik"],
            source_kind=capture["source_kind"],
            source_name=capture["source_name"],
            source_sha256=capture["source_sha256"],
            capture_timestamp=capture["retrieved_at"],
        )
        result.append(row)
    return result


def build(
    root: Path,
    run_id: str,
    *,
    output: Path | None = None,
    legacy_objects: Mapping[str, Path] | None = None,
) -> Path:
    """Build a cumulative, verified candidate without promoting it."""
    root = Path(root)
    state = load(root, run_id)
    if state["errors"]:
        raise SecSourceError("Capture has unresolved errors")
    planned = {item["issuer_id"] for item in state["plan"]["issuers"]}
    captured = {
        item["issuer_id"] for item in state["captures"]
        if item["source_kind"] in {"submissions", "companyfacts"}
    }
    if planned - captured:
        raise SecSourceError("Capture is incomplete")
    destination = Path(output) if output is not None else _run_dir(root, run_id) / "candidate"
    if destination.exists():
        if any(destination.iterdir()):
            raise SecSourceError("Candidate destination must be empty")
    destination.mkdir(parents=True, exist_ok=True)
    staged = store.path_for(root, STAGED)
    shared = _shared_store(root, state, legacy_objects)
    if shared and (staged / "manifest.json").exists():
        raise SecSourceError("Shared candidate requires an explicit staged-archive migration")
    baseline, _ = _refresh_baseline(root, state, shared, legacy_objects)
    if baseline is None:
        existing, existing_attempts, lineage = _copy_existing(staged, destination)
    else:
        existing = pd.read_parquet(baseline / "retrievals.parquet")
        existing_attempts = pd.read_parquet(baseline / "attempts.parquet")
        baseline_manifest = _read_json(baseline / "manifest.json")
        lineage = [*baseline_manifest.get("lineage", []), dataset.manifest_digest(baseline)]
    shared_files = {}
    if baseline is not None:
        shared_files.update({
            relative: binding for relative, binding in baseline_manifest["files"].items()
            if _object_digest(relative) is not None
        })
    for item in state["captures"]:
        if shared:
            _, compressed = _capture_object(root, run_id, shared, item)
            shared_files[item["object_path"]] = {
                "sha256": sec.digest(compressed), "bytes": len(compressed)
            }
            continue
        source = _run_dir(root, run_id) / item["object_path"]
        target = destination / item["object_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_bytes() != source.read_bytes():
                raise SecSourceError("Existing raw object differs")
        else:
            shutil.copyfile(source, target)
    rows = []
    attempt_rows = []
    for item in state["captures"]:
        row = {key: value for key, value in item.items() if key != "attempts"}
        row["run_id"] = run_id
        row["attempts_sha256"] = sec.digest(sec.encoded(item["attempts"]))
        row["retrieval_id"] = sec.digest(
            sec.encoded(
                {
                    "issuer_id": item["issuer_id"],
                    "source_kind": item["source_kind"],
                    "source_name": item["source_name"],
                    "retrieved_at": item["retrieved_at"],
                    "source_sha256": item["source_sha256"],
                }
            )
        )
        rows.append(row)
        for number, attempt in enumerate(item["attempts"], start=1):
            attempt_rows.append(
                {
                    "retrieval_id": row["retrieval_id"],
                    "attempt_number": number,
                    "attempt_json": sec.encoded(attempt).decode().rstrip("\n"),
                }
            )
    additions = pd.DataFrame(rows)
    retrievals = pd.concat([existing, additions], ignore_index=True)
    retrievals = retrievals.drop_duplicates(
        subset=["issuer_id", "source_kind", "source_name", "retrieved_at", "source_sha256"],
        keep="last",
    ).sort_values(["issuer_id", "source_kind", "source_name", "retrieved_at"], kind="stable")
    retrievals.to_parquet(destination / "retrievals.parquet", index=False, compression="zstd")
    attempts = pd.concat(
        [existing_attempts, pd.DataFrame(attempt_rows)], ignore_index=True
    ).drop_duplicates(["retrieval_id", "attempt_number"], keep="last")
    attempts = attempts.sort_values(
        ["retrieval_id", "attempt_number"], kind="stable"
    ).reset_index(drop=True)
    attempts.to_parquet(
        destination / "attempts.parquet", index=False, compression="zstd"
    )
    filing_rows = []
    for item in retrievals.to_dict("records"):
        if item["source_kind"] not in {"submissions", "historical_submissions"}:
            continue
        raw = (
            _capture_object(root, run_id, shared, item)[0]
            if shared else gzip.decompress((destination / item["object_path"]).read_bytes())
        )
        filing_rows.extend(_filing_rows(item, raw))
    filing_index = pd.DataFrame(filing_rows)
    if filing_index.empty:
        filing_index = pd.DataFrame(
            columns=[
                "accessionNumber", "filingDate", "reportDate",
                "acceptanceDateTime", "act", "form", "fileNumber",
                "filmNumber", "items", "size", "isXBRL", "isInlineXBRL",
                "primaryDocument", "primaryDocDescription", "issuer_id", "cik",
                "source_kind", "source_name", "source_sha256",
                "capture_timestamp",
            ]
        )
    filing_index = filing_index.sort_values(
        ["issuer_id", "filingDate", "accessionNumber"], kind="stable"
    ).drop_duplicates(
        ["issuer_id", "accessionNumber", "form", "source_sha256"], keep="last"
    ).reset_index(drop=True)
    filing_index.to_parquet(
        destination / "filing_index.parquet", index=False, compression="zstd"
    )
    unique_filings = filing_index.drop_duplicates(
        ["issuer_id", "accessionNumber", "form"], keep="last"
    )
    financial = unique_filings.loc[unique_filings["form"].isin(FINANCIAL_FORMS)]
    dated = filing_index.loc[filing_index["filingDate"].fillna("").ne("")]
    ranges = {
        issuer_id: {
            "first_filing_date": str(rows["filingDate"].min()),
            "last_filing_date": str(rows["filingDate"].max()),
        }
        for issuer_id, rows in dated.groupby("issuer_id", sort=True)
    }
    coverage = {
        "schema": "carina-sec-source-coverage-1.0",
        "issuers": int(retrievals["issuer_id"].nunique()),
        "retrievals": len(retrievals),
        "unique_source_objects": int(retrievals["source_sha256"].nunique()),
        "uncompressed_bytes": int(
            retrievals.drop_duplicates("source_sha256")["bytes"].sum()
        ),
        "compressed_bytes": int(
            retrievals.drop_duplicates("source_sha256")["compressed_bytes"].sum()
        ),
        "source_kinds": {
            str(key): int(value)
            for key, value in retrievals.groupby("source_kind").size().items()
        },
        "filing_metadata_rows": len(filing_index),
        "filings_discovered": len(unique_filings),
        "financial_filings_discovered": len(financial),
        "financial_filings_by_form": {
            str(key): int(value)
            for key, value in financial.groupby("form").size().items()
        },
        "financial_acceptance_timestamps_available": int(
            financial["acceptanceDateTime"].fillna("").ne("").sum()
        ),
        "filing_date_ranges": ranges,
        "original_financial_filings_captured": 0,
        "filing_xbrl_components_captured": 0,
        "original_filing_archive_status": "NOT_IMPLEMENTED_STAGE_2",
        "point_in_time_limitation": (
            "A capture vintage proves when Carina retrieved the response; current "
            "Company Facts is not certified as a historical as-known dataset."
        ),
        "companyfacts_scope": (
            "Complete API responses preserve every returned non-custom, "
            "entity-wide fact; filing-specific custom concepts and dimensions "
            "require original filing XBRL."
        ),
    }
    (destination / "coverage.json").write_bytes(sec.encoded(coverage))
    (destination / "issuer_plan.json").write_bytes(sec.encoded(state["plan"]))
    if task := state["plan"].get("collection_task"):
        budget = state.get("completed_budget_audit") or request_budget.audit(root, task["task_id"])
        if budget["attempts_consumed"] > task["request_limit"]:
            raise SecSourceError("SEC source request budget exceeded")
        (destination / "budget_audit.json").write_bytes(sec.encoded(budget))
    decisions = state.get("refresh_decisions", {})
    if baseline is not None:
        (destination / "refresh_decisions.json").write_bytes(sec.encoded(decisions))
    expected_historical = 0
    for item in state["captures"]:
        if item["source_kind"] != "submissions":
            continue
        source = json.loads(_capture_object(root, run_id, shared, item)[0])
        expected_historical += len(source.get("filings", {}).get("files", []))
    newly_captured_historical = sum(
        item["source_kind"] == "historical_submissions"
        for item in state["captures"]
    )
    reused_historical = sum(len(item["historical_indexes_reused"]) for item in decisions.values())
    actual_historical = newly_captured_historical + reused_historical
    new_facts = sum(item["source_kind"] == "companyfacts" for item in state["captures"])
    reused_facts = sum(bool(item["companyfacts_reused"]) for item in decisions.values())
    verification_report = {
        "schema": "carina-sec-source-verification-1.0",
        "status": "VERIFIED" if expected_historical == actual_historical else "INCOMPLETE",
        "issuer_plan_sha256": state["plan_sha256"],
        "issuers_planned": len(state["plan"]["issuers"]),
        "companyfacts_captured": new_facts,
        "companyfacts_reused": reused_facts,
        "current_submissions_captured": sum(
            item["source_kind"] == "submissions" for item in state["captures"]
        ),
        "historical_submission_indexes_expected": expected_historical,
        "historical_submission_indexes_captured": newly_captured_historical,
        "historical_submission_indexes_reused": reused_historical,
        "retrievals": len(retrievals),
        "unique_source_objects": int(retrievals["source_sha256"].nunique()),
        "deduplicated_retrievals": len(retrievals)
        - int(retrievals["source_sha256"].nunique()),
        "capture_vintages": int(retrievals["run_id"].nunique()),
        "raw_objects_manifest_bound": True,
        "code_and_runtime_manifest_bound": True,
        "curated_company_dataset_modified": False,
        "drive_sync_dataset": STAGED,
        "drive_sync_executed": False,
    }
    if verification_report["status"] != "VERIFIED":
        raise SecSourceError("Historical submissions capture is incomplete")
    (destination / "verification_report.json").write_bytes(
        sec.encoded(verification_report)
    )
    manifest = {
        "schema": ARCHIVE_SCHEMA,
        "status": "VERIFIED",
        "created_at": state["updated_at"],
        "run_id": run_id,
        "issuer_plan_sha256": state["plan_sha256"],
        "lineage": lineage,
        "runtime": _runtime(),
        "code": _code_binding(),
        "files": {**_inventory(destination), **shared_files},
    }
    (destination / "manifest.json").write_bytes(sec.encoded(manifest))
    verify(
        destination,
        shared_root=shared.root if shared else None,
        legacy_objects=legacy_objects,
    )
    return destination


def _object_digest(relative: str) -> str | None:
    match = re.fullmatch(r"objects/sha256/[a-f0-9]{2}/([a-f0-9]{64})\.json\.gz", relative)
    if match and relative == _object_relative(match[1]):
        return match[1]
    return None


def _verify_shared_files(
    path: Path, manifest: dict, shared: object_store.SharedObjectStore
) -> None:
    """Verify a metadata-only copy against the unchanged legacy manifest."""
    local = {}
    archived = {}
    for relative, binding in manifest["files"].items():
        dataset.safe_relative(relative)
        digest = _object_digest(relative)
        if digest is None:
            local[relative] = binding
        else:
            archived[digest] = (relative, binding)
    dataset.verify_files(path, {**manifest, "files": local})
    if not archived:
        raise SecSourceError("Shared archive has no source objects")
    for digest, (relative, expected) in archived.items():
        payload = shared.read_compressed(digest)
        if {"bytes": len(payload), "sha256": sec.digest(payload)} != expected:
            raise SecSourceError("Shared archive object checksum mismatch: " + relative)


def export_shared_candidate(source: Path, output: Path, shared_root: Path) -> dict:
    """Export verified archive metadata and exact objects for offline recovery."""
    source, output, shared_root = map(Path, (source, output, shared_root))
    if any(
        a.resolve().is_relative_to(b.resolve())
        for a, b in (
            (output, source), (shared_root, source),
            (shared_root, output), (output, shared_root),
        )
    ):
        raise SecSourceError("Archive, output, and shared store must be separate")
    if output.exists() or output.is_symlink():
        raise SecSourceError("Shared archive output must not exist")
    original = verify(source)
    manifest = _read_json(source / "manifest.json")
    shared = object_store.SharedObjectStore(shared_root)
    for relative, expected in manifest["files"].items():
        digest = _object_digest(relative)
        if digest is not None:
            shared.import_legacy(source / relative, digest)
            compressed = shared.path(digest).read_bytes()
            if {"bytes": len(compressed), "sha256": sec.digest(compressed)} != expected:
                raise SecSourceError("Shared store cannot reproduce original gzip bytes")
    output.mkdir()
    for relative in manifest["files"]:
        if _object_digest(relative) is None:
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / relative, target)
    shutil.copyfile(source / "manifest.json", output / "manifest.json")
    restored = verify(output, shared_root=shared_root)
    if restored != original:
        raise SecSourceError("Shared archive does not match the original")
    return restored


def verify(
    path: Path,
    *,
    shared_root: Path | None = None,
    legacy_objects: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """Verify the full manifest, raw-object hashes, and retrieval relationships."""
    path = Path(path)
    manifest = _read_json(path / "manifest.json")
    if manifest.get("schema") != ARCHIVE_SCHEMA or manifest.get("status") != "VERIFIED":
        raise SecSourceError("Unexpected SEC source archive manifest")
    shared = (
        object_store.SharedObjectStore(shared_root, legacy_objects=legacy_objects)
        if shared_root is not None else None
    )
    if shared is None:
        dataset.verify_files(path, manifest)
    else:
        _verify_shared_files(path, manifest, shared)
    plan = _read_json(path / "issuer_plan.json")
    if (
        plan.get("schema") != PLAN_SCHEMA
        or sec.digest(sec.encoded(plan)) != manifest.get("issuer_plan_sha256")
    ):
        raise SecSourceError("SEC source issuer plan binding mismatch")
    code = manifest.get("code", {})
    if set(code) != {"sec_source.py", "common.py", "dataset.py", "store.py"} or any(
        not re.fullmatch(r"[0-9a-f]{64}", value) for value in code.values()
    ):
        raise SecSourceError("SEC source code binding is invalid")
    retrievals = pd.read_parquet(path / "retrievals.parquet")
    required = {
        "retrieval_id", "issuer_id", "cik", "source_kind", "source_name", "source_url",
        "source_sha256", "object_path", "bytes", "compressed_bytes",
        "requested_at", "retrieved_at", "run_id", "attempts_sha256",
    }
    if not required.issubset(retrievals.columns):
        raise SecSourceError("SEC source retrieval table is incomplete")
    attempts = pd.read_parquet(path / "attempts.parquet")
    if set(attempts.columns) != {"retrieval_id", "attempt_number", "attempt_json"}:
        raise SecSourceError("SEC source attempt audit is incomplete")
    if set(attempts["retrieval_id"]) - set(retrievals["retrieval_id"]):
        raise SecSourceError("SEC source attempt audit has no retrieval")
    for row in retrievals.itertuples(index=False):
        audit = attempts.loc[attempts["retrieval_id"].eq(row.retrieval_id)].sort_values(
            "attempt_number", kind="stable"
        )
        try:
            values = [json.loads(value) for value in audit["attempt_json"]]
        except json.JSONDecodeError as exc:
            raise SecSourceError("SEC source attempt audit is not valid JSON") from exc
        if not values or sec.digest(sec.encoded(values)) != row.attempts_sha256:
            raise SecSourceError("SEC source attempt audit hash mismatch")
    for row in retrievals.drop_duplicates("source_sha256").itertuples(index=False):
        relative = _object_relative(row.source_sha256)
        if row.object_path != relative:
            raise SecSourceError("Raw object path/hash mismatch")
        if relative not in manifest["files"]:
            raise SecSourceError("Raw object missing from archive manifest")
        raw = (
            shared.read(row.source_sha256)
            if shared is not None
            else gzip.decompress((path / relative).read_bytes())
        )
        if sec.digest(raw) != row.source_sha256 or len(raw) != row.bytes:
            raise SecSourceError("Raw SEC object integrity failure")
        try:
            json.loads(raw)
        except json.JSONDecodeError as exc:
            raise SecSourceError("Archived SEC object is not JSON") from exc
    for row in retrievals.itertuples(index=False):
        if row.issuer_id != f"sec:{str(row.cik).zfill(10)}":
            raise SecSourceError("Retrieval issuer identity mismatch")
        requested = datetime.fromisoformat(row.requested_at)
        retrieved = datetime.fromisoformat(row.retrieved_at)
        if requested.tzinfo is None or retrieved.tzinfo is None or requested > retrieved:
            raise SecSourceError("Retrieval timestamp is invalid")
    coverage = _read_json(path / "coverage.json")
    if coverage.get("retrievals") != len(retrievals):
        raise SecSourceError("SEC source coverage count mismatch")
    filing_index = pd.read_parquet(path / "filing_index.parquet")
    filing_required = {
        "issuer_id", "cik", "accessionNumber", "form", "filingDate",
        "reportDate", "acceptanceDateTime", "primaryDocument",
        "source_sha256", "capture_timestamp",
    }
    if not filing_required.issubset(filing_index.columns):
        raise SecSourceError("SEC filing discovery index is incomplete")
    if set(filing_index["source_sha256"]) - set(retrievals["source_sha256"]):
        raise SecSourceError("Filing discovery provenance is missing")
    unique_filing_count = len(
        filing_index.drop_duplicates(["issuer_id", "accessionNumber", "form"])
    )
    if coverage.get("filing_metadata_rows") != len(filing_index):
        raise SecSourceError("SEC filing metadata row count mismatch")
    if coverage.get("filings_discovered") != unique_filing_count:
        raise SecSourceError("SEC filing discovery count mismatch")
    verification = _read_json(path / "verification_report.json")
    if (
        verification.get("schema") != "carina-sec-source-verification-1.0"
        or verification.get("status") != "VERIFIED"
        or verification.get("companyfacts_captured", -1) + verification.get("companyfacts_reused", 0)
        != verification.get("issuers_planned")
        or verification.get("current_submissions_captured")
        != verification.get("issuers_planned")
        or verification.get("historical_submission_indexes_expected")
        != verification.get("historical_submission_indexes_captured", -1)
        + verification.get("historical_submission_indexes_reused", 0)
    ):
        raise SecSourceError("SEC source verification report is incomplete")
    if baseline := plan.get("refresh_baseline"):
        if not manifest.get("lineage") or manifest["lineage"][-1] != baseline["manifest_sha256"]:
            raise SecSourceError("Refresh baseline lineage mismatch")
        decisions = _read_json(path / "refresh_decisions.json")
        indexed = retrievals.set_index("retrieval_id")
        if not indexed.index.is_unique:
            raise SecSourceError("Duplicate retrieval identity")
        for issuer, decision in decisions.items():
            references = [
                (retrieval_id, "historical_submissions", name)
                for name, retrieval_id in decision["historical_indexes_reused"].items()
            ]
            if decision["companyfacts_reused"]:
                references.append((decision["companyfacts_reused"], "companyfacts", ""))
            for retrieval_id, kind, name in references:
                if retrieval_id not in indexed.index:
                    raise SecSourceError("Reused retrieval missing from archive")
                row = indexed.loc[retrieval_id]
                if (row.issuer_id, row.source_kind, row.source_name) != (issuer, kind, name):
                    raise SecSourceError("Reused retrieval identity mismatch")
    return {
        "status": "VERIFIED",
        "manifest_sha256": sec.digest((path / "manifest.json").read_bytes()),
        "issuers": int(retrievals["issuer_id"].nunique()),
        "retrievals": len(retrievals),
        "unique_source_objects": int(retrievals["source_sha256"].nunique()),
    }


def promote(root: Path, run_id: str) -> dict[str, Any]:
    """Explicitly promote a built candidate; never called by capture or build."""
    root = Path(root)
    candidate = _run_dir(root, run_id) / "candidate"
    report = verify(candidate)
    staged = store.path_for(root, STAGED)
    staged.parent.mkdir(parents=True, exist_ok=True)
    new = staged.with_name(staged.name + ".new")
    if new.exists():
        shutil.rmtree(new)
    shutil.copytree(candidate, new)
    dataset.swap_in(new, staged)
    verify(staged)
    receipt = {
        "schema": "carina-sec-source-promotion-receipt-1.0",
        "run_id": run_id,
        "promoted_at": sec.now(),
        "manifest_sha256": report["manifest_sha256"],
    }
    _replace(store.path_for(root, f"receipts/sec-source-{run_id}.json"), receipt)
    return receipt


def estimate(path: Path) -> dict[str, Any]:
    """Return a conservative request-count estimate without network access."""
    plan, plan_sha = _normalize_plan(Path(path))
    issuers = len(plan["issuers"])
    return {
        "schema": "carina-sec-source-estimate-1.0",
        "issuer_plan_sha256": plan_sha,
        "issuers": issuers,
        "minimum_requests": issuers * 2,
        "additional_requests": "one per historical submissions index referenced",
        "maximum_run_bytes": MAX_RUN_BYTES,
        "maximum_response_bytes": MAX_RESPONSE_BYTES,
    }


def refresh_decision(
    prior: dict, current: dict, *, facts_retrieved_at: str,
    scanned_at: str, reconcile_after_days: int,
) -> dict:
    """Decide follow-up from two verified submissions responses for one issuer."""
    cik = str(current["cik"]).zfill(10)
    if not CIK.fullmatch(cik) or str(prior["cik"]).zfill(10) != cik:
        raise SecSourceError("Submissions issuer mismatch")
    last_facts = datetime.fromisoformat(facts_retrieved_at)
    scan = datetime.fromisoformat(scanned_at)
    if not last_facts.tzinfo or not scan.tzinfo or last_facts > scan or reconcile_after_days < 1:
        raise SecSourceError("Invalid reconciliation policy or timestamps")

    def by_accession(document):
        rows = _filing_rows(
            {"source_kind": "submissions", "issuer_id": f"sec:{cik}", "cik": cik,
             "source_name": "", "source_sha256": "", "retrieved_at": ""},
            sec.encoded(document),
        )
        result = {row["accessionNumber"]: row for row in rows}
        if len(result) != len(rows) or any(not key for key in result):
            raise SecSourceError("Invalid or duplicate submissions accession")
        return result

    def indexes(document):
        result = {}
        for row in document["filings"]["files"]:
            name = row["name"]
            if not HISTORICAL_NAME.fullmatch(name) or not name.startswith(f"CIK{cik}-") or name in result:
                raise SecSourceError("Invalid historical submissions index")
            result[name] = row
        return result

    before, after = by_accession(prior), by_accession(current)
    old_indexes, new_indexes = indexes(prior), indexes(current)
    changed = sorted(
        accession for accession, row in after.items()
        if row != before.get(accession)
        and (row["form"] in FINANCIAL_FORMS or before.get(accession, {}).get("form") in FINANCIAL_FORMS)
    )
    pending_indexes = sorted(name for name, value in new_indexes.items() if value != old_indexes.get(name))
    removed_recent = sorted(set(before) - set(after))
    removed_financial = [accession for accession in removed_recent if before[accession]["form"] in FINANCIAL_FORMS]
    periodic = scan - last_facts >= timedelta(days=reconcile_after_days)
    reasons = []
    if changed:
        reasons.append("FINANCIAL_ACCESSION_NEW_OR_REVISED")
    if removed_financial:
        reasons.append("FINANCIAL_ACCESSION_LEFT_RECENT_WINDOW")
    if set(old_indexes) - set(new_indexes):
        reasons.append("HISTORICAL_INDEX_NO_LONGER_LISTED")
    if periodic:
        reasons.append("PERIODIC_RECONCILIATION_DUE")
    return {
        "cik": cik,
        "companyfacts_refresh": bool(reasons),
        "reasons": reasons,
        "financial_accessions_to_check": changed,
        "financial_accessions_left_recent_window": removed_financial,
        "historical_indexes_to_check": pending_indexes,
        "historical_indexes_eligible_for_reuse": sorted(set(new_indexes) - set(pending_indexes)),
        "historical_indexes_no_longer_listed": sorted(set(old_indexes) - set(new_indexes)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="carina sec-source", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--run-id", required=True)
    plan.add_argument("--issuer-plan", type=Path, required=True)
    capture_parser = sub.add_parser("capture")
    capture_parser.add_argument("--run-id", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--run-id", required=True)
    build_parser.add_argument("--output", type=Path)
    verify_parser = sub.add_parser("verify")
    verify_parser.add_argument("path", type=Path)
    verify_parser.add_argument("--shared-root", type=Path)
    export_parser = sub.add_parser("export-shared-candidate")
    export_parser.add_argument("source", type=Path)
    export_parser.add_argument("output", type=Path)
    export_parser.add_argument("--shared-root", type=Path, required=True)
    promote_parser = sub.add_parser("promote")
    promote_parser.add_argument("--run-id", required=True)
    estimate_parser = sub.add_parser("estimate")
    estimate_parser.add_argument("--issuer-plan", type=Path, required=True)
    args = parser.parse_args(argv)
    root = settings.data() if args.command not in {"verify", "export-shared-candidate"} else None
    if args.command == "plan":
        result = initialize(root, args.run_id, args.issuer_plan)
        output = {"run_id": result["run_id"], "issuers": len(result["plan"]["issuers"])}
    elif args.command == "capture":
        result = capture(root, args.run_id)
        output = {
            "run_id": args.run_id,
            "captures": len(result["captures"]),
            "errors": result["errors"],
        }
    elif args.command == "build":
        shared = _shared_store(root, load(root, args.run_id))
        output = verify(
            build(root, args.run_id, output=args.output),
            shared_root=shared.root if shared else None,
        )
    elif args.command == "verify":
        output = verify(args.path, shared_root=args.shared_root)
    elif args.command == "export-shared-candidate":
        output = export_shared_candidate(args.source, args.output, args.shared_root)
    elif args.command == "promote":
        output = promote(root, args.run_id)
    else:
        output = estimate(args.issuer_plan)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 1 if args.command == "capture" and output["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
