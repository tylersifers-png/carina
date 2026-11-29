"""Capture a bounded archive of original SEC financial filings.

The caller selects exact accessions.  Carina captures filing directory indexes,
complete submission text, primary financial documents, filing-specific XBRL
components, and allowlisted SEC-hosted taxonomy dependencies.  Capture and build
never promote the candidate.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import gzip
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any
from urllib.parse import urljoin, urlparse

from lxml import etree, html
import pandas as pd

from carina import common as sec, dataset, request_budget, sec_source, settings, store


PLAN_SCHEMA = "carina-sec-filing-plan-1.0"
RUN_SCHEMA = "carina-sec-filing-run-1.0"
ARCHIVE_SCHEMA = "carina-sec-filing-archive-1.0"
RUNS = "runs/sec-filings"
OBJECT_PREFIX = "objects/sha256"
MAX_REQUESTS = 1_000_000
MAX_COMPRESSED_BYTES = 1024 * 1024 * 1024
MAX_RESPONSE_BYTES = 192 * 1024 * 1024
APPROACH_FRACTION = 0.90
ACCESSION = re.compile(r"\d{10}-\d{2}-\d{6}")
CIK = re.compile(r"\d{10}")
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
FINANCIAL_FORMS = sec_source.FINANCIAL_FORMS
XBRL_TYPES = {
    "EX-101", "EX-101.INS", "EX-101.SCH", "EX-101.CAL", "EX-101.DEF",
    "EX-101.LAB", "EX-101.PRE", "XBRL",
}
XBRL_SUFFIXES = (
    ".xsd", "_cal.xml", "_def.xml", "_lab.xml", "_pre.xml", "_htm.xml"
)
STANDARD_PREFIXES = {
    "dei", "us-gaap", "srt", "ifrs-full", "invest", "ffd", "ecd", "rxp",
    "country", "currency", "exch", "naics", "sic", "stpr",
}
DEPENDENCY_PATTERN = re.compile(
    rb"(schemaLocation|href)\s*=\s*[\"']([^\"']+)[\"']",
    re.IGNORECASE,
)


class SecFilingError(ValueError):
    """A Stage 2 plan, capture, or archive integrity failure."""


class SecFilingFetchError(SecFilingError):
    def __init__(self, message: str, attempts: list[dict[str, Any]]):
        super().__init__(message)
        self.attempts = attempts


class RateLimiter:
    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self.last: float | None = None

    def wait(self) -> None:
        now = time.monotonic()
        if self.last is not None and now - self.last < self.interval:
            time.sleep(self.interval - (now - self.last))
        self.last = time.monotonic()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise SecFilingError(f"Invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise SecFilingError(f"Expected JSON object: {path}")
    return value


def _replace(path: Path, value: Any) -> None:
    store.replace_generated(path, sec.encoded(value))


def _run_dir(root: Path, run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", run_id):
        raise SecFilingError("Invalid run id")
    return store.path_for(Path(root), f"{RUNS}/{run_id}")


def _state_path(root: Path, run_id: str) -> Path:
    return _run_dir(root, run_id) / "state.json"


def _normalize_plan(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    plan = json.loads(raw)
    if plan.get("schema") != PLAN_SCHEMA or not isinstance(plan.get("accessions"), list):
        raise SecFilingError(f"Filing plan must use {PLAN_SCHEMA}")
    limits = plan.get("limits", {})
    requests = int(limits.get("max_requests", 0))
    compressed = int(limits.get("max_compressed_bytes", 0))
    if not 1 <= requests <= MAX_REQUESTS:
        raise SecFilingError("Filing plan request limit exceeds the hard bound")
    if not 1 <= compressed <= MAX_COMPRESSED_BYTES:
        raise SecFilingError("Filing plan storage limit exceeds the hard bound")
    allowed = {
        "issuer_id", "cik", "accession", "form", "filing_date",
        "acceptance_datetime", "report_date", "primary_document", "cohorts",
    }
    accessions = []
    for item in plan["accessions"]:
        if not isinstance(item, dict) or set(item) != allowed:
            raise SecFilingError("Unexpected filing-plan fields")
        cik = str(item["cik"]).zfill(10)
        accession = str(item["accession"])
        if (
            not CIK.fullmatch(cik)
            or item["issuer_id"] != f"sec:{cik}"
            or not ACCESSION.fullmatch(accession)
            or item["form"] not in FINANCIAL_FORMS
            or not isinstance(item["cohorts"], list)
            or not item["cohorts"]
        ):
            raise SecFilingError("Invalid filing-plan identity or scope")
        primary = str(item["primary_document"] or "")
        if primary and not SAFE_NAME.fullmatch(primary):
            raise SecFilingError("Unsafe primary document name")
        accessions.append({**item, "cik": cik, "primary_document": primary})
    if not 1 <= len(accessions) <= 50:
        raise SecFilingError("Filing plan must contain 1–50 accessions")
    if len({item["accession"] for item in accessions}) != len(accessions):
        raise SecFilingError("Duplicate accession in filing plan")
    accessions.sort(key=lambda item: (item["issuer_id"], item["filing_date"], item["accession"]))
    scope_sha256 = sec.digest(
        sec.encoded(
            {
                "source_archive_manifest_sha256": plan["source_archive_manifest_sha256"],
                "accessions": [
                    {
                        key: item[key]
                        for key in ("issuer_id", "cik", "accession", "form")
                    }
                    for item in accessions
                ],
            }
        )
    )
    task = request_budget.normalize_task(plan.get("collection_task"), scope_sha256)
    if task["request_limit"] != requests or task["storage_limit_bytes"] != compressed:
        raise SecFilingError("Filing-plan limits differ from the approved collection task")
    normalized = {
        "schema": PLAN_SCHEMA,
        "source_archive_manifest_sha256": plan["source_archive_manifest_sha256"],
        "limits": {
            "max_requests": requests,
            "max_compressed_bytes": compressed,
        },
        "collection_task": task,
        "scope_sha256": scope_sha256,
        "accessions": accessions,
        "source_plan_sha256": sec.digest(raw),
    }
    if not re.fullmatch(r"[0-9a-f]{64}", normalized["source_archive_manifest_sha256"]):
        raise SecFilingError("Invalid Stage 1 archive binding")
    return normalized, sec.digest(sec.encoded(normalized))


def initialize(root: Path, run_id: str, plan_path: Path) -> dict[str, Any]:
    root = Path(root)
    plan, plan_sha = _normalize_plan(Path(plan_path))
    request_budget.register(root, plan["collection_task"])
    state_path = _state_path(root, run_id)
    if state_path.exists():
        state = _read_json(state_path)
        if state.get("schema") != RUN_SCHEMA or state.get("plan_sha256") != plan_sha:
            raise SecFilingError("Existing run is bound to a different filing plan")
        return state
    run = state_path.parent
    if run.exists() and any(run.iterdir()):
        raise SecFilingError("Run destination must be empty")
    run.mkdir(parents=True, exist_ok=True)
    state = {
        "schema": RUN_SCHEMA,
        "run_id": run_id,
        "plan": plan,
        "plan_sha256": plan_sha,
        "created_at": sec.now(),
        "updated_at": sec.now(),
        "request_count": 0,
        "captures": [],
        "completed_sources": [],
        "completed_accessions": [],
        "discoveries": {},
        "dependencies": {},
        "errors": {},
    }
    _replace(state_path, state)
    return state


def load(root: Path, run_id: str) -> dict[str, Any]:
    state = _read_json(_state_path(Path(root), run_id))
    if state.get("schema") != RUN_SCHEMA or state.get("run_id") != run_id:
        raise SecFilingError("SEC filing run identity mismatch")
    return state


def _accession_base(item: dict[str, Any]) -> str:
    return (
        "https://www.sec.gov/Archives/edgar/data/"
        f"{int(item['cik'])}/{item['accession'].replace('-', '')}/"
    )


def _object_relative(sha256: str) -> str:
    sec.identity(sha256)
    return f"{OBJECT_PREFIX}/{sha256[:2]}/{sha256}.gz"


def _compressed_total(state: dict[str, Any]) -> int:
    unique = {}
    for item in state["captures"]:
        unique[item["source_sha256"]] = int(item["compressed_bytes"])
    return sum(unique.values())


def _write_object(run: Path, raw: bytes) -> tuple[str, int]:
    sha256 = sec.digest(raw)
    relative = _object_relative(sha256)
    compressed = gzip.compress(raw, compresslevel=6, mtime=0)
    path = run / relative
    if path.exists():
        if gzip.decompress(path.read_bytes()) != raw:
            raise SecFilingError("Content-addressed object collision")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        sec.write(path, compressed)
    return relative, len(compressed)


def _content_type(receipt: dict[str, Any]) -> str:
    return str(receipt.get("content_type") or "").split(";", 1)[0].strip().lower()


def _reuse_from_task(
    root: Path,
    run_id: str,
    state: dict[str, Any],
    *,
    key: str,
    url: str,
    role: str,
    filing: dict[str, Any] | None,
    document_name: str,
) -> bytes | None:
    task_id = state["plan"]["collection_task"]["task_id"]
    runs = store.path_for(Path(root), RUNS)
    if not runs.exists():
        return None
    for state_path in sorted(runs.glob("*/state.json")):
        if state_path == _state_path(root, run_id):
            continue
        try:
            other = json.loads(state_path.read_bytes())
        except (OSError, json.JSONDecodeError):
            continue
        if (
            other.get("schema") != RUN_SCHEMA
            or other.get("plan", {}).get("collection_task", {}).get("task_id") != task_id
        ):
            continue
        source = next(
            (item for item in other.get("captures", []) if item.get("source_url") == url),
            None,
        )
        if source is None:
            continue
        object_source = state_path.parent / source["object_path"]
        compressed = object_source.read_bytes()
        raw = gzip.decompress(compressed)
        if sec.digest(raw) != source["source_sha256"]:
            raise SecFilingError("Reusable source object failed integrity verification")
        object_target = _run_dir(root, run_id) / source["object_path"]
        object_target.parent.mkdir(parents=True, exist_ok=True)
        if object_target.exists() and object_target.read_bytes() != compressed:
            raise SecFilingError("Reusable object conflicts with current run")
        if not object_target.exists():
            shutil.copyfile(object_source, object_target)
        capture = {
            **source,
            "source_key": key,
            "issuer_id": filing["issuer_id"] if filing else "",
            "cik": filing["cik"] if filing else "",
            "accession": filing["accession"] if filing else "",
            "role": role,
            "document_name": document_name,
            "reused_from_run_id": other["run_id"],
            "reused_without_request": True,
        }
        state["captures"].append(capture)
        state["completed_sources"].append(key)
        state["updated_at"] = sec.now()
        _replace(_state_path(root, run_id), state)
        return raw
    return None


def _capture_source(
    root: Path,
    run_id: str,
    state: dict[str, Any],
    *,
    key: str,
    url: str,
    role: str,
    filing: dict[str, Any] | None,
    document_name: str,
    fetch,
    limiter,
) -> bytes:
    prior = next((item for item in state["captures"] if item["source_key"] == key), None)
    if prior is not None:
        return gzip.decompress((_run_dir(root, run_id) / prior["object_path"]).read_bytes())
    prior_url = next((item for item in state["captures"] if item["source_url"] == url), None)
    if prior_url is not None:
        return gzip.decompress(
            (_run_dir(root, run_id) / prior_url["object_path"]).read_bytes()
        )
    reused = _reuse_from_task(
        root, run_id, state, key=key, url=url, role=role, filing=filing,
        document_name=document_name,
    )
    if reused is not None:
        return reused
    limits = state["plan"]["limits"]
    if _compressed_total(state) >= int(limits["max_compressed_bytes"] * APPROACH_FRACTION):
        raise SecFilingError("COMPRESSED_STORAGE_LIMIT_APPROACHED")
    limiter.wait()
    task_id = state["plan"]["collection_task"]["task_id"]

    def authorize(target):
        return request_budget.authorize(root, task_id, run_id, target)

    def record(attempt_id, outcome, receipt):
        request_budget.record_outcome(root, attempt_id, outcome, receipt)

    if fetch is sec.fetch:
        raw, attempts = fetch(
            url,
            store.sec_user_agent(require_contact=True),
            max_body=MAX_RESPONSE_BYTES,
            attempt_authorizer=authorize,
            attempt_recorder=record,
        )
    else:
        attempt_id = authorize(url)
        try:
            raw, attempts = fetch(
                url, store.sec_user_agent(require_contact=False), max_body=MAX_RESPONSE_BYTES
            )
        except Exception:
            record(attempt_id, "PROVIDER_ERROR", None)
            raise
        receipt = attempts[-1] if attempts else None
        record(attempt_id, "HTTP_RESPONSE" if raw is not None else "REQUEST_ERROR", receipt)
    state["request_count"] += len(attempts)
    state["updated_at"] = sec.now()
    if raw is None:
        _replace(_state_path(root, run_id), state)
        latest = attempts[-1] if attempts else {}
        reason = latest.get("http_status", latest.get("error_type", "no receipt"))
        raise SecFilingFetchError(f"SEC filing source unavailable: {reason}", attempts)
    receipt = attempts[-1]
    sec.receipt_valid(receipt, raw, url)
    compressed = gzip.compress(raw, compresslevel=6, mtime=0)
    sha256 = sec.digest(raw)
    existing = {item["source_sha256"] for item in state["captures"]}
    addition = 0 if sha256 in existing else len(compressed)
    if _compressed_total(state) + addition > limits["max_compressed_bytes"]:
        state["errors"][key] = {
            "type": "SecFilingError",
            "message": "COMPRESSED_STORAGE_LIMIT_REACHED",
            "attempts": attempts,
        }
        _replace(_state_path(root, run_id), state)
        raise SecFilingError("COMPRESSED_STORAGE_LIMIT_REACHED")
    relative, compressed_bytes = _write_object(_run_dir(root, run_id), raw)
    capture = {
        "source_key": key,
        "issuer_id": filing["issuer_id"] if filing else "",
        "cik": filing["cik"] if filing else "",
        "accession": filing["accession"] if filing else "",
        "role": role,
        "document_name": document_name,
        "source_url": url,
        "source_sha256": sha256,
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
    state["captures"].append(capture)
    state["completed_sources"].append(key)
    state["errors"].pop(key, None)
    _replace(_state_path(root, run_id), state)
    return raw


def _index_items(raw: bytes) -> list[dict[str, Any]]:
    try:
        value = json.loads(raw)
        items = value["directory"]["item"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise SecFilingError("Invalid SEC accession directory index") from exc
    result = []
    for item in items:
        name = str(item.get("name", ""))
        if not SAFE_NAME.fullmatch(name):
            raise SecFilingError("Unsafe accession directory item")
        result.append(
            {
                "name": name,
                "directory_type": str(item.get("type", "")),
                "directory_size": int(item.get("size") or 0),
                "last_modified": str(item.get("last-modified", "")),
            }
        )
    return result


def _sgml_documents(raw: bytes) -> list[dict[str, str]]:
    result = []
    for block in re.findall(rb"<DOCUMENT>(.*?)</DOCUMENT>", raw, re.I | re.S):
        row = {}
        for field, tag in (
            ("document_type", b"TYPE"),
            ("sequence", b"SEQUENCE"),
            ("name", b"FILENAME"),
            ("description", b"DESCRIPTION"),
        ):
            match = re.search(rb"<" + tag + rb">\s*([^\r\n<]+)", block, re.I)
            row[field] = match.group(1).decode("utf-8", "replace").strip() if match else ""
        if row["name"] and SAFE_NAME.fullmatch(row["name"]):
            result.append(row)
    return result


def _component_reason(
    name: str, document_type: str, filing: dict[str, Any]
) -> str:
    lower = name.lower()
    upper = document_type.upper()
    if name == filing["primary_document"]:
        return "PRIMARY_FINANCIAL_DOCUMENT"
    if upper in XBRL_TYPES or upper.startswith("EX-101"):
        return "FILING_XBRL_COMPONENT"
    if lower.endswith(XBRL_SUFFIXES):
        return "FILING_XBRL_COMPONENT"
    return ""


def _discover_dependencies(raw: bytes, base_url: str) -> set[str]:
    result = set()
    for match in DEPENDENCY_PATTERN.finditer(raw):
        attribute = match.group(1).decode("ascii", "ignore").lower()
        raw_value = match.group(2).decode("utf-8", "replace").strip()
        values = raw_value.split()
        if attribute == "schemalocation" and len(values) > 1 and len(values) % 2 == 0:
            values = values[1::2]
        for value in values:
            if not value or value.startswith(("#", "javascript:", "data:")):
                continue
            url = urljoin(base_url, value)
            parsed = urlparse(url)
            if parsed.scheme == "http" and parsed.netloc == "xbrl.sec.gov":
                url = "https://" + parsed.netloc + parsed.path
                parsed = urlparse(url)
            url = parsed._replace(query="", fragment="").geturl()
            if (
                urlparse(url).scheme in {"http", "https"}
                and urlparse(url).path.lower().endswith((".xsd", ".xml"))
            ):
                result.add(url)
    return result


def _dependency_allowed(url: str, accession_base: str) -> tuple[bool, str]:
    parsed = urlparse(url)
    if url.startswith(accession_base):
        return True, "ACCESSION_DEPENDENCY"
    if parsed.scheme == "https" and parsed.netloc == "xbrl.sec.gov":
        return True, "SEC_STANDARD_TAXONOMY_DEPENDENCY"
    return False, "EXTERNAL_DEPENDENCY_NOT_CAPTURED"


def _capture_accession(root, run_id, state, filing, fetch, limiter):
    accession = filing["accession"]
    base = _accession_base(filing)
    index_url = base + "index.json"
    complete_name = accession + ".txt"
    complete_url = base + complete_name
    index_raw = _capture_source(
        root, run_id, state, key=f"{accession}|index", url=index_url,
        role="filing_index", filing=filing, document_name="index.json",
        fetch=fetch, limiter=limiter,
    )
    complete_raw = _capture_source(
        root, run_id, state, key=f"{accession}|complete", url=complete_url,
        role="complete_submission", filing=filing, document_name=complete_name,
        fetch=fetch, limiter=limiter,
    )
    items = _index_items(index_raw)
    documents = _sgml_documents(complete_raw)
    types = {item["name"]: item["document_type"] for item in documents}
    if not filing["primary_document"]:
        primary = next(
            (item["name"] for item in documents if item["document_type"].upper() == filing["form"]),
            "",
        )
        filing = {**filing, "primary_document": primary}
    discovered = []
    selected_names = []
    for item in items:
        name = item["name"]
        reason = _component_reason(name, types.get(name, ""), filing)
        selected = bool(reason) and name not in {complete_name, "index.json"}
        discovered.append(
            {
                **item,
                "document_type": types.get(name, ""),
                "description": next(
                    (doc["description"] for doc in documents if doc["name"] == name), ""
                ),
                "selected": selected,
                "selection_reason": reason or "OUTSIDE_FINANCIAL_ARCHIVE_SCOPE",
            }
        )
        if selected:
            selected_names.append(name)
    if filing["primary_document"] and filing["primary_document"] not in {item["name"] for item in items}:
        raise SecFilingError("Primary document is absent from accession directory")
    for name in selected_names:
        row = next(item for item in discovered if item["name"] == name)
        role = (
            "primary_document"
            if row["selection_reason"] == "PRIMARY_FINANCIAL_DOCUMENT"
            else "filing_xbrl_component"
        )
        _capture_source(
            root, run_id, state, key=f"{accession}|component|{name}",
            url=base + name, role=role, filing=filing, document_name=name,
            fetch=fetch, limiter=limiter,
        )
    state["discoveries"][accession] = {
        "filing": filing,
        "components": discovered,
        "sgml_documents": documents,
    }
    _replace(_state_path(root, run_id), state)

    pending = set()
    scanned = set()
    while True:
        relevant = [
            item for item in state["captures"]
            if item["accession"] == accession
            and item["role"] in {"primary_document", "filing_xbrl_component", "accession_dependency"}
        ]
        for capture in relevant:
            if capture["source_key"] in scanned:
                continue
            scanned.add(capture["source_key"])
            raw = gzip.decompress((_run_dir(root, run_id) / capture["object_path"]).read_bytes())
            pending.update(_discover_dependencies(raw, capture["source_url"]))
        pending = {
            url for url in pending
            if f"{accession}|{url}" not in state["dependencies"]
        }
        if not pending:
            break
        url = sorted(pending)[0]
        pending.remove(url)
        allowed, reason = _dependency_allowed(url, base)
        dependency = {
            "source_accession": accession,
            "url": url,
            "status": "MISSING",
            "reason": reason,
            "source_sha256": "",
        }
        existing_capture = next(
            (item for item in state["captures"] if item["source_url"] == url), None
        )
        if existing_capture is not None:
            dependency.update(
                status="CAPTURED", source_sha256=existing_capture["source_sha256"]
            )
            state["dependencies"][f"{accession}|{url}"] = dependency
            _replace(_state_path(root, run_id), state)
            continue
        dependency_path = urlparse(url).path.lower()
        capture_dependency = (
            reason == "SEC_STANDARD_TAXONOMY_DEPENDENCY"
            and dependency_path.endswith((".xsd", ".xml"))
        ) or (
            reason == "ACCESSION_DEPENDENCY"
            and dependency_path.endswith(XBRL_SUFFIXES)
        )
        if allowed and capture_dependency:
            name = Path(urlparse(url).path).name
            role = "accession_dependency" if url.startswith(base) else "taxonomy_dependency"
            raw = _capture_source(
                root, run_id, state, key=f"dependency|{url}", url=url,
                role=role, filing=filing if role == "accession_dependency" else None,
                document_name=name, fetch=fetch, limiter=limiter,
            )
            capture = next(item for item in state["captures"] if item["source_url"] == url)
            dependency.update(status="CAPTURED", source_sha256=capture["source_sha256"])
            if role == "accession_dependency":
                pending.update(_discover_dependencies(raw, url))
            else:
                for child in sorted(_discover_dependencies(raw, url)):
                    child_key = f"{accession}|{child}"
                    state["dependencies"].setdefault(
                        child_key,
                        {
                            "source_accession": accession,
                            "url": child,
                            "status": "MISSING",
                            "reason": (
                                "TRANSITIVE_STANDARD_TAXONOMY_DEPENDENCY_NOT_CAPTURED"
                            ),
                            "source_sha256": "",
                        },
                    )
        elif allowed:
            dependency["reason"] = "NON_XML_DEPENDENCY_NOT_REQUIRED"
        state["dependencies"][f"{accession}|{url}"] = dependency
        _replace(_state_path(root, run_id), state)
    state["completed_accessions"].append(accession)
    state["completed_accessions"] = sorted(set(state["completed_accessions"]))
    state["errors"].pop(accession, None)
    _replace(_state_path(root, run_id), state)


def capture(root: Path, run_id: str, *, fetch=None, limiter=None) -> dict[str, Any]:
    root = Path(root)
    state = load(root, run_id)
    provider = fetch or sec.fetch
    limiter = limiter or RateLimiter()
    try:
        for filing in state["plan"]["accessions"]:
            if filing["accession"] in state["completed_accessions"]:
                continue
            _capture_accession(root, run_id, state, filing, provider, limiter)
    except KeyboardInterrupt as exc:
        _replace(_state_path(root, run_id), state)
        raise SystemExit(130) from exc
    except Exception as exc:
        accession = locals().get("filing", {}).get("accession", "unknown")
        state["errors"][accession] = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
        if isinstance(exc, SecFilingFetchError):
            state["errors"][accession]["attempts"] = exc.attempts
        state["updated_at"] = sec.now()
        _replace(_state_path(root, run_id), state)
    return state


def _runtime() -> dict[str, str]:
    result = {"python": os.sys.version.split()[0], "carina": sec.code_version()}
    for package in ("pandas", "pyarrow", "lxml"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "missing"
    return result


def _code_binding() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {
        name: sec.digest((root / name).read_bytes())
        for name in ("sec_filings.py", "sec_source.py", "common.py", "dataset.py", "store.py")
    }


def _primary_text(raw: bytes) -> str:
    try:
        tree = html.fromstring(raw)
        return " ".join(tree.text_content().split()).lower()
    except (etree.ParserError, ValueError, UnicodeDecodeError):
        return raw.decode("utf-8", "ignore").lower()


def _offline_validation(state: dict[str, Any], run: Path) -> pd.DataFrame:
    rows = []
    captures = state["captures"]
    for filing in state["plan"]["accessions"]:
        accession = filing["accession"]
        related = [item for item in captures if item["accession"] == accession]
        primary = next((item for item in related if item["role"] == "primary_document"), None)
        primary_raw = gzip.decompress((run / primary["object_path"]).read_bytes()) if primary else b""
        text = _primary_text(primary_raw) if primary_raw else ""
        structured = [item for item in related if item["role"] in {"filing_xbrl_component", "accession_dependency"}]
        custom_concepts = set()
        explicit_members = []
        contexts = 0
        ix_facts = 0
        for item in [*structured, *([primary] if primary else [])]:
            raw = gzip.decompress((run / item["object_path"]).read_bytes())
            decoded = raw.decode("utf-8", "ignore")
            contexts += len(re.findall(r"<[^>]*:?context\b", decoded, re.I))
            explicit_members.extend(
                re.findall(r"<[^>]*:?explicitMember[^>]*>([^<]+)", decoded, re.I)
            )
            facts = re.findall(
                r"<ix:(?:nonfraction|nonnumeric|fraction)\b[^>]*\bname=[\"']([^\"']+)",
                decoded,
                re.I,
            )
            ix_facts += len(facts)
            for fact in facts:
                prefix = fact.split(":", 1)[0].lower() if ":" in fact else ""
                if prefix and prefix not in STANDARD_PREFIXES:
                    custom_concepts.add(fact)
            if item["document_name"].lower().endswith(".xsd"):
                try:
                    tree = etree.fromstring(raw)
                    namespace = str(tree.get("targetNamespace") or "")
                    if namespace and "xbrl.sec.gov" not in namespace:
                        for element in tree.xpath("//*[local-name()='element'][@name]"):
                            custom_concepts.add(str(element.get("name")))
                except etree.XMLSyntaxError:
                    pass
        names = {item["document_name"].lower() for item in structured}
        dependencies = [
            item for item in state["dependencies"].values()
            if item["source_accession"] == accession
        ]
        rows.append(
            {
                "issuer_id": filing["issuer_id"],
                "accession": accession,
                "form": filing["form"],
                "filing_date": filing["filing_date"],
                "acceptance_datetime": filing["acceptance_datetime"],
                "primary_archived": primary is not None,
                "complete_submission_archived": any(item["role"] == "complete_submission" for item in related),
                "income_statement_identified": any(term in text for term in ("statements of operations", "statements of income", "statement of earnings")),
                "balance_sheet_identified": "balance sheet" in text,
                "cash_flow_statement_identified": "cash flow" in text,
                "equity_statement_identified": any(term in text for term in ("stockholders’ equity", "stockholders' equity", "shareholders’ equity", "shareholders' equity")),
                "footnotes_identified": any(term in text for term in ("notes to consolidated financial statements", "notes to financial statements")),
                "mda_identified": any(term in text for term in ("management’s discussion", "management's discussion", "management discussion and analysis")),
                "segment_disclosure_identified": "segment" in text or any("segment" in value.lower() for value in explicit_members),
                "inline_xbrl_facts": ix_facts,
                "custom_concepts": len(custom_concepts),
                "contexts": contexts,
                "dimensional_members": len(explicit_members),
                "schema_present": any(name.endswith(".xsd") for name in names),
                "presentation_linkbase_present": any(name.endswith("_pre.xml") for name in names),
                "calculation_linkbase_present": any(name.endswith("_cal.xml") for name in names),
                "definition_linkbase_present": any(name.endswith("_def.xml") for name in names),
                "label_linkbase_present": any(name.endswith("_lab.xml") for name in names),
                "dependencies_captured": sum(item["status"] == "CAPTURED" for item in dependencies),
                "dependencies_missing": sum(item["status"] != "CAPTURED" for item in dependencies),
                "archive_status": "ARCHIVED" if primary else "INCOMPLETE",
                "parse_status": "PARSED_LIMITED" if primary else "NOT_PARSED",
            }
        )
    return pd.DataFrame(rows)


def build(root: Path, run_id: str) -> Path:
    root = Path(root)
    state = load(root, run_id)
    planned = {item["accession"] for item in state["plan"]["accessions"]}
    if state["errors"] or planned != set(state["completed_accessions"]):
        raise SecFilingError("Stage 2 capture is incomplete")
    destination = _run_dir(root, run_id) / "candidate"
    if destination.exists() and any(destination.iterdir()):
        raise SecFilingError("Candidate destination must be empty")
    destination.mkdir(parents=True, exist_ok=True)
    for capture in state["captures"]:
        source = _run_dir(root, run_id) / capture["object_path"]
        target = destination / capture["object_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
    documents = []
    attempt_rows = []
    for item in state["captures"]:
        row = {key: value for key, value in item.items() if key != "attempts"}
        row["attempts_sha256"] = sec.digest(sec.encoded(item["attempts"]))
        row["retrieval_id"] = sec.digest(sec.encoded({
            "source_key": item["source_key"], "retrieved_at": item["retrieved_at"],
            "source_sha256": item["source_sha256"],
        }))
        documents.append(row)
        for number, attempt in enumerate(item["attempts"], start=1):
            attempt_rows.append({
                "retrieval_id": row["retrieval_id"],
                "attempt_number": number,
                "attempt_json": sec.encoded(attempt).decode().rstrip("\n"),
            })
    document_frame = pd.DataFrame(documents).sort_values(
        ["accession", "role", "document_name"], kind="stable"
    )
    document_frame.to_parquet(destination / "documents.parquet", index=False, compression="zstd")
    pd.DataFrame(attempt_rows).sort_values(
        ["retrieval_id", "attempt_number"], kind="stable"
    ).to_parquet(destination / "attempts.parquet", index=False, compression="zstd")
    filings = pd.DataFrame(state["plan"]["accessions"])
    filings.to_parquet(destination / "filings.parquet", index=False, compression="zstd")
    component_rows = []
    captured_names = defaultdict(dict)
    for item in state["captures"]:
        captured_names[item["accession"]][item["document_name"]] = item["source_sha256"]
    for accession, discovery in state["discoveries"].items():
        for item in discovery["components"]:
            component_rows.append({
                "accession": accession,
                **item,
                "capture_status": "CAPTURED" if item["name"] in captured_names[accession] else "EXCLUDED",
                "source_sha256": captured_names[accession].get(item["name"], ""),
            })
    pd.DataFrame(component_rows).sort_values(
        ["accession", "name"], kind="stable"
    ).to_parquet(destination / "filing_components.parquet", index=False, compression="zstd")
    dependencies = pd.DataFrame(list(state["dependencies"].values()))
    if dependencies.empty:
        dependencies = pd.DataFrame(
            columns=["source_accession", "url", "status", "reason", "source_sha256"]
        )
    dependencies.sort_values(["source_accession", "url"], kind="stable").to_parquet(
        destination / "dependencies.parquet", index=False, compression="zstd"
    )
    offline = _offline_validation(state, _run_dir(root, run_id))
    offline.to_parquet(destination / "offline_validation.parquet", index=False, compression="zstd")
    role_counts = Counter(document_frame["role"])
    unique_documents = document_frame.drop_duplicates("source_sha256")
    coverage = {
        "schema": "carina-sec-filing-coverage-1.0",
        "status": "VERIFIED_WITH_DOCUMENTED_GAPS" if (dependencies["status"] != "CAPTURED").any() else "VERIFIED_COMPLETE",
        "accessions_planned": len(filings),
        "accessions_archived": len(offline.loc[offline["archive_status"].eq("ARCHIVED")]),
        "forms": {str(k): int(v) for k, v in filings.groupby("form").size().items()},
        "cohorts": dict(Counter(cohort for values in filings["cohorts"] for cohort in values)),
        "documents_by_role": dict(sorted(role_counts.items())),
        "requests": state["request_count"],
        "unique_source_objects": len(unique_documents),
        "raw_bytes": int(unique_documents["bytes"].sum()),
        "compressed_bytes": int(unique_documents["compressed_bytes"].sum()),
        "request_limit": state["plan"]["limits"]["max_requests"],
        "compressed_limit": state["plan"]["limits"]["max_compressed_bytes"],
        "missing_dependency_references": int(
            (dependencies["status"] != "CAPTURED").sum()
        ),
        "missing_dependencies": int(
            dependencies.loc[
                dependencies["status"].ne("CAPTURED"), "url"
            ].nunique()
        ),
        "source_failures": 0,
        "archive_is_not_parse_equivalence": True,
    }
    (destination / "coverage.json").write_bytes(sec.encoded(coverage))
    by_role = document_frame.groupby("role", dropna=False).agg(
        requests=("source_key", "count"), raw_bytes=("bytes", "sum"),
        compressed_bytes=("compressed_bytes", "sum"),
    ).reset_index()
    comparison = {
        "schema": "carina-sec-filing-acquisition-comparison-1.0",
        "measured_by_role": by_role.to_dict("records"),
        "methods": {
            "individual_components": {
                "requests": int(document_frame[document_frame["role"].isin({"filing_index", "primary_document", "filing_xbrl_component", "accession_dependency", "taxonomy_dependency"})]["source_key"].nunique()),
                "compressed_bytes": int(document_frame[document_frame["role"].isin({"filing_index", "primary_document", "filing_xbrl_component", "accession_dependency", "taxonomy_dependency"})].drop_duplicates("source_sha256")["compressed_bytes"].sum()),
                "source_completeness": "Selected financial documents and dependencies; excluded attachments remain discoverable.",
            },
            "complete_submission": {
                "requests": int(document_frame[document_frame["role"].isin({"filing_index", "complete_submission"})]["source_key"].nunique()),
                "compressed_bytes": int(document_frame[document_frame["role"].isin({"filing_index", "complete_submission"})].drop_duplicates("source_sha256")["compressed_bytes"].sum()),
                "source_completeness": "All originally disseminated attachments in SGML; SEC-generated extracted files may require individual capture.",
            },
            "hybrid_pilot": {
                "requests": state["request_count"],
                "compressed_bytes": coverage["compressed_bytes"],
                "source_completeness": "Complete submission plus directly usable selected components and SEC-hosted dependencies.",
            },
            "sec_bulk_resources": {
                "requests": "Few large downloads",
                "source_completeness": "Company Facts/submissions bulk files do not contain original filing documents; daily feeds overcapture unrelated issuers and require SGML filtering.",
            },
        },
    }
    (destination / "acquisition_comparison.json").write_bytes(sec.encoded(comparison))
    (destination / "plan.json").write_bytes(sec.encoded(state["plan"]))
    (destination / "budget_audit.json").write_bytes(
        sec.encoded(request_budget.audit(root, state["plan"]["collection_task"]["task_id"]))
    )
    manifest = {
        "schema": ARCHIVE_SCHEMA,
        "status": coverage["status"],
        "created_at": state["updated_at"],
        "run_id": run_id,
        "plan_sha256": state["plan_sha256"],
        "source_archive_manifest_sha256": state["plan"]["source_archive_manifest_sha256"],
        "runtime": _runtime(),
        "code": _code_binding(),
        "files": dataset.inventory(destination),
    }
    (destination / "manifest.json").write_bytes(sec.encoded(manifest))
    verify(destination)
    return destination


def verify(path: Path) -> dict[str, Any]:
    path = Path(path)
    manifest = _read_json(path / "manifest.json")
    if manifest.get("schema") != ARCHIVE_SCHEMA or manifest.get("status") not in {
        "VERIFIED_COMPLETE", "VERIFIED_WITH_DOCUMENTED_GAPS"
    }:
        raise SecFilingError("Unexpected SEC filing archive manifest")
    dataset.verify_files(path, manifest)
    plan = _read_json(path / "plan.json")
    if sec.digest(sec.encoded(plan)) != manifest.get("plan_sha256"):
        raise SecFilingError("SEC filing plan binding mismatch")
    documents = pd.read_parquet(path / "documents.parquet")
    attempts = pd.read_parquet(path / "attempts.parquet")
    for row in documents.itertuples(index=False):
        raw = gzip.decompress((path / row.object_path).read_bytes())
        if sec.digest(raw) != row.source_sha256 or len(raw) != row.bytes:
            raise SecFilingError("SEC filing object integrity failure")
        audit = attempts.loc[attempts["retrieval_id"].eq(row.retrieval_id)].sort_values("attempt_number")
        values = [json.loads(value) for value in audit["attempt_json"]]
        if not values or sec.digest(sec.encoded(values)) != row.attempts_sha256:
            raise SecFilingError("SEC filing attempt audit mismatch")
        requested = datetime.fromisoformat(row.requested_at)
        retrieved = datetime.fromisoformat(row.retrieved_at)
        if requested.tzinfo is None or retrieved.tzinfo is None or requested > retrieved:
            raise SecFilingError("SEC filing retrieval timestamp is invalid")
    filings = pd.read_parquet(path / "filings.parquet")
    offline = pd.read_parquet(path / "offline_validation.parquet")
    coverage = _read_json(path / "coverage.json")
    if (
        coverage.get("accessions_planned") != len(filings)
        or coverage.get("accessions_archived") != len(offline.loc[offline["archive_status"].eq("ARCHIVED")])
        or coverage.get("requests") != len(documents)
        or coverage.get("requests") > coverage.get("request_limit")
        or coverage.get("compressed_bytes") > coverage.get("compressed_limit")
    ):
        raise SecFilingError("SEC filing coverage report mismatch")
    return {
        "status": manifest["status"],
        "manifest_sha256": sec.digest((path / "manifest.json").read_bytes()),
        "accessions": len(filings),
        "documents": len(documents),
        "requests": coverage["requests"],
        "compressed_bytes": coverage["compressed_bytes"],
        "missing_dependencies": coverage["missing_dependencies"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="carina sec-filings", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--run-id", required=True)
    plan.add_argument("--filing-plan", type=Path, required=True)
    capture_parser = sub.add_parser("capture")
    capture_parser.add_argument("--run-id", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--run-id", required=True)
    verify_parser = sub.add_parser("verify")
    verify_parser.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    root = settings.data()
    if args.command == "plan":
        state = initialize(root, args.run_id, args.filing_plan)
        output = {"run_id": args.run_id, "accessions": len(state["plan"]["accessions"])}
    elif args.command == "capture":
        state = capture(root, args.run_id)
        output = {
            "run_id": args.run_id,
            "completed_accessions": len(state["completed_accessions"]),
            "requests": state["request_count"],
            "compressed_bytes": _compressed_total(state),
            "errors": state["errors"],
        }
    elif args.command == "build":
        output = verify(build(root, args.run_id))
    else:
        output = verify(args.path)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 1 if args.command == "capture" and output["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
