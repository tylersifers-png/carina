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
from datetime import datetime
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

from carina import common as sec, dataset, settings, store


PLAN_SCHEMA = "carina-sec-issuer-plan-1.0"
RUN_SCHEMA = "carina-sec-source-run-1.0"
ARCHIVE_SCHEMA = "carina-sec-source-archive-1.0"
STAGED = "staged/sec-source"
RUNS = "runs/sec-source"
OBJECT_PREFIX = "objects/sha256"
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
) -> dict[str, Any]:
    url = _url(issuer["cik"], kind, name)
    value = _validate_response(raw, receipt, url, issuer["cik"], kind)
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


def capture(root: Path, run_id: str, *, fetch=None, limiter=None) -> dict[str, Any]:
    """Capture complete current responses and every referenced historical index."""
    root = Path(root)
    state = load(root, run_id)
    provider = fetch or sec.fetch
    user_agent = store.sec_user_agent(require_contact=fetch is None)
    limiter = limiter or RateLimiter()
    completed = set(state["completed_sources"])
    total = sum(int(item["bytes"]) for item in state["captures"])
    try:
        for issuer in state["plan"]["issuers"]:
            submissions = None
            for kind in ("submissions", "companyfacts"):
                key = _source_key(issuer["issuer_id"], kind)
                if key in completed:
                    if kind == "submissions":
                        prior = next(
                            item for item in state["captures"]
                            if _source_key(item["issuer_id"], item["source_kind"], item["source_name"]) == key
                        )
                        submissions = json.loads(
                            gzip.decompress(
                                (_run_dir(root, run_id) / prior["object_path"]).read_bytes()
                            )
                        )
                    continue
                limiter.wait()
                url = _url(issuer["cik"], kind)
                raw, receipt, attempts = _fetch_one(provider, url, user_agent)
                if total + len(raw) > MAX_RUN_BYTES:
                    raise SecSourceError("SEC source run exceeds bounded raw size")
                value = _record_capture(
                    root, run_id, state, issuer, kind, "", raw, receipt, attempts
                )
                completed.add(key)
                total += len(raw)
                if kind == "submissions":
                    submissions = value
            if submissions is None:
                raise SecSourceError("Current submissions response unavailable")
            files = submissions.get("filings", {}).get("files", [])
            if not isinstance(files, list):
                raise SecSourceError("Invalid historical submissions index")
            for metadata in files:
                name = metadata.get("name", "") if isinstance(metadata, dict) else ""
                if not HISTORICAL_NAME.fullmatch(name):
                    raise SecSourceError("Unsafe historical submissions filename")
                key = _source_key(issuer["issuer_id"], "historical_submissions", name)
                if key in completed:
                    continue
                limiter.wait()
                url = _url(issuer["cik"], "historical_submissions", name)
                raw, receipt, attempts = _fetch_one(provider, url, user_agent)
                if total + len(raw) > MAX_RUN_BYTES:
                    raise SecSourceError("SEC source run exceeds bounded raw size")
                _record_capture(
                    root,
                    run_id,
                    state,
                    issuer,
                    "historical_submissions",
                    name,
                    raw,
                    receipt,
                    attempts,
                )
                completed.add(key)
                total += len(raw)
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


def build(root: Path, run_id: str) -> Path:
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
    destination = _run_dir(root, run_id) / "candidate"
    if destination.exists():
        if any(destination.iterdir()):
            raise SecSourceError("Candidate destination must be empty")
    destination.mkdir(parents=True, exist_ok=True)
    staged = store.path_for(root, STAGED)
    existing, existing_attempts, lineage = _copy_existing(staged, destination)
    for item in state["captures"]:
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
        raw = gzip.decompress(
            (destination / item["object_path"]).read_bytes()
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
    expected_historical = 0
    for item in state["captures"]:
        if item["source_kind"] != "submissions":
            continue
        source = json.loads(
            gzip.decompress(
                (_run_dir(root, run_id) / item["object_path"]).read_bytes()
            )
        )
        expected_historical += len(source.get("filings", {}).get("files", []))
    actual_historical = sum(
        item["source_kind"] == "historical_submissions"
        for item in state["captures"]
    )
    verification_report = {
        "schema": "carina-sec-source-verification-1.0",
        "status": "VERIFIED" if expected_historical == actual_historical else "INCOMPLETE",
        "issuer_plan_sha256": state["plan_sha256"],
        "issuers_planned": len(state["plan"]["issuers"]),
        "companyfacts_captured": sum(
            item["source_kind"] == "companyfacts" for item in state["captures"]
        ),
        "current_submissions_captured": sum(
            item["source_kind"] == "submissions" for item in state["captures"]
        ),
        "historical_submission_indexes_expected": expected_historical,
        "historical_submission_indexes_captured": actual_historical,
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
        "files": _inventory(destination),
    }
    (destination / "manifest.json").write_bytes(sec.encoded(manifest))
    verify(destination)
    return destination


def verify(path: Path) -> dict[str, Any]:
    """Verify the full manifest, raw-object hashes, and retrieval relationships."""
    path = Path(path)
    manifest = _read_json(path / "manifest.json")
    if manifest.get("schema") != ARCHIVE_SCHEMA or manifest.get("status") != "VERIFIED":
        raise SecSourceError("Unexpected SEC source archive manifest")
    dataset.verify_files(path, manifest)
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
        compressed = (path / relative).read_bytes()
        raw = gzip.decompress(compressed)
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
        or verification.get("companyfacts_captured")
        != verification.get("issuers_planned")
        or verification.get("current_submissions_captured")
        != verification.get("issuers_planned")
        or verification.get("historical_submission_indexes_expected")
        != verification.get("historical_submission_indexes_captured")
    ):
        raise SecSourceError("SEC source verification report is incomplete")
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
    verify_parser = sub.add_parser("verify")
    verify_parser.add_argument("path", type=Path)
    promote_parser = sub.add_parser("promote")
    promote_parser.add_argument("--run-id", required=True)
    estimate_parser = sub.add_parser("estimate")
    estimate_parser.add_argument("--issuer-plan", type=Path, required=True)
    args = parser.parse_args(argv)
    root = settings.data()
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
        output = verify(build(root, args.run_id))
    elif args.command == "verify":
        output = verify(args.path)
    elif args.command == "promote":
        output = promote(root, args.run_id)
    else:
        output = estimate(args.issuer_plan)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 1 if args.command == "capture" and output["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
