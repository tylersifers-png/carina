"""Offline filing-level XBRL normalization and statement reconstruction."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import gzip
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

from lxml import etree, html
import pandas as pd

from carina import common as sec, dataset, sec_taxonomy


SCHEMA = "carina-sec-financial-normalization-1.0"
TEXT_LIMIT = 4096
MAX_DOCUMENT_BYTES = 192 * 1024 * 1024
MAX_XML_NODES = 2_000_000

TABLE_COLUMNS = {
    "filings": [
        "issuer_id", "cik", "accession", "form", "filing_date", "report_date",
        "filing_accepted_at", "source_retrieved_at", "normalized_at", "cohorts",
        "parser", "parser_version", "dependency_status", "parse_status",
        "source_manifest_sha256", "source_document_sha256", "facts", "contexts",
        "statements", "elapsed_seconds",
    ],
    "facts": [
        "fact_id", "issuer_id", "cik", "accession", "form", "namespace",
        "taxonomy_version", "concept", "qname", "reported_lexical_value",
        "parsed_value", "value_kind", "is_nil", "unit_id", "precision", "decimals",
        "scale", "sign", "transformation", "period_start", "period_end",
        "period_kind", "fiscal_year", "fiscal_period", "context_id", "language",
        "source_document", "source_document_sha256", "source_element_id",
        "source_line", "text_object_sha256", "filing_accepted_at",
        "source_retrieved_at", "normalized_at", "extraction_status", "validation_flags",
    ],
    "contexts": [
        "issuer_id", "accession", "context_id", "entity_scheme", "entity_identifier",
        "period_start", "period_end", "period_kind", "scenario_xml_sha256",
        "segment_xml_sha256",
    ],
    "dimensions": [
        "issuer_id", "accession", "context_id", "dimension_qname", "dimension_kind",
        "member_qname", "typed_value", "typed_value_sha256",
    ],
    "units": [
        "issuer_id", "accession", "unit_id", "numerator_measures", "denominator_measures",
    ],
    "presentation_nodes": [
        "issuer_id", "accession", "link_role", "role_definition", "statement_class",
        "concept_qname", "label", "is_abstract", "node_status",
    ],
    "presentation_arcs": [
        "issuer_id", "accession", "link_role", "parent_qname", "child_qname", "arc_order",
        "preferred_label", "arc_status",
    ],
    "calculation_arcs": [
        "issuer_id", "accession", "link_role", "parent_qname", "child_qname", "weight",
        "arc_order", "validation_status",
    ],
    "parse_issues": [
        "issuer_id", "accession", "severity", "code", "message", "source_url",
    ],
    "pre_xbrl_assessments": [
        "issuer_id", "accession", "form", "filing_date", "income_statement_identified",
        "balance_sheet_identified", "cash_flow_identified", "equity_statement_identified",
        "tables_identified", "feasibility", "limitations",
    ],
}

SORT_KEYS = {
    "filings": ["issuer_id", "accession"],
    "facts": ["fact_id"],
    "contexts": ["issuer_id", "accession", "context_id"],
    "dimensions": ["issuer_id", "accession", "context_id", "dimension_qname"],
    "units": ["issuer_id", "accession", "unit_id"],
    "presentation_nodes": ["issuer_id", "accession", "link_role", "concept_qname"],
    "presentation_arcs": ["issuer_id", "accession", "link_role", "parent_qname", "arc_order", "child_qname"],
    "calculation_arcs": ["issuer_id", "accession", "link_role", "parent_qname", "arc_order", "child_qname"],
    "parse_issues": ["issuer_id", "accession", "code", "message"],
    "pre_xbrl_assessments": ["issuer_id", "accession"],
}


class NormalizationError(ValueError):
    """An offline normalization input, parse, or candidate integrity error."""


def _empty(name: str) -> pd.DataFrame:
    return pd.DataFrame(columns=TABLE_COLUMNS[name])


def _read_json(path: Path) -> dict:
    value = json.loads(Path(path).read_bytes())
    if not isinstance(value, dict):
        raise NormalizationError(f"Expected JSON object: {path}")
    return value


def _runtime() -> dict[str, str]:
    result = {"python": os.sys.version.split()[0], "carina": sec.code_version()}
    for package in ("pandas", "pyarrow", "lxml", "arelle-release"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "missing"
    return result


def _code_binding() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {
        name: sec.digest((root / name).read_bytes())
        for name in (
            "financial_normalization.py", "sec_taxonomy.py", "dataset.py", "common.py"
        )
    }


def _taxonomy_version(namespace: str) -> str:
    parts = [part for part in namespace.rstrip("/").split("/") if part]
    for part in reversed(parts):
        if any(character.isdigit() for character in part):
            return part
    return ""


def _iso(value) -> str:
    if value is None:
        return ""
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _period_start(value) -> str:
    if value is None:
        return ""
    return value.date().isoformat() if hasattr(value, "date") else str(value)[:10]


def _period_end(value) -> str:
    """Convert Arelle's exclusive end datetime to the reported inclusive date."""
    if value is None:
        return ""
    adjusted = value - timedelta(days=1) if hasattr(value, "date") else value
    return adjusted.date().isoformat() if hasattr(adjusted, "date") else str(adjusted)[:10]


def _qname(value) -> str:
    if value is None:
        return ""
    namespace = getattr(value, "namespaceURI", "") or ""
    local = getattr(value, "localName", "") or str(value)
    return f"{{{namespace}}}{local}" if namespace else local


def _decimal(value: Any) -> str:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return ""
    return format(result, "f") if result.is_finite() else ""


def _statement_class(role_definition: str) -> str:
    text = role_definition.lower()
    # A disclosure title can contain phrases such as "balance sheet" or
    # "income" without being a primary statement.  Classify the role type
    # before inspecting its accounting subject so footnotes and schedules do
    # not silently enter the primary-statement surface.
    if "note" in text or "disclosure" in text:
        return "FOOTNOTE"
    if "schedule" in text:
        return "SUPPLEMENTAL_SCHEDULE"
    if "statement" not in text:
        return "UNKNOWN"
    if any(term in text for term in ("balance sheet", "financial position")):
        return "BALANCE_SHEET"
    if "cash flow" in text:
        return "CASH_FLOW_STATEMENT"
    if any(term in text for term in ("stockholders", "shareholders", "equity")):
        return "EQUITY_STATEMENT"
    if any(term in text for term in ("income", "operations", "earnings")):
        return "INCOME_STATEMENT"
    return "UNKNOWN"


def _source_bytes(stage2: Path, row) -> bytes:
    compressed = (stage2 / row.object_path).read_bytes()
    raw = gzip.decompress(compressed)
    if len(raw) > MAX_DOCUMENT_BYTES or sec.digest(raw) != row.source_sha256:
        raise NormalizationError("Archived filing object failed offline verification")
    return raw


def _pre_xbrl(stage2: Path, filing: dict, documents: pd.DataFrame) -> dict:
    primary = documents.loc[
        documents["accession"].eq(filing["accession"])
        & documents["role"].eq("primary_document")
    ]
    if primary.empty:
        text, tables = "", 0
    else:
        raw = _source_bytes(stage2, next(primary.itertuples(index=False)))
        parser = html.HTMLParser(no_network=True, recover=True, huge_tree=False)
        try:
            tree = html.fromstring(raw, parser=parser)
            if sum(1 for _ in tree.iter()) > MAX_XML_NODES:
                raise NormalizationError("Pre-XBRL document exceeds XML node bound")
            text = " ".join(tree.text_content().lower().split())
            tables = len(tree.xpath("//table"))
        except (etree.ParserError, ValueError):
            text = raw.decode("utf-8", "ignore").lower()
            tables = 0
    signals = {
        "income_statement": any(
            item in text for item in ("statements of operations", "statement of income")
        ),
        "balance_sheet": "balance sheet" in text,
        "cash_flow": "cash flow" in text,
        "equity_statement": any(
            item in text for item in ("stockholders' equity", "shareholders' equity")
        ),
    }
    missing = [name for name, found in signals.items() if not found]
    reason = (
        "AMENDMENT_SPECIFIC_SCOPE"
        if str(filing["form"]).endswith("/A")
        else "HISTORICAL_FILING_STRUCTURE_OR_HEADING_VARIATION"
    )
    limitation = "HTML/table discovery only; ambiguous table values are not normalized."
    if missing:
        limitation += f" Unidentified={','.join(missing)}; classification={reason}."
    return {
        "issuer_id": filing["issuer_id"], "accession": filing["accession"],
        "form": filing["form"], "filing_date": filing["filing_date"],
        "income_statement_identified": signals["income_statement"],
        "balance_sheet_identified": signals["balance_sheet"],
        "cash_flow_identified": signals["cash_flow"],
        "equity_statement_identified": signals["equity_statement"],
        "tables_identified": tables,
        "feasibility": "STATEMENTS_IDENTIFIED_NO_STRUCTURED_VALUES" if tables else "UNSUPPORTED_DOCUMENT_STRUCTURE",
        "limitations": limitation,
    }


def _cache_path(cache: Path, url: str) -> Path:
    """Return Arelle's deterministic on-disk WebCache path for a simple URL."""
    from urllib.parse import urlparse

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise NormalizationError("Unsafe taxonomy cache URL")
    parts = [part for part in parsed.path.split("/") if part]
    if not parts:
        raise NormalizationError("Taxonomy cache URL has no object name")
    return cache / parsed.scheme / parsed.netloc / Path(*parts)


def _write_cache(cache: Path, url: str, raw: bytes) -> None:
    path = _cache_path(cache, url)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != raw:
        raise NormalizationError("Conflicting taxonomy cache URL mapping")
    path.write_bytes(raw)


def _write_same_path_scheme_aliases(cache: Path, url: str, raw: bytes) -> None:
    """Cache an exact object under HTTP/HTTPS variants of the same host and path."""
    from urllib.parse import urlparse, urlunparse

    parsed = urlparse(url)
    _write_cache(cache, url, raw)
    if parsed.scheme in {"http", "https"}:
        other = parsed._replace(scheme="https" if parsed.scheme == "http" else "http")
        _write_cache(cache, urlunparse(other), raw)


def _taxonomy_rows(taxonomy: Path | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if taxonomy is None:
        return pd.DataFrame(), pd.DataFrame()
    sec_taxonomy.verify_archive(taxonomy)
    return (
        pd.read_parquet(Path(taxonomy) / "resources.parquet"),
        pd.read_parquet(Path(taxonomy) / "remaining_dependencies.parquet"),
    )


def _materialize(
    stage2: Path,
    accession: str,
    documents: pd.DataFrame,
    target: Path,
    taxonomy: Path | None,
    taxonomy_resources: pd.DataFrame,
) -> tuple[Path, dict[str, str]]:
    filing_roles = {"primary_document", "filing_xbrl_component", "accession_dependency"}
    rows = documents.loc[
        (
            documents["accession"].eq(accession)
            & documents["role"].isin(filing_roles)
        )
        | documents["role"].eq("taxonomy_dependency")
    ]
    hashes = {}
    entry = None
    instance_entry = None
    for row in rows.itertuples(index=False):
        if not row.document_name or Path(row.document_name).name != row.document_name:
            raise NormalizationError("Unsafe filing document name")
        raw = _source_bytes(stage2, row)
        if row.role == "taxonomy_dependency":
            _write_same_path_scheme_aliases(target / "cache", row.source_url, raw)
            continue
        path = target / row.document_name
        path.write_bytes(raw)
        hashes[row.document_name] = row.source_sha256
        if row.role == "primary_document":
            entry = path
        elif row.role == "filing_xbrl_component" and row.document_name.endswith(".xml"):
            try:
                xml_root = etree.fromstring(
                    raw,
                    parser=etree.XMLParser(
                        resolve_entities=False, no_network=True, huge_tree=False
                    ),
                )
                if etree.QName(xml_root).localname == "xbrl":
                    instance_entry = path
            except etree.XMLSyntaxError:
                pass
    if entry is None:
        raise NormalizationError("Filing has no primary document")
    if taxonomy is not None:
        for row in taxonomy_resources.itertuples(index=False):
            compressed = (Path(taxonomy) / row.object_path).read_bytes()
            raw = gzip.decompress(compressed)
            if sec.digest(raw) != row.source_sha256:
                raise NormalizationError("Taxonomy cache object failed verification")
            _write_same_path_scheme_aliases(target / "cache", row.source_url, raw)
            if row.resolved_url != row.source_url:
                _write_same_path_scheme_aliases(target / "cache", row.resolved_url, raw)
    return instance_entry or entry, hashes


def _arelle_extract(
    stage2: Path,
    filing: dict,
    documents: pd.DataFrame,
    output: Path,
    normalized_at: str,
    taxonomy: Path | None,
    taxonomy_resources: pd.DataFrame,
):
    try:
        from arelle import XbrlConst
        from arelle.RuntimeOptions import RuntimeOptions
        from arelle.api.Session import Session
    except ImportError as exc:
        raise NormalizationError("ARELLE_OPTIONAL_DEPENDENCY_MISSING") from exc
    facts, contexts, dimensions, units = [], [], [], []
    nodes, arcs, calculations, issues = [], [], [], []
    text_objects = {}
    context_objects = {}
    with tempfile.TemporaryDirectory(prefix="carina-xbrl-") as temporary:
        root = Path(temporary)
        entry, hashes = _materialize(
            stage2, filing["accession"], documents, root, taxonomy,
            taxonomy_resources,
        )
        options = RuntimeOptions(
            entrypointFile=str(entry), keepOpen=True, validate=True,
            workOffline=True, internetConnectivity="offline",
            disablePersistentConfig=True, cacheDirectory=str(root / "cache"),
            logLevel="warning", logFile="logToBuffer",
        )
        started = time.monotonic()
        with Session() as session:
            session.run(options)
            models = session.get_models()
            log_payload = json.loads(session.get_logs("json") or "{}")
            logs = log_payload.get("log", []) if isinstance(log_payload, dict) else log_payload
            if not models:
                raise NormalizationError("ARELLE_RETURNED_NO_MODEL")
            model = models[0]
            for item in logs:
                issues.append({
                    "issuer_id": filing["issuer_id"], "accession": filing["accession"],
                    "severity": str(item.get("level", "WARNING")),
                    "code": str(item.get("code", "ARELLE")),
                    "message": str(
                        item.get("message", {}).get("text", item.get("message", item))
                        if isinstance(item.get("message"), dict)
                        else item.get("message", item)
                    )[:4000], "source_url": "",
                })
            for context in model.contexts.values():
                period_kind = "FOREVER"
                start, end = "", ""
                if context.isInstantPeriod:
                    period_kind, end = "INSTANT", _period_end(context.instantDatetime)
                elif context.isStartEndPeriod:
                    period_kind = "DURATION"
                    start, end = _period_start(context.startDatetime), _period_end(context.endDatetime)
                entity = context.entityIdentifier or ("", "")
                scenario = getattr(context, "scenario", None)
                segment = getattr(context, "segment", None)
                scenario_raw = etree.tostring(scenario) if scenario is not None else b""
                segment_raw = etree.tostring(segment) if segment is not None else b""
                scenario_sha = sec.digest(scenario_raw) if scenario_raw else ""
                segment_sha = sec.digest(segment_raw) if segment_raw else ""
                if scenario_raw:
                    context_objects[scenario_sha] = scenario_raw
                if segment_raw:
                    context_objects[segment_sha] = segment_raw
                contexts.append({
                    "issuer_id": filing["issuer_id"], "accession": filing["accession"],
                    "context_id": context.id, "entity_scheme": entity[0],
                    "entity_identifier": entity[1], "period_start": start,
                    "period_end": end, "period_kind": period_kind,
                    "scenario_xml_sha256": scenario_sha,
                    "segment_xml_sha256": segment_sha,
                })
                for dimension_qname, member in context.qnameDims.items():
                    typed = ""
                    member_qname = ""
                    kind = "EXPLICIT" if member.isExplicit else "TYPED"
                    if member.isExplicit:
                        member_qname = _qname(member.memberQname)
                    elif member.typedMember is not None:
                        typed = etree.tostring(member.typedMember, encoding="unicode")
                    dimensions.append({
                        "issuer_id": filing["issuer_id"], "accession": filing["accession"],
                        "context_id": context.id, "dimension_qname": _qname(dimension_qname),
                        "dimension_kind": kind, "member_qname": member_qname,
                        "typed_value": typed, "typed_value_sha256": sec.digest(typed.encode()) if typed else "",
                    })
            for unit in model.units.values():
                numerator, denominator = unit.measures
                units.append({
                    "issuer_id": filing["issuer_id"], "accession": filing["accession"],
                    "unit_id": unit.id,
                    "numerator_measures": ";".join(sorted(_qname(item) for item in numerator)),
                    "denominator_measures": ";".join(sorted(_qname(item) for item in denominator)),
                })
            for fact_ordinal, fact in enumerate(model.facts):
                namespace = fact.qname.namespaceURI or ""
                lexical = fact.value or ""
                text_hash = ""
                retained_lexical = lexical
                if len(lexical) > TEXT_LIMIT:
                    text_hash = sec.digest(lexical.encode())
                    text_objects[text_hash] = lexical.encode()
                    retained_lexical = ""
                context = fact.context
                start = _period_start(context.startDatetime) if context is not None and context.isStartEndPeriod else ""
                end = ""
                kind = "UNKNOWN"
                if context is not None and context.isInstantPeriod:
                    kind, end = "INSTANT", _period_end(context.instantDatetime)
                elif context is not None and context.isStartEndPeriod:
                    kind, end = "DURATION", _period_end(context.endDatetime)
                concept = fact.concept
                numeric = bool(concept is not None and concept.isNumeric)
                parsed = (
                    _decimal(fact.xValue) if numeric
                    else lexical if len(lexical) <= TEXT_LIMIT
                    else ""
                )
                source_name = Path(fact.modelDocument.uri).name if fact.modelDocument else ""
                source_hash = hashes.get(source_name, "")
                identifier = {
                    "issuer_id": filing["issuer_id"], "accession": filing["accession"],
                    "qname": _qname(fact.qname), "context": fact.contextID or "",
                    "unit": fact.unitID or "", "line": int(fact.sourceline or 0),
                    "source_document": source_name,
                    "source_element_id": fact.get("id") or "",
                    "fact_ordinal": fact_ordinal,
                    "lexical_sha256": sec.digest(lexical.encode()),
                }
                facts.append({
                    "fact_id": sec.digest(sec.encoded(identifier)),
                    "issuer_id": filing["issuer_id"], "cik": filing["cik"],
                    "accession": filing["accession"], "form": filing["form"],
                    "namespace": namespace, "taxonomy_version": _taxonomy_version(namespace),
                    "concept": fact.qname.localName, "qname": _qname(fact.qname),
                    "reported_lexical_value": retained_lexical, "parsed_value": parsed,
                    "value_kind": "NUMERIC" if numeric else "TEXT",
                    "is_nil": bool(fact.isNil), "unit_id": fact.unitID or "",
                    "precision": fact.get("precision") or "", "decimals": fact.get("decimals") or "",
                    "scale": fact.get("scale") or "", "sign": fact.get("sign") or "",
                    "transformation": fact.get("format") or "", "period_start": start,
                    "period_end": end, "period_kind": kind,
                    "fiscal_year": "", "fiscal_period": "", "context_id": fact.contextID or "",
                    "language": fact.get("{http://www.w3.org/XML/1998/namespace}lang") or "",
                    "source_document": source_name, "source_document_sha256": source_hash,
                    "source_element_id": fact.get("id") or "", "source_line": int(fact.sourceline or 0),
                    "text_object_sha256": text_hash,
                    "filing_accepted_at": filing["acceptance_datetime"],
                    "source_retrieved_at": filing["source_retrieved_at"],
                    "normalized_at": normalized_at, "extraction_status": "PARSED",
                    "validation_flags": (
                        "TEXT_OBJECT_EXTERNALIZED" if text_hash
                        else "" if parsed or fact.isNil
                        else "UNPARSED_VALUE"
                    ),
                })
            role_types = model.roleTypes
            presentation = model.relationshipSet(XbrlConst.parentChild)
            for role in presentation.linkRoleUris:
                definition = role
                if role in role_types and role_types[role]:
                    definition = role_types[role][0].definition or role
                relationship_set = model.relationshipSet(XbrlConst.parentChild, role)
                concepts = set()
                for relation in relationship_set.modelRelationships:
                    parent, child = relation.fromModelObject, relation.toModelObject
                    if parent is None or child is None:
                        continue
                    concepts.update((parent, child))
                    arcs.append({
                        "issuer_id": filing["issuer_id"], "accession": filing["accession"],
                        "link_role": role, "parent_qname": _qname(parent.qname),
                        "child_qname": _qname(child.qname), "arc_order": float(relation.order or 0),
                        "preferred_label": relation.preferredLabel or "", "arc_status": "PARSED",
                    })
                for concept in sorted(concepts, key=lambda item: _qname(item.qname)):
                    nodes.append({
                        "issuer_id": filing["issuer_id"], "accession": filing["accession"],
                        "link_role": role, "role_definition": definition,
                        "statement_class": _statement_class(definition),
                        "concept_qname": _qname(concept.qname),
                        "label": concept.label(lang="en") or concept.qname.localName,
                        "is_abstract": bool(concept.isAbstract), "node_status": "STATEMENT_RECONSTRUCTED",
                    })
            calculation = model.relationshipSet(XbrlConst.summationItem)
            for relation in calculation.modelRelationships:
                if relation.fromModelObject is None or relation.toModelObject is None:
                    continue
                calculations.append({
                    "issuer_id": filing["issuer_id"], "accession": filing["accession"],
                    "link_role": relation.linkrole, "parent_qname": _qname(relation.fromModelObject.qname),
                    "child_qname": _qname(relation.toModelObject.qname),
                    "weight": float(relation.weight or 0), "arc_order": float(relation.order or 0),
                    "validation_status": "EVIDENCE_ONLY",
                })
        elapsed = time.monotonic() - started
    for sha256, raw in text_objects.items():
        relative = Path("text_objects") / "sha256" / sha256[:2] / f"{sha256}.txt.gz"
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(raw, mtime=0))
    for sha256, raw in context_objects.items():
        relative = Path("context_objects") / "sha256" / sha256[:2] / f"{sha256}.xml.gz"
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(raw, mtime=0))
    return {
        "facts": facts, "contexts": contexts, "dimensions": dimensions, "units": units,
        "presentation_nodes": nodes, "presentation_arcs": arcs,
        "calculation_arcs": calculations, "parse_issues": issues,
        "elapsed_seconds": elapsed,
    }


def build(
    stage2: Path,
    output: Path,
    taxonomy: Path | None = None,
    normalized_at: str | None = None,
) -> Path:
    stage2, output = Path(stage2), Path(output)
    if output.exists() and any(output.iterdir()):
        raise NormalizationError("Normalization destination must be empty")
    output.mkdir(parents=True, exist_ok=True)
    stage2_manifest = _read_json(stage2 / "manifest.json")
    documents = pd.read_parquet(stage2 / "documents.parquet")
    filings = pd.read_parquet(stage2 / "filings.parquet")
    dependencies = pd.read_parquet(stage2 / "dependencies.parquet")
    taxonomy_resources, taxonomy_remaining = _taxonomy_rows(taxonomy)
    normalized_at = normalized_at or datetime.now(timezone.utc).isoformat()
    normalized_stamp = datetime.fromisoformat(normalized_at.replace("Z", "+00:00"))
    if normalized_stamp.tzinfo is None:
        raise NormalizationError("Normalization timestamp requires timezone")
    rows = {name: [] for name in TABLE_COLUMNS}
    captured_taxonomy_urls = set(taxonomy_resources.get("source_url", [])) | set(
        taxonomy_resources.get("resolved_url", [])
    )
    unresolved = dependencies.loc[
        dependencies["status"].ne("CAPTURED")
        & ~dependencies["url"].isin(captured_taxonomy_urls)
    ].copy()
    remaining_rows = []
    if not taxonomy_remaining.empty:
        for row in taxonomy_remaining.to_dict("records"):
            for accession in row["affected_accessions"]:
                remaining_rows.append({
                    "source_accession": accession,
                    "url": row["url"],
                    "reason": row["reason"],
                    "status": "MISSING",
                })
    if remaining_rows:
        unresolved = pd.concat([unresolved, pd.DataFrame(remaining_rows)], ignore_index=True)
    missing_by_accession = {
        accession: group.to_dict("records")
        for accession, group in unresolved.groupby("source_accession")
    }
    retrieved = documents.groupby("accession")["retrieved_at"].min().to_dict()
    for filing in filings.sort_values(["issuer_id", "filing_date", "accession"], kind="stable").to_dict("records"):
        filing["source_retrieved_at"] = str(retrieved.get(filing["accession"], ""))
        cohorts = list(filing["cohorts"])
        source_document = documents.loc[
            documents["accession"].eq(filing["accession"])
            & documents["role"].eq("primary_document")
        ]
        source_sha = source_document.iloc[0]["source_sha256"] if not source_document.empty else ""
        started = time.monotonic()
        if "pre_xbrl" in cohorts:
            assessment = _pre_xbrl(stage2, filing, documents)
            rows["pre_xbrl_assessments"].append(assessment)
            parse_status, dependency_status, result = (
                "PRE_XBRL_FEASIBILITY_ONLY", "NOT_APPLICABLE", None
            )
        elif filing["accession"] in missing_by_accession:
            parse_status, dependency_status, result = (
                "BLOCKED_MISSING_DEPENDENCIES", "INCOMPLETE", None
            )
            for dependency in missing_by_accession[filing["accession"]]:
                rows["parse_issues"].append({
                    "issuer_id": filing["issuer_id"], "accession": filing["accession"],
                    "severity": "ERROR", "code": dependency["reason"],
                    "message": "Required taxonomy dependency is not archived.",
                    "source_url": dependency["url"],
                })
        else:
            dependency_status = "COMPLETE"
            try:
                result = _arelle_extract(
                    stage2, filing, documents, output, normalized_at, taxonomy,
                    taxonomy_resources,
                )
                parse_status = "PARSED" if result["facts"] else "PARSED_NO_FACTS"
                for name in (
                    "facts", "contexts", "dimensions", "units", "presentation_nodes",
                    "presentation_arcs", "calculation_arcs", "parse_issues",
                ):
                    rows[name].extend(result[name])
            except Exception as exc:
                result, parse_status = None, "EXTRACTION_FAILED"
                rows["parse_issues"].append({
                    "issuer_id": filing["issuer_id"], "accession": filing["accession"],
                    "severity": "ERROR", "code": type(exc).__name__,
                    "message": str(exc)[:4000], "source_url": "",
                })
        rows["filings"].append({
            "issuer_id": filing["issuer_id"], "cik": filing["cik"],
            "accession": filing["accession"], "form": filing["form"],
            "filing_date": filing["filing_date"], "report_date": filing["report_date"],
            "filing_accepted_at": filing["acceptance_datetime"],
            "source_retrieved_at": filing["source_retrieved_at"],
            "normalized_at": normalized_at, "cohorts": cohorts,
            "parser": "arelle" if "pre_xbrl" not in cohorts else "secure-html-feasibility",
            "parser_version": _runtime()["arelle-release"],
            "dependency_status": dependency_status, "parse_status": parse_status,
            "source_manifest_sha256": sec.digest((stage2 / "manifest.json").read_bytes()),
            "source_document_sha256": source_sha,
            "facts": len(result["facts"]) if result else 0,
            "contexts": len(result["contexts"]) if result else 0,
            "statements": len({item["link_role"] for item in result["presentation_nodes"]}) if result else 0,
            # Runtime belongs in the private review report, not deterministic data.
            "elapsed_seconds": 0.0,
        })
    for name, columns in TABLE_COLUMNS.items():
        frame = pd.DataFrame(rows[name], columns=columns)
        if not frame.empty:
            frame = frame.sort_values(SORT_KEYS[name], kind="stable").reset_index(drop=True)
        frame.to_parquet(output / f"{name}.parquet", index=False, compression="zstd")
    parse_statuses = [row["parse_status"] for row in rows["filings"]]
    status = (
        "VERIFIED_WITH_DEPENDENCY_BLOCKERS"
        if "BLOCKED_MISSING_DEPENDENCIES" in parse_statuses
        else "VERIFIED_WITH_EXTRACTION_FAILURES"
        if "EXTRACTION_FAILED" in parse_statuses
        else "VERIFIED"
    )
    coverage = {
        "schema": "carina-sec-financial-normalization-coverage-1.0",
        "status": status, "filings": len(rows["filings"]),
        "parse_statuses": pd.Series(parse_statuses).value_counts().to_dict(),
        "facts": len(rows["facts"]), "contexts": len(rows["contexts"]),
        "dimensions": len(rows["dimensions"]), "presentation_nodes": len(rows["presentation_nodes"]),
        "parse_issues": len(rows["parse_issues"]),
        "network_requests": 0, "operational_promotion": False,
    }
    (output / "coverage.json").write_bytes(sec.encoded(coverage))
    inputs = {
        "stage2_manifest_sha256": sec.digest((stage2 / "manifest.json").read_bytes()),
        "stage2_schema": stage2_manifest.get("schema"),
        "taxonomy_manifest_sha256": (
            sec.digest((Path(taxonomy) / "manifest.json").read_bytes()) if taxonomy else ""
        ),
    }
    (output / "inputs.json").write_bytes(sec.encoded(inputs))
    manifest = {
        "schema": SCHEMA, "status": status, "created_at": normalized_at,
        "runtime": _runtime(), "code": _code_binding(), "inputs": inputs,
        "files": dataset.inventory(output),
    }
    (output / "manifest.json").write_bytes(sec.encoded(manifest))
    verify(output)
    return output


def verify(path: Path) -> dict:
    path = Path(path)
    manifest = _read_json(path / "manifest.json")
    if manifest.get("schema") != SCHEMA or manifest.get("status") not in {
        "VERIFIED", "VERIFIED_WITH_DEPENDENCY_BLOCKERS",
        "VERIFIED_WITH_EXTRACTION_FAILURES",
    }:
        raise NormalizationError("Unexpected financial normalization manifest")
    dataset.verify_files(path, manifest)
    if manifest.get("code") != _code_binding():
        raise NormalizationError("Normalization code binding mismatch")
    for name, columns in TABLE_COLUMNS.items():
        frame = pd.read_parquet(path / f"{name}.parquet")
        if list(frame.columns) != columns:
            raise NormalizationError(f"Unexpected normalized table schema: {name}")
    filings = pd.read_parquet(path / "filings.parquet")
    if filings["accession"].duplicated().any():
        raise NormalizationError("Duplicate normalized filing")
    facts = pd.read_parquet(path / "facts.parquet")
    if facts["fact_id"].duplicated().any():
        raise NormalizationError("Duplicate normalized fact identity")
    return {
        "status": manifest["status"],
        "manifest_sha256": sec.digest((path / "manifest.json").read_bytes()),
        "filings": len(filings), "facts": len(facts),
    }


def facts_as_of(path: Path, as_of: str) -> pd.DataFrame:
    timestamp = datetime.fromisoformat(as_of.replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        raise NormalizationError("As-of timestamp requires timezone")
    facts = pd.read_parquet(Path(path) / "facts.parquet")
    accepted = pd.to_datetime(facts["filing_accepted_at"], utc=True, errors="coerce")
    eligible = accepted.notna() & accepted.le(pd.Timestamp(timestamp))
    return facts.loc[eligible].sort_values(
        ["issuer_id", "accession", "fact_id"], kind="stable"
    ).reset_index(drop=True)


def facts_at_session_open(path: Path, session: str) -> tuple[pd.DataFrame, str]:
    """Facts available by the XNYS open; after-close filings wait until next open."""
    import exchange_calendars as xcals

    calendar = xcals.get_calendar("XNYS")
    try:
        label = calendar.date_to_session(session, direction="none")
    except Exception as exc:
        raise NormalizationError("As-of session must be an XNYS trading session") from exc
    cutoff = calendar.session_open(label).isoformat()
    return facts_as_of(path, cutoff), cutoff


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="carina sec-normalize", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("stage2", type=Path)
    build_parser.add_argument("output", type=Path)
    build_parser.add_argument("--taxonomy", type=Path)
    build_parser.add_argument("--normalized-at")
    verify_parser = sub.add_parser("verify")
    verify_parser.add_argument("path", type=Path)
    asof = sub.add_parser("as-of")
    asof.add_argument("path", type=Path)
    asof.add_argument("timestamp")
    session = sub.add_parser("as-of-session")
    session.add_argument("path", type=Path)
    session.add_argument("session")
    args = parser.parse_args(argv)
    if args.command == "build":
        result = verify(
            build(args.stage2, args.output, args.taxonomy, args.normalized_at)
        )
    elif args.command == "verify":
        result = verify(args.path)
    elif args.command == "as-of":
        frame = facts_as_of(args.path, args.timestamp)
        result = {"rows": len(frame), "as_of": args.timestamp}
    else:
        frame, cutoff = facts_at_session_open(args.path, args.session)
        result = {
            "rows": len(frame), "session": args.session,
            "availability_policy": "XNYS_SESSION_OPEN",
            "cutoff": cutoff,
        }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
