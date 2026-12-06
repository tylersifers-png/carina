"""SEC cover-page share counts by share class, from each periodic filing's XBRL instance.

SEC company facts keep only facts without dimensions. An issuer with more than one
class of common stock reports its cover-page count (``dei:EntityCommonStockSharesOutstanding``)
once per class, on the class-of-stock axis, so company facts hold no count for it at
all. This dataset keeps those facts as filed.

The dataset is ``staged/share-classes`` in the data directory. It holds:

- ``facts.parquet``: every cover-page share-count fact of the registrant in each
  captured filing, one row per fact, with its context date and dimensions. A fact
  without dimensions has empty ``dimensions``; a per-class fact names its axis and
  member in ``class_axis`` and ``class_member``. Values are kept as written, as
  decimal text. Carina does not add classes together or convert between them:
  classes can differ in economic rights, and how to combine them is the caller's
  decision;
- ``filings.parquet``: one row per periodic filing looked at, with the instance
  document used, its SHA-256, and the outcome (``CAPTURED``, ``NO_COVER_FACTS``,
  ``NO_INSTANCE``, ``AMBIGUOUS_INSTANCE`` or ``INVALID_INSTANCE``). A filing is
  looked at once; a filing whose download failed is left out and tried again on the
  next capture; and
- ``captures/<capture_id>.jsonl.gz``: one receipt per HTTP request (URL, status,
  times, size and SHA-256). Response bodies are not kept. SEC archive documents do
  not change after they are filed, so a fact can be checked by fetching its
  ``instance_url`` again and comparing ``instance_sha256``.

What to collect is the caller's decision: the ``share_classes`` section of
``collection.json`` lists the company ``symbols`` (each issuer's CIK and any
``predecessor_ciks`` come from its company row), the earliest filing date
(``first_filed``) and the ``forms``. The first capture of an issuer reads its whole
filing history from SEC submissions; later captures read only the recent list.

    carina share-classes capture   fetch new filings' cover-page share counts and promote
    carina share-classes verify    check the file hashes and the tables
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import gzip
import json
from pathlib import Path
import re
import shutil
import time
from typing import Callable

from lxml import etree, html
import pandas as pd

from carina import common, dataset, settings, store

SCHEMA = "carina-share-classes-1.0"
STAGED = "staged/share-classes"
FACTS = "facts.parquet"
FILINGS = "filings.parquet"
CAPTURES = "captures"
CONFIG = {"symbols", "first_filed", "forms"}
PERIODIC_FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A", "10-KT", "10-KT/A", "10-QT", "10-QT/A"}
SUBMISSIONS = "https://data.sec.gov/submissions/"
ARCHIVES = "https://www.sec.gov/Archives/edgar/data/"
CONCEPT = "EntityCommonStockSharesOutstanding"
DEI = "http://xbrl.sec.gov/dei/"
XBRLI = "http://www.xbrl.org/2003/instance"
XBRLDI = "http://xbrl.org/2006/xbrldi"
STATUSES = ("CAPTURED", "NO_COVER_FACTS", "NO_INSTANCE", "AMBIGUOUS_INSTANCE", "INVALID_INSTANCE")
MAX_BODY = 128 * 1024 * 1024
MIN_INTERVAL = 0.12  # SEC asks for at most ten requests a second
FACT_COLUMNS = ["cik", "accession", "form", "filed", "report_date", "as_of", "dimensions", "class_axis", "class_member",
                "value", "decimals", "context_id", "fact_id", "instance_url", "instance_sha256", "capture_id"]
FILING_COLUMNS = ["cik", "accession", "form", "filed", "report_date", "index_url", "instance_url", "instance_sha256",
                  "status", "facts", "capture_id"]
NUMBER = re.compile(r"[+-]?\d+(?:\.\d+)?")
ACCESSION = re.compile(r"\d{10}-\d{2}-\d{6}")

Fetcher = Callable[..., tuple[bytes | None, list[dict]]]


# --- Plan ---------------------------------------------------------------------------


def plan(collection: dict | None = None) -> dict:
    """The configuration and the issuers to collect, from ``collection.json``."""
    from carina import registry

    content = settings.collection() if collection is None else collection
    config = content.get("share_classes")
    if not isinstance(config, dict) or set(config) != CONFIG:
        raise ValueError("collection.json needs a share_classes section with exactly: " + ", ".join(sorted(CONFIG)))
    date.fromisoformat(config["first_filed"])
    forms = config["forms"]
    if not forms or len(set(forms)) != len(forms) or not set(forms) <= PERIODIC_FORMS:
        raise ValueError("share_classes.forms must be unique periodic report forms: " + ", ".join(sorted(PERIODIC_FORMS)))
    symbols = config["symbols"]
    if not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("share_classes.symbols must be nonempty and unique")
    rows = {row["symbol"]: row for row in content.get("companies", [])}
    issuers: dict[int, list[str]] = {}
    for symbol in symbols:
        if symbol not in rows:
            raise ValueError(f"share_classes symbol {symbol!r} is not a company in collection.json")
        ciks = [int(rows[symbol]["issuer_cik"]), *registry._predecessor_ciks(rows[symbol])]
        for cik in ciks:
            issuers.setdefault(int(cik), []).append(symbol)
    return dict(config=dict(config), issuers={f"{cik:010d}": sorted(s) for cik, s in sorted(issuers.items())})


# --- HTTP ---------------------------------------------------------------------------


class Session:
    """SEC requests at a polite rate, with one receipt per attempt."""

    def __init__(self, fetcher: Fetcher, agent: str, sleep=time.sleep, clock=time.monotonic):
        self.fetcher, self.agent, self.sleep, self.clock = fetcher, agent, sleep, clock
        self.log: list[dict] = []
        self.last = None

    def get(self, url: str) -> bytes | None:
        if self.last is not None:
            wait = MIN_INTERVAL - (self.clock() - self.last)
            if wait > 0:
                self.sleep(wait)
        self.last = self.clock()
        raw, attempts = self.fetcher(url, self.agent, max_body=MAX_BODY)
        for attempt in attempts:
            self.log.append(dict(attempt, source_url=url))
        return raw


# --- Parsing ------------------------------------------------------------------------


def periodic_filings(pages: list[dict], config: dict) -> list[dict]:
    """Periodic XBRL filings on or after ``first_filed`` from SEC submissions pages."""
    keys = ("accessionNumber", "form", "filingDate", "reportDate", "isXBRL")
    found = {}
    for page in pages:
        if not all(isinstance(page.get(k), list) for k in keys) or len({len(page[k]) for k in keys}) != 1:
            raise ValueError("Unexpected SEC submissions layout")
        for accession, form, filed, report, xbrl in zip(*(page[k] for k in keys)):
            if form in config["forms"] and filed >= config["first_filed"] and xbrl:
                if not ACCESSION.fullmatch(accession):
                    raise ValueError("Invalid accession in SEC submissions")
                found[accession] = dict(accession=accession, form=form, filed=filed, report_date=report or "")
    return sorted(found.values(), key=lambda r: (r["filed"], r["accession"]))


def instance_documents(raw: bytes) -> list[str]:
    """The XBRL instance named in a filing index page's data-file table."""
    page = html.fromstring(raw)
    names = []
    for row in page.xpath('//table[@class="tableFile"]//tr[td]'):
        cells = row.xpath("./td")
        if len(cells) < 4:
            continue
        description, kind = cells[1].text_content().strip().upper(), cells[3].text_content().strip().upper()
        links = cells[2].xpath(".//a/@href")
        if links and (kind == "EX-101.INS" or "EXTRACTED XBRL INSTANCE" in description):
            names.append(links[0].rsplit("/", 1)[-1])
    return sorted(set(names))


def cover_facts(raw: bytes, cik: int) -> list[dict]:
    """The registrant's cover-page share-count facts in an XBRL instance."""
    parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False, huge_tree=True)
    root = etree.fromstring(raw, parser)
    if root.getroottree().docinfo.doctype:
        raise ValueError("Document types are not allowed in an XBRL instance")
    contexts = {}
    for node in root.iter(f"{{{XBRLI}}}context"):
        identifier = node.findtext(f".//{{{XBRLI}}}identifier") or ""
        when = node.findtext(f".//{{{XBRLI}}}instant") or node.findtext(f".//{{{XBRLI}}}endDate") or ""
        dimensions = [(m.get("dimension", ""), (m.text or "").strip()) for m in node.iter(f"{{{XBRLDI}}}explicitMember")]
        dimensions += [(m.get("dimension", ""), "(typed)") for m in node.iter(f"{{{XBRLDI}}}typedMember")]
        contexts[node.get("id")] = (identifier.strip(), when.strip(), sorted(dimensions))
    facts = []
    for node in root.iter():
        if not isinstance(node.tag, str):
            continue
        name = etree.QName(node)
        if name.localname != CONCEPT or not (name.namespace or "").startswith(DEI):
            continue
        if node.get("{http://www.w3.org/2001/XMLSchema-instance}nil") in {"true", "1"}:
            continue
        context = contexts.get(node.get("contextRef"))
        if context is None:
            raise ValueError("Cover-page fact refers to a missing context")
        identifier, when, dimensions = context
        if not identifier.isdigit() or int(identifier) != cik:
            continue
        value = re.sub(r"[\s,]", "", node.text or "")
        if not NUMBER.fullmatch(value):
            raise ValueError("Cover-page share count is not a number")
        date.fromisoformat(when)
        single = dimensions[0] if len(dimensions) == 1 else ("", "")
        facts.append(dict(as_of=when, dimensions=";".join(f"{a}={m}" for a, m in dimensions), class_axis=single[0],
                          class_member=single[1], value=value, decimals=node.get("decimals", ""),
                          context_id=node.get("contextRef", ""), fact_id=node.get("id", "")))
    return facts


# --- Capture ------------------------------------------------------------------------


def empty(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="int64" if c == "facts" else "string") for c in columns})


def read(root=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    staged = Path(root or settings.data()) / STAGED
    if not (staged / dataset.MANIFEST).exists():
        return empty(FACT_COLUMNS), empty(FILING_COLUMNS)
    verify_folder(staged)
    return pd.read_parquet(staged / FACTS), pd.read_parquet(staged / FILINGS)


def _submission_pages(session: Session, cik: str, first_filed: str, full: bool) -> list[dict] | None:
    raw = session.get(f"{SUBMISSIONS}CIK{cik}.json")
    if raw is None:
        return None
    main = json.loads(raw)
    pages = [main["filings"]["recent"]]
    if full:
        for older in main["filings"].get("files", []):
            if older.get("filingTo", "9999") < first_filed:
                continue
            raw = session.get(SUBMISSIONS + older["name"])
            if raw is None:
                return None
            pages.append(json.loads(raw))
    return pages


def _filing(session: Session, cik: str, filing: dict, capture_id: str) -> tuple[dict, list[dict]] | None:
    folder = f"{ARCHIVES}{int(cik)}/{filing['accession'].replace('-', '')}/"
    index_url = f"{folder}{filing['accession']}-index.html"
    row = dict(cik=cik, **filing, index_url=index_url, instance_url="", instance_sha256="", facts=0, capture_id=capture_id)
    raw = session.get(index_url)
    if raw is None:
        return None
    names = instance_documents(raw)
    if len(names) != 1:
        return dict(row, status="NO_INSTANCE" if not names else "AMBIGUOUS_INSTANCE"), []
    row["instance_url"] = folder + names[0]
    raw = session.get(row["instance_url"])
    if raw is None:
        return None
    row["instance_sha256"] = common.digest(raw)
    try:
        facts = cover_facts(raw, int(cik))
    except (etree.XMLSyntaxError, ValueError):
        return dict(row, status="INVALID_INSTANCE"), []
    base = {k: row[k] for k in ("cik", "accession", "form", "filed", "report_date", "instance_url", "instance_sha256", "capture_id")}
    return dict(row, status="CAPTURED" if facts else "NO_COVER_FACTS", facts=len(facts)), [dict(base, **f) for f in facts]


def capture(root=None, *, now: datetime | None = None, fetcher: Fetcher | None = None, sleep=time.sleep) -> dict:
    """Fetch the cover-page share counts of filings not yet looked at, and promote."""
    root = Path(root or settings.data()).resolve()
    now = now or datetime.now(timezone.utc)
    planned = plan()
    config, issuers = planned["config"], planned["issuers"]
    capture_id = "share-classes-" + now.strftime("%Y%m%dT%H%M%SZ")
    staged = root / STAGED
    dataset.recover(staged)
    facts, filings = read(root)
    agent = store.sec_user_agent(require_contact=fetcher is None)
    session = Session(fetcher or common.fetch, agent, sleep)
    seen = set(filings.accession)
    known = set(filings.cik)
    new_filings, new_facts, failed = [], [], []
    for cik in issuers:
        pages = _submission_pages(session, cik, config["first_filed"], full=cik not in known)
        if pages is None:
            failed.append(dict(cik=cik, accession=""))
            continue
        for filing in periodic_filings(pages, config):
            if filing["accession"] in seen:
                continue
            result = _filing(session, cik, filing, capture_id)
            if result is None:
                failed.append(dict(cik=cik, accession=filing["accession"]))
                continue
            seen.add(filing["accession"])
            new_filings.append(result[0])
            new_facts += result[1]
    if new_filings:
        filings = pd.concat([filings, pd.DataFrame(new_filings, columns=FILING_COLUMNS)], ignore_index=True)
    if new_facts:
        facts = pd.concat([facts, pd.DataFrame(new_facts, columns=FACT_COLUMNS)], ignore_index=True)
    raw = b"".join(common.encoded(entry) for entry in session.log)
    packed = gzip.compress(raw, mtime=0)
    statuses = pd.Series([f["status"] for f in new_filings], dtype="string").value_counts().sort_index().to_dict()
    receipt = dict(capture_id=capture_id, requested_at=session.log[0].get("requested_at", common.now()) if session.log else common.now(),
                   requests=len(session.log), file=f"{CAPTURES}/{capture_id}.jsonl.gz", sha256=common.digest(packed),
                   payload_sha256=common.digest(raw), filings_added=len(new_filings), facts_added=len(new_facts),
                   statuses={k: int(v) for k, v in statuses.items()}, failed=failed)
    manifest = write(root, facts, filings, capture=(capture_id, packed, receipt), config=config, issuers=issuers)
    return dict(manifest=manifest, receipt=receipt)


# --- Staging ------------------------------------------------------------------------


def check(facts: pd.DataFrame, filings: pd.DataFrame) -> None:
    if list(facts.columns) != FACT_COLUMNS or list(filings.columns) != FILING_COLUMNS:
        raise ValueError("Share-class tables have unexpected columns")
    if filings.accession.duplicated().any():
        raise ValueError("A filing appears twice in the share-class filings")
    if not set(filings.status) <= set(STATUSES):
        raise ValueError("Unknown share-class filing status")
    captured = filings.set_index("accession")
    counts = facts.groupby("accession").size()
    if not set(counts.index) <= set(captured.index[captured.status.eq("CAPTURED")]):
        raise ValueError("Share-class facts belong to a filing that is not captured")
    expected = captured.facts[captured.status.eq("CAPTURED")]
    if not counts.reindex(expected.index, fill_value=0).astype(int).equals(expected.astype(int)):
        raise ValueError("Share-class fact counts do not match their filings")
    if not facts.value.map(lambda v: bool(NUMBER.fullmatch(str(v)))).all():
        raise ValueError("A share-class value is not a number")


def write(root, facts, filings, *, capture, config, issuers) -> dict:
    """Write a candidate beside the staged dataset (keeping earlier captures), then swap it in."""
    root = Path(root)
    staged = root / STAGED
    facts = facts.reset_index(drop=True)[FACT_COLUMNS].astype({c: "string" for c in FACT_COLUMNS})
    filings = filings.reset_index(drop=True)[FILING_COLUMNS].astype({c: "string" for c in FILING_COLUMNS if c != "facts"})
    filings["facts"] = filings["facts"].astype("int64")
    check(facts, filings)
    lineage, base, captures = [], None, {}
    new = staged.with_name(staged.name + ".new")
    if new.exists():
        shutil.rmtree(new)
    if (staged / dataset.MANIFEST).exists():
        raw = (staged / dataset.MANIFEST).read_bytes()
        previous = json.loads(raw)
        dataset.verify_files(staged, previous)
        base, lineage, captures = common.digest(raw), [*previous.get("lineage", []), common.digest(raw)], dict(previous["captures"])
        shutil.copytree(staged / CAPTURES, new / CAPTURES)
    capture_id, packed, receipt = capture
    (new / CAPTURES).mkdir(parents=True, exist_ok=True)
    (new / receipt["file"]).write_bytes(packed)
    captures[capture_id] = receipt
    order = ["cik", "filed", "accession"]
    dataset.write_parquet(new / FACTS, facts.sort_values([*order, "dimensions", "context_id", "fact_id"], kind="stable").reset_index(drop=True))
    dataset.write_parquet(new / FILINGS, filings.sort_values(order, kind="stable").reset_index(drop=True))
    manifest = dict(
        schema=SCHEMA,
        status="VERIFIED",
        source="sec-edgar",
        built_at=common.now(),
        code_commit=common.code_version(),
        base_manifest_sha256=base,
        lineage=lineage,
        config=config,
        issuers=issuers,
        rows=dict(facts=len(facts), filings=len(filings), per_class_facts=int(facts.class_member.ne("").sum())),
        statuses={k: int(v) for k, v in filings.status.value_counts().sort_index().items()},
        latest_filed=str(filings.filed.max()) if len(filings) else None,
        captures=captures,
        files=dataset.inventory(new),
    )
    (new / dataset.MANIFEST).write_bytes(common.encoded(manifest))
    verify_folder(new)
    dataset.swap_in(new, staged)
    return manifest


def verify_folder(folder: Path) -> dict:
    manifest = json.loads((Path(folder) / dataset.MANIFEST).read_bytes())
    if manifest.get("schema") != SCHEMA or manifest.get("status") != "VERIFIED":
        raise ValueError("Not a share-class manifest")
    dataset.verify_files(folder, manifest)
    files = {f"{CAPTURES}/{p.name}" for p in (Path(folder) / CAPTURES).iterdir()}
    if files != {r["file"] for r in manifest["captures"].values()}:
        raise ValueError("Share-class capture files do not match the manifest")
    for receipt in manifest["captures"].values():
        packed = (Path(folder) / receipt["file"]).read_bytes()
        if common.digest(packed) != receipt["sha256"] or common.digest(gzip.decompress(packed)) != receipt["payload_sha256"]:
            raise ValueError("Share-class capture hash mismatch: " + receipt["file"])
    check(pd.read_parquet(Path(folder) / FACTS), pd.read_parquet(Path(folder) / FILINGS))
    return manifest


def verify(root=None) -> dict:
    root = Path(root or settings.data()).resolve()
    return verify_folder(root / STAGED)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="carina share-classes", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("capture", help="fetch new filings' cover-page share counts and promote")
    sub.add_parser("verify", help="check the file hashes and the tables")
    args = parser.parse_args(argv)
    root = settings.data().resolve()
    if args.action == "verify":
        manifest = verify(root)
        print(json.dumps(dict(verified=True, rows=manifest["rows"], statuses=manifest["statuses"], captures=len(manifest["captures"])), sort_keys=True))
        return 0
    result = capture(root)
    receipt = result["receipt"]
    print(json.dumps({k: receipt[k] for k in ("capture_id", "requests", "filings_added", "facts_added", "statuses", "failed")}, sort_keys=True))
    return 0 if not receipt["failed"] else 2
