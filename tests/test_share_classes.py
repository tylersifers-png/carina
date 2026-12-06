import gzip
import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from carina import cli, common, settings, share_classes as sc

FIRST = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)
LATER = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
CONFIG = dict(symbols=["AAA", "BBB"], first_filed="2010-01-01", forms=["10-K", "10-Q"])


@pytest.fixture()
def decisions(tmp_path):
    folder = tmp_path / "decisions"
    folder.mkdir()
    rows = [
        dict(symbol="AAA", issuer_cik=11, name="A", sector="X", accounting_profile="operating_company", requested_start="2010-01-01"),
        dict(symbol="BBB", issuer_cik=22, predecessor_ciks=[33], name="B", sector="X", accounting_profile="operating_company", requested_start="2010-01-01"),
        dict(symbol="CCC", issuer_cik=44, name="C", sector="X", accounting_profile="operating_company", requested_start="2010-01-01"),
    ]
    (folder / "collection.json").write_text(json.dumps(dict(schema="carina-collection-1.0", companies=rows, benchmarks=[], share_classes=CONFIG)))
    settings.configure(decisions=folder)
    return folder


def instance(cik, facts, other=None):
    """An XBRL instance with cover-page facts: (context id, members, value)."""
    contexts, items = [], []
    for ref, members, value in facts:
        segment = "".join(f'<xbrldi:explicitMember dimension="{a}">{m}</xbrldi:explicitMember>' for a, m in members)
        identifier = other if ref.startswith("x") else f"{cik:010d}"
        contexts.append(f'<xbrli:context id="{ref}"><xbrli:entity><xbrli:identifier scheme="http://www.sec.gov/CIK">{identifier}</xbrli:identifier>'
                        f'{"<xbrli:segment>" + segment + "</xbrli:segment>" if segment else ""}</xbrli:entity>'
                        f'<xbrli:period><xbrli:instant>2026-10-20</xbrli:instant></xbrli:period></xbrli:context>')
        if value is None:
            items.append(f'<dei:EntityCommonStockSharesOutstanding contextRef="{ref}" unitRef="shares" xsi:nil="true"/>')
        else:
            items.append(f'<dei:EntityCommonStockSharesOutstanding contextRef="{ref}" unitRef="shares" decimals="INF" id="f-{ref}">{value}</dei:EntityCommonStockSharesOutstanding>')
    return ('<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:xbrldi="http://xbrl.org/2006/xbrldi" '
            'xmlns:dei="http://xbrl.sec.gov/dei/2026" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            + "".join(contexts) + "".join(items) + "</xbrli:xbrl>").encode()


def index_page(files):
    rows = "".join(f"<tr><td>{i}</td><td>{d}</td><td><a href=\"/Archives/x/{n}\">{n}</a></td><td>{t}</td><td>1</td></tr>" for i, (d, n, t) in enumerate(files, 1))
    return f'<html><body><table class="tableFile" summary="Data Files"><tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th><th>Size</th></tr>{rows}</table></body></html>'.encode()


def page(*filings):
    keys = ("accessionNumber", "form", "filingDate", "reportDate", "isXBRL")
    return {k: [f[i] for f in filings] for i, k in enumerate(keys)}


CLASS = "us-gaap:StatementClassOfStockAxis"


class Sec:
    """A fake EDGAR: submissions, filing indexes and XBRL instances, with recorded calls."""

    def __init__(self):
        self.calls, self.down = [], set()
        a1, a2, a3, a4, a5 = "0000000011-25-000001", "0000000011-26-000002", "0000000011-26-000003", "0000000011-26-000004", "0000000011-12-000005"
        b1, b2 = "0000000022-26-000001", "0000000033-11-000001"
        self.pages = {
            "CIK0000000011.json": dict(filings=dict(recent=page(
                (a2, "10-Q", "2026-11-05", "2026-09-30", 1), (a3, "10-Q", "2026-08-05", "2026-06-30", 1), (a4, "10-K", "2026-02-05", "2025-12-31", 1),
                ("0000000011-26-000009", "8-K", "2026-10-01", "", 0), (a1, "10-K", "2025-02-05", "2024-12-31", 1)),
                files=[dict(name="CIK0000000011-submissions-001.json", filingFrom="2011-01-01", filingTo="2015-12-31"),
                       dict(name="CIK0000000011-submissions-002.json", filingFrom="1996-01-01", filingTo="2009-12-31")])),
            "CIK0000000011-submissions-001.json": page((a5, "10-K", "2012-02-10", "2011-12-31", 1), ("0000000011-11-000001", "10-Q", "2011-05-01", "2011-03-31", 0)),
            "CIK0000000022.json": dict(filings=dict(recent=page((b1, "10-Q", "2026-11-01", "2026-09-30", 1)), files=[])),
            "CIK0000000033.json": dict(filings=dict(recent=page((b2, "10-K", "2011-03-01", "2010-12-31", 1)), files=[])),
        }
        ext = [("XBRL TAXONOMY EXTENSION SCHEMA DOCUMENT", "aaa.xsd", "EX-101.SCH"), ("EXTRACTED XBRL INSTANCE DOCUMENT", "aaa_htm.xml", "XML")]
        self.archive = {
            (11, a2): (index_page(ext), b"aaa_htm.xml", instance(11, [("c1", [(CLASS, "us-gaap:CommonClassAMember")], "1,000"), ("c2", [(CLASS, "aaa:ClassBMember")], "250"),
                                                                    ("c3", [(CLASS, "us-gaap:CommonClassCMember")], None), ("x1", [], "999")], other="0000000099")),
            (11, a3): (index_page(ext), b"aaa_htm.xml", instance(11, [("c1", [(CLASS, "us-gaap:CommonClassAMember")], "990")])),
            (11, a4): (index_page([("Schema", "aaa.xsd", "EX-101.SCH")]), None, None),
            (11, a1): (index_page(ext), b"aaa_htm.xml", b"<xbrl><unclosed></xbrl>"),
            (11, a5): (index_page([("Defn ref", "defnref.xml", "XML"), ("Instance", "aaa-20111231.xml", "EX-101.INS")]), b"aaa-20111231.xml",
                       instance(11, [("c0", [], "800")])),
            (22, b1): (index_page(ext), b"aaa_htm.xml", instance(22, [("c1", [], "500")])),
            (33, b2): (index_page([("Instance", "old.xml", "EX-101.INS")]), b"old.xml", instance(33, [("c1", [], "400")])),
        }

    def body(self, url):
        if url.startswith(sc.SUBMISSIONS):
            return json.dumps(self.pages[url[len(sc.SUBMISSIONS):]]).encode()
        cik, folder, name = url[len(sc.ARCHIVES):].split("/")
        for (c, accession), (index, instance_name, raw) in self.archive.items():
            if c == int(cik) and accession.replace("-", "") == folder:
                return index if name.endswith("-index.html") else raw if name.encode() == instance_name else None
        return None

    def __call__(self, url, agent, max_body):
        self.calls.append(url)
        raw = None if url in self.down else self.body(url)
        receipt = dict(requested_at=common.now(), retrieved_at=common.now(), http_status=200 if raw is not None else 503,
                       bytes=len(raw or b""), sha256=common.digest(raw or b""))
        return raw, [receipt]


def test_the_plan_reads_its_section_and_includes_predecessor_registrants(decisions):
    planned = sc.plan()
    assert planned["issuers"] == {"0000000011": ["AAA"], "0000000022": ["BBB"], "0000000033": ["BBB"]}
    content = json.loads((decisions / "collection.json").read_text())
    for bad in (dict(CONFIG, symbols=["ZZZ"]), dict(CONFIG, forms=["8-K"]), dict(CONFIG, extra=1)):
        with pytest.raises(ValueError):
            sc.plan(dict(content, share_classes=bad))


def test_cover_facts_keep_each_class_of_the_registrant_only():
    raw = instance(11, [("c1", [(CLASS, "us-gaap:CommonClassAMember")], "1,000"), ("c0", [], "7"),
                        ("c2", [(CLASS, "x:B"), ("dei:LegalEntityAxis", "x:Sub")], "3"), ("c3", [], None), ("x1", [], "9")], other="0000000099")
    facts = {f["context_id"]: f for f in sc.cover_facts(raw, 11)}
    assert set(facts) == {"c1", "c0", "c2"}
    assert (facts["c1"]["class_axis"], facts["c1"]["class_member"], facts["c1"]["value"]) == (CLASS, "us-gaap:CommonClassAMember", "1000")
    assert facts["c0"]["dimensions"] == "" and facts["c0"]["class_member"] == ""
    assert facts["c2"]["class_member"] == "" and facts["c2"]["dimensions"] == f"dei:LegalEntityAxis=x:Sub;{CLASS}=x:B"
    assert facts["c1"]["as_of"] == "2026-10-20" and facts["c1"]["decimals"] == "INF"
    with pytest.raises(ValueError):
        sc.cover_facts(b'<!DOCTYPE x [<!ENTITY e "y">]><x>&e;</x>', 11)


def test_the_instance_is_found_in_either_index_style():
    assert sc.instance_documents(index_page([("EXTRACTED XBRL INSTANCE DOCUMENT", "a_htm.xml", "XML"), ("x", "a.xsd", "EX-101.SCH")])) == ["a_htm.xml"]
    assert sc.instance_documents(index_page([("Defn", "defnref.xml", "XML"), ("Inst", "a-2011.xml", "EX-101.INS")])) == ["a-2011.xml"]
    assert sc.instance_documents(index_page([("x", "a.xsd", "EX-101.SCH")])) == []


def test_a_first_capture_reads_every_filing_and_keeps_receipts_not_bodies(tmp_path, decisions):
    sec = Sec()
    sec.down.add(sc.ARCHIVES + "22/000000002226000001/aaa_htm.xml")
    result = sc.capture(tmp_path, now=FIRST, fetcher=sec, sleep=lambda s: None)
    receipt = result["receipt"]
    assert receipt["failed"] == [dict(cik="0000000022", accession="0000000022-26-000001")]
    assert receipt["statuses"] == dict(CAPTURED=4, INVALID_INSTANCE=1, NO_INSTANCE=1)
    # the page of filings before first_filed is never fetched; the one after is
    assert not any("submissions-002" in c for c in sec.calls) and any("submissions-001" in c for c in sec.calls)
    facts, filings = sc.read(tmp_path)
    latest = facts[facts.accession.eq("0000000011-26-000002")].set_index("class_member").value.to_dict()
    assert latest == {"us-gaap:CommonClassAMember": "1000", "aaa:ClassBMember": "250"}
    assert facts[facts.cik.eq("0000000033")].value.tolist() == ["400"]
    assert facts[facts.accession.eq("0000000011-12-000005")].instance_url.str.endswith("aaa-20111231.xml").all()
    assert filings.set_index("accession").status["0000000011-26-000004"] == "NO_INSTANCE"
    log = [json.loads(line) for line in gzip.decompress((tmp_path / sc.STAGED / receipt["file"]).read_bytes()).splitlines()]
    assert len(log) == receipt["requests"] == len(sec.calls)
    assert all(set(entry) <= {"source_url", "requested_at", "retrieved_at", "http_status", "bytes", "sha256"} for entry in log)
    assert sc.verify(tmp_path)["rows"]["per_class_facts"] == 3


def test_a_later_capture_reads_recent_filings_only_and_retries_failures(tmp_path, decisions):
    sec = Sec()
    sec.down.add(sc.ARCHIVES + "22/000000002226000001/aaa_htm.xml")
    sc.capture(tmp_path, now=FIRST, fetcher=sec, sleep=lambda s: None)
    sec.down.clear()
    sec.calls.clear()
    receipt = sc.capture(tmp_path, now=LATER, fetcher=sec, sleep=lambda s: None)["receipt"]
    assert receipt["failed"] == [] and receipt["filings_added"] == 1 and receipt["facts_added"] == 1
    assert not any("submissions-0" in c for c in sec.calls)
    assert sum(c.startswith(sc.ARCHIVES) for c in sec.calls) == 2  # only the retried filing
    manifest = sc.verify(tmp_path)
    assert len(manifest["captures"]) == 2 and len(manifest["lineage"]) == 1
    assert manifest["statuses"] == dict(CAPTURED=5, INVALID_INSTANCE=1, NO_INSTANCE=1)


def test_verify_detects_a_changed_capture_or_table(tmp_path, decisions):
    sc.capture(tmp_path, now=FIRST, fetcher=Sec(), sleep=lambda s: None)
    staged = tmp_path / sc.STAGED
    facts = pd.read_parquet(staged / sc.FACTS)
    facts.loc[0, "value"] = "1"
    facts.to_parquet(staged / sc.FACTS, index=False)
    with pytest.raises(ValueError):
        sc.verify(tmp_path)


def test_the_command_runs_through_the_cli(tmp_path, decisions, capsys, monkeypatch):
    monkeypatch.setattr(sc, "capture", lambda root: dict(receipt=dict(capture_id="x", requests=0, filings_added=0, facts_added=0, statuses={}, failed=[])))
    assert cli.main(["--data", str(tmp_path), "share-classes", "capture"]) == 0
    assert json.loads(capsys.readouterr().out)["capture_id"] == "x"
