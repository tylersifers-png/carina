"""A company reorganized into a new registrant keeps its earlier SEC history."""

from copy import deepcopy

import pandas as pd
import pytest

from carina import common as sec
from carina import registry, store, updates as update
from tests.registry_fixture import INITIAL_ROWS
from tests.test_store import built, envelope, fake_market  # noqa: F401  (fixture)
from tests.test_updates import capture, state  # noqa: F401  (fixture)

NEW_CIK = 9999999
OLD_CIK = 320193


def _reorganized(**change):
    rows = deepcopy(INITIAL_ROWS)
    for row in rows:
        if row["symbol"] == "AAPL":
            row.update(issuer_cik=NEW_CIK, predecessor_ciks=[OLD_CIK], **change)
    registry.COMPANIES.use(rows)


def _block(cik, accession, value, digest):
    """One registrant's projected capture, shaped like ``envelope``'s."""
    facts = dict(
        cik=cik,
        facts={
            "us-gaap": {
                "Assets": {
                    "units": {
                        "USD": [
                            dict(
                                val=value,
                                end="2025-12-31" if cik == NEW_CIK else "2024-12-31",
                                filed="2026-02-13" if cik == NEW_CIK else "2025-02-13",
                                accn=accession,
                                form="10-K",
                            )
                        ]
                    }
                }
            }
        },
    )
    receipts = {
        key: dict(
            source_url=f"https://data.sec.gov/{endpoint}/CIK{cik:010d}.json",
            http_status=200,
            requested_at=sec.now(),
            retrieved_at=sec.now(),
            sha256=digest,
            bytes=100,
        )
        for key, endpoint in (
            ("facts", "api/xbrl/companyfacts"),
            ("submissions", "submissions"),
        )
    }
    filings = [
        dict(
            accessionNumber=accession,
            form="10-K",
            filingDate=facts["facts"]["us-gaap"]["Assets"]["units"]["USD"][0]["filed"],
            reportDate="",
            acceptanceDateTime="",
            primaryDocument="",
        )
    ]
    return dict(
        facts=facts,
        projection_sha256=sec.digest(sec.encoded(facts)),
        filings=filings,
        receipts=receipts,
        issuer_metadata=dict(cik=cik, name="Apple", tickers=[] if cik == OLD_CIK else ["AAPL"]),
    )


def _item():
    item = _block(NEW_CIK, "0009999999-26-000001", 2000, "a" * 64)
    item["predecessors"] = {
        f"{OLD_CIK:010d}": _block(OLD_CIK, "0000320193-25-000001", 1500, "b" * 64)
    }
    return item


def test_predecessor_ciks_are_validated():
    _reorganized()
    assert registry.predecessor_ciks("AAPL") == [OLD_CIK]
    assert registry.predecessor_ciks("MSFT") == []
    for bad in ([NEW_CIK], [OLD_CIK, OLD_CIK], ["320193"], 5, [0]):
        rows = deepcopy(INITIAL_ROWS)
        rows[0].update(issuer_cik=NEW_CIK, predecessor_ciks=bad)
        with pytest.raises(ValueError, match="predecessor_ciks"):
            registry.COMPANIES.use(rows)


def test_collect_fetches_each_predecessor_by_its_own_cik(tmp_path, monkeypatch):
    _reorganized()
    item = _item()
    fetched = []

    def fake_fetch(symbol, key, *, user_agent=None, attempt_audit=None, cik=None):
        block = item if cik is None else item["predecessors"][f"{cik:010d}"]
        fetched.append((key, cik))
        source = (
            dict(block["facts"])
            if key == "facts"
            else dict(
                block["issuer_metadata"],
                filings=dict(recent={k: [r[k] for r in block["filings"]] for k in block["filings"][0]}),
            )
        )
        return source, block["receipts"][key], b"{}"

    monkeypatch.setattr(store, "fetch_sec_json", fake_fetch)
    monkeypatch.setattr(store.time, "sleep", lambda s: None)
    monkeypatch.setattr(store.norm, "filing_rows", lambda recent: [
        dict(zip(recent, values)) for values in zip(*recent.values())
    ])
    captured = store.collect_company(tmp_path, "AAPL", user_agent="test")
    assert sorted(fetched, key=str) == sorted(
        [("facts", None), ("submissions", None), ("facts", OLD_CIK), ("submissions", OLD_CIK)],
        key=str,
    )
    assert list(captured["predecessors"]) == [f"{OLD_CIK:010d}"]
    assert (tmp_path / f"AAPL_CIK{OLD_CIK:010d}_facts.json").exists()
    store.validate(dict(schema=store.SCHEMA, collected_at=sec.now(), companies={"AAPL": captured}))


def test_unconfigured_predecessor_capture_is_refused():
    _reorganized()
    item = _item()
    item["predecessors"]["0000000042"] = item["predecessors"].pop(f"{OLD_CIK:010d}")
    with pytest.raises(ValueError, match="predecessor"):
        store.validate(dict(schema=store.SCHEMA, collected_at=sec.now(), companies={"AAPL": item}))


def test_predecessor_facts_keep_their_own_source_and_take_the_new_issuer():
    _reorganized()
    canonical, _ = update.normalize_company("AAPL", deepcopy(_item()))
    assert {r["source_sha256"] for r in canonical} == {"a" * 64, "b" * 64}
    assert {r["issuer_id"] for r in canonical} == {f"sec:{NEW_CIK:010d}"}
    assert len(store.all_filings(_item())) == 2


def test_issuer_change_needs_an_explicit_full_refresh(state):  # noqa: F811
    _reorganized()
    req = update.request(["AAPL"], False, True)
    bundle, _ = capture(state, req, items={"AAPL": _item()})
    with pytest.raises(ValueError, match="ISSUER_CHANGED_REQUIRES_FULL_REFRESH"):
        store.build(state, bundle, fake_market)


def test_full_refresh_moves_the_company_to_its_new_registrant(state):  # noqa: F811
    _reorganized()
    req = update.request(["AAPL"], False, False, True)
    bundle, _ = capture(state, req, items={"AAPL": _item()})
    output = store.build(state, bundle, fake_market)
    new_issuer = f"sec:{NEW_CIK:010d}"
    tables = {
        name: pd.read_parquet(output / (name + ".parquet"))
        for name in ("companies", "securities", "fundamentals", "filings", "daily_bars")
    }
    for name, frame in tables.items():
        assert set(frame.loc[frame.symbol == "AAPL", "issuer_id"]) == {new_issuer}, name
    aapl = tables["fundamentals"].loc[tables["fundamentals"].symbol == "AAPL"]
    assert set(aapl.source_sha256) == {"a" * 64, "b" * 64}
    assert len(tables["filings"].loc[tables["filings"].symbol == "AAPL"]) == 2
    assert tables["companies"].issuer_id.is_unique
