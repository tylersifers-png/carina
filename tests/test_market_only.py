"""An extra share class is collected for market data under its issuer's SEC data."""

from copy import deepcopy
import json

import pandas as pd
import pytest

from carina import common as sec
from carina import quality, registry, store, updates as update
from tests.registry_fixture import INITIAL_ROWS
from tests.test_store import built, fake_market  # noqa: F401  (fixture)
from tests.test_updates import capture, state  # noqa: F401  (fixture)

LISTING = dict(
    INITIAL_ROWS[0],
    symbol="AAPLC",
    security_id="yahoo:AAPLC",
    name="Apple (Class C)",
    market_only=True,
)


def _with_listing(**change):
    rows = deepcopy(INITIAL_ROWS) + [dict(LISTING, **change)]
    registry.COMPANIES.use(rows)


def test_market_only_rows_need_one_full_row_for_their_issuer():
    _with_listing()
    assert registry.market_only("AAPLC") and not registry.market_only("AAPL")
    assert registry.financial_symbols(["AAPL", "AAPLC", "MSFT"]) == ["AAPL", "MSFT"]
    for change in (dict(issuer_cik=42), dict(market_only="yes"), dict(predecessor_ciks=[7])):
        with pytest.raises(ValueError):
            _with_listing(**change)


def test_a_new_listing_gets_market_data_and_no_sec_capture(state):  # noqa: F811
    _with_listing()
    req = update.request(["AAPLC"])
    tasks = update.operations(update.snapshot(state, req))
    assert tasks["sec_companies"] == []
    assert tasks["market"]["AAPLC"]["mode"] == "full"


def test_listing_is_added_beside_its_issuer_without_touching_financials(state):  # noqa: F811
    current = state / store.STAGED
    before = {
        name: pd.read_parquet(current / (name + ".parquet"))
        for name in ("fundamentals", "financial_latest", "filings", "field_applicability")
    }
    _with_listing()
    bundle, _ = capture(state, update.request(["AAPLC"]))
    output = store.build(state, bundle, fake_market)
    companies = pd.read_parquet(output / "companies.parquet")
    pair = companies.loc[companies.symbol.isin(["AAPL", "AAPLC"])]
    assert pair.issuer_id.nunique() == 1 and len(pair) == 2
    securities = pd.read_parquet(output / "securities.parquet").set_index("symbol")
    assert securities.at["AAPLC", "issuer_id"] == securities.at["AAPL", "issuer_id"]
    assert "AAPLC" in set(pd.read_parquet(output / "daily_bars.parquet").symbol)
    for name, frame in before.items():
        pd.testing.assert_frame_equal(
            pd.read_parquet(output / (name + ".parquet")).reset_index(drop=True),
            frame.reset_index(drop=True),
        )
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert "AAPLC" in manifest["companies"]
    store.verify_local(output, manifest)
    assert quality.assess(output)["status"] in {"CLEAN", "FLAGGED"}


def test_a_listing_cannot_stand_for_an_issuer_held_nowhere(state):  # noqa: F811
    _with_listing()
    bundle, _ = capture(state, update.request(["AAPLC"]))
    output = store.build(state, bundle, fake_market)
    manifest = json.loads((output / "manifest.json").read_bytes())
    companies = pd.read_parquet(output / "companies.parquet")
    companies.loc[companies.symbol == "AAPLC", "issuer_id"] = "sec:0000000042"
    companies.to_parquet(output / "companies.parquet", index=False)
    raw = (output / "companies.parquet").read_bytes()
    manifest["files"]["companies.parquet"] = dict(sha256=sec.digest(raw), bytes=len(raw))
    with pytest.raises(ValueError, match="primary keys"):
        store.verify_local(output, manifest)
