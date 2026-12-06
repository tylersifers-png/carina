import io
import json
import shutil

import pandas as pd
import pytest

from carina import common as sec
from carina import market_corrections, settings, store
from carina.registry import company
from tests.conftest import DECISIONS
from tests.test_store import fake_market


def _bad_bar(low):
    """AAPL's first fake session with the given Low (its Open is 10.0)."""
    raw, receipt = fake_market("AAPL", company("AAPL")["requested_start"], None)
    frame = pd.read_csv(io.BytesIO(raw))
    frame.loc[0, "Low"] = low
    raw = frame.to_csv(index=False).encode()
    receipt["sha256"] = sec.digest(raw)
    return raw, receipt, frame.Date.iloc[0][:10]


def _reviews(tmp_path, corrections):
    decisions = tmp_path / "decisions"
    shutil.copytree(DECISIONS, decisions)
    reviews = json.loads((decisions / "reviews.json").read_text())
    reviews["market_corrections"] = corrections
    (decisions / "reviews.json").write_text(json.dumps(reviews))
    settings.configure(decisions=decisions)


def _entry(day, **change):
    entry = dict(
        symbol="AAPL",
        session_date=day,
        field="Low",
        vendor_value=10.2100067138672,
        corrected_value=9.48,
        source="second provider consolidated bar",
        evidence_refs=["https://example.test/bars/AAPL?date=" + day],
        rationale="The provider's Low is above its own Open; the second source agrees on every other field.",
    )
    entry.update(change)
    return entry


def test_impossible_bar_is_rejected_without_a_correction():
    raw, receipt, _ = _bad_bar(10.2100067138672)
    with pytest.raises(ValueError, match="price failure"):
        store.validate_market(raw, receipt)


def test_reviewed_correction_replaces_only_that_field(tmp_path):
    raw, receipt, day = _bad_bar(10.2100067138672)
    _reviews(tmp_path, [_entry(day)])
    frame, coverage = store.validate_market(raw, receipt)
    row = frame.loc[frame.session_date == day].iloc[0]
    assert row.Low == 9.48 and row.Open == 10.0 and row.Close == 11.0
    assert coverage["corrected_fields"] == [
        dict(
            session_date=day,
            field="Low",
            vendor_value=10.2100067138672,
            corrected_value=9.48,
            source="second provider consolidated bar",
            status="APPLIED",
        )
    ]


def test_correction_is_spent_once_the_provider_fixes_the_value(tmp_path):
    raw, receipt, day = _bad_bar(9.48)
    _reviews(tmp_path, [_entry(day)])
    _, coverage = store.validate_market(raw, receipt)
    assert coverage["corrected_fields"][0]["status"] == "PROVIDER_ALREADY_CORRECTED"


def test_a_new_provider_value_stops_the_capture(tmp_path):
    raw, receipt, day = _bad_bar(10.3)
    _reviews(tmp_path, [_entry(day)])
    with pytest.raises(ValueError, match="MARKET_CORRECTION_STALE"):
        store.validate_market(raw, receipt)


@pytest.mark.parametrize(
    "change",
    [
        dict(field="Close"),
        dict(field="Adj Close"),
        dict(evidence_refs=[]),
        dict(source=" "),
        dict(corrected_value=10.2100067138672),
        dict(vendor_value=-1),
        dict(session_date="2021-5-5"),
    ],
)
def test_invalid_corrections_are_refused(tmp_path, change):
    _reviews(tmp_path, [_entry("2021-05-05", **change)])
    with pytest.raises(ValueError):
        market_corrections.corrections_for("AAPL")


def test_duplicate_corrections_are_refused(tmp_path):
    _reviews(tmp_path, [_entry("2021-05-05"), _entry("2021-05-05", corrected_value=9.5)])
    with pytest.raises(ValueError, match="Duplicate"):
        market_corrections.corrections_for("AAPL")
