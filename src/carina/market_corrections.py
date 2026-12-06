"""Reviewed corrections of a single field in one vendor daily bar.

A provider sometimes returns a bar that cannot be true, such as a Low above the
Open. Strict validation rejects the whole history, so the listing cannot be
collected at all. A ``market_corrections`` entry in ``reviews.json`` names one
session and one intraday field (Open, High, Low or Volume), the exact value the
provider returns, the value to keep, where that value comes from (normally a
second source), and the evidence for it.

The correction is applied to the fetched frame before validation, and only while
the provider still returns exactly that value. If the provider has since changed
the field to the kept value, the correction is spent and ignored. Any other value
stops the capture, so a human looks again rather than the correction silently
covering a new vendor revision. Close and Adj Close are never corrected: returns
come from the provider or not at all.
"""

from __future__ import annotations

import math
from datetime import date

from carina import settings

FIELDS = ("Open", "High", "Low", "Volume")
REQUIRED = {
    "symbol",
    "session_date",
    "field",
    "vendor_value",
    "corrected_value",
    "source",
    "evidence_refs",
    "rationale",
}


def _number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _validated(entry: dict) -> dict:
    if set(entry) != REQUIRED:
        raise ValueError("Invalid market correction fields")
    day = entry["session_date"]
    if (
        not isinstance(entry["symbol"], str)
        or not entry["symbol"]
        or not isinstance(day, str)
        or date.fromisoformat(day).isoformat() != day
        or entry["field"] not in FIELDS
        or not _number(entry["vendor_value"])
        or not _number(entry["corrected_value"])
        or _same(entry["vendor_value"], entry["corrected_value"])
        or not isinstance(entry["source"], str)
        or not entry["source"].strip()
        or not isinstance(entry["rationale"], str)
        or not entry["rationale"].strip()
        or not isinstance(entry["evidence_refs"], list)
        or not entry["evidence_refs"]
        or any(not isinstance(r, str) or not r.strip() for r in entry["evidence_refs"])
    ):
        raise ValueError("Invalid market correction")
    return entry


def corrections_for(symbol: str) -> list[dict]:
    """The reviewed corrections for one listing, validated, oldest session first."""
    entries = [_validated(dict(e)) for e in settings.reviews("market_corrections")]
    keys = [(e["symbol"], e["session_date"], e["field"]) for e in entries]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate market correction")
    return sorted(
        (e for e in entries if e["symbol"] == symbol),
        key=lambda e: (e["session_date"], e["field"]),
    )


def _same(left: float, right: float) -> bool:
    # Vendor CSVs carry float32 noise (196.2100067138672 for 196.21).
    return math.isclose(float(left), float(right), rel_tol=1e-7, abs_tol=1e-9)


def apply(frame, symbol: str) -> list[dict]:
    """Correct ``frame`` in place; return what was done for the coverage record.

    ``frame`` needs a ``session_date`` column. Sessions outside the frame are
    skipped, since an appended window rarely reaches an old correction.
    """
    done = []
    for entry in corrections_for(symbol):
        rows = frame.index[frame["session_date"] == entry["session_date"]]
        if len(rows) == 0:
            continue
        if len(rows) != 1:
            raise ValueError("Market correction session is not unique: " + symbol)
        field, row = entry["field"], rows[0]
        value = float(frame.at[row, field])
        if _same(value, entry["vendor_value"]):
            frame.at[row, field] = entry["corrected_value"]
            status = "APPLIED"
        elif _same(value, entry["corrected_value"]):
            status = "PROVIDER_ALREADY_CORRECTED"
        else:
            raise ValueError(
                "MARKET_CORRECTION_STALE: "
                + f"{symbol} {entry['session_date']} {field} is now {value!r}, "
                + f"not the reviewed vendor value {entry['vendor_value']!r}"
            )
        done.append(
            dict(
                session_date=entry["session_date"],
                field=field,
                vendor_value=entry["vendor_value"],
                corrected_value=entry["corrected_value"],
                source=entry["source"],
                status=status,
            )
        )
    return done


def recorded(frame, symbol: str) -> list[dict]:
    """The corrections whose sessions a stored frame covers, for coverage reports."""
    sessions = set(frame["session_date"])
    return [
        dict(
            session_date=e["session_date"],
            field=e["field"],
            corrected_value=e["corrected_value"],
            source=e["source"],
        )
        for e in corrections_for(symbol)
        if e["session_date"] in sessions
    ]
