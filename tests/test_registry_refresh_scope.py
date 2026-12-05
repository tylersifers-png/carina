import pytest

from carina import registry


def row(symbol, active=None):
    value = {
        "symbol": symbol,
        "issuer_cik": 1,
        "name": symbol,
        "sector": "Industrials",
        "accounting_profile": "operating_company",
        "requested_start": "2020-01-02",
    }
    if active is not None:
        value["market_refresh_active"] = active
    return value


def test_refresh_symbols_default_active_and_respect_membership_projection():
    collection = {"companies": [row("OLD", False), row("CURRENT", True), row("LEGACY")]}
    assert registry.refresh_symbols(collection) == ["CURRENT", "LEGACY"]


def test_refresh_scope_requires_boolean():
    with pytest.raises(ValueError, match="must be boolean"):
        registry.refresh_symbols({"companies": [row("BAD", "false")]})
