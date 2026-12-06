"""Company identity, accounting rules, and benchmarks.

Listing identifiers are vendor-scoped, not point-in-time IDs. Which companies and
benchmarks to collect is a decision, read from the caller's ``collection.json``
rather than kept in code."""

from copy import deepcopy
from carina import settings
from carina.profiles import metrics_for as pilot_metrics
from carina.fundamentals import METRICS

from collections.abc import Mapping

IDENTITY_FIELDS = (
    "issuer_id",
    "issuer_cik",
    "security_id",
    "name",
    "sector",
    "accounting_profile",
    "requested_start",
    "identity_status",
)
COMPANY_FIELDS = ("symbol", "issuer_cik", "name", "sector", "accounting_profile", "requested_start")
IDENTITY_STATUS = "VENDOR_LISTING_CONTINUITY_NOT_CERTIFIED"


def identity(row):
    """A company's full identity from its ``collection.json`` entry."""
    missing = set(COMPANY_FIELDS) - set(row)
    if missing:
        raise ValueError(f"Company {row.get('symbol')!r} is missing {sorted(missing)}")
    cik = int(row["issuer_cik"])
    return dict(
        symbol=row["symbol"],
        issuer_id=f"sec:{cik:010d}",
        issuer_cik=cik,
        security_id="yahoo:" + row["symbol"],
        name=row["name"],
        sector=row["sector"],
        accounting_profile=row["accounting_profile"],
        requested_start=row["requested_start"],
        identity_status=IDENTITY_STATUS,
    )


def market_refresh_active(row):
    """Whether a caller currently authorizes extending this market series."""
    value = row.get("market_refresh_active", True)
    if type(value) is not bool:
        raise ValueError(
            f"Company {row.get('symbol')!r} market_refresh_active must be boolean"
        )
    return value


class _Lazy(Mapping):
    """A mapping read from ``collection.json`` on first use.

    Tests install a fixed set with ``use`` and clear it with ``reset``.
    """

    def __init__(self, build):
        self._build = build
        self._rows = None

    def _load(self):
        if self._rows is None:
            self._rows = self._build(settings.collection())
        return self._rows

    def use(self, rows):
        self._rows = self._build(None, rows)

    def reset(self):
        self._rows = None

    def __getitem__(self, key):
        return self._load()[key]

    def __iter__(self):
        return iter(self._load())

    def __len__(self):
        return len(self._load())


def _unique(rows, what):
    symbols = [r["symbol"] for r in rows]
    if len(symbols) != len(set(symbols)):
        raise ValueError(f"Duplicate {what} in collection.json")
    return rows


def _rows(collection, rows):
    rows = collection["companies"] if rows is None else rows
    return rows.to_dict("records") if hasattr(rows, "to_dict") else list(rows)


def _companies(collection, rows=None):
    return {r["symbol"]: identity(r) for r in _unique(_rows(collection, rows), "companies")}


def _predecessor_ciks(row):
    """CIKs the issuer filed under before a reorganization into a new registrant."""
    values = row.get("predecessor_ciks", [])
    if (
        not isinstance(values, list)
        or any(type(v) is not int or v <= 0 for v in values)
        or len(values) != len(set(values))
        or int(row["issuer_cik"]) in values
    ):
        raise ValueError(
            f"Company {row.get('symbol')!r} predecessor_ciks must be distinct"
            " positive integers other than issuer_cik"
        )
    return list(values)


def _predecessors(collection, rows=None):
    return {r["symbol"]: _predecessor_ciks(r) for r in _rows(collection, rows)}


def _market_only(collection, rows=None):
    """Which rows are extra share-class listings collected for market data only.

    A market-only row shares its issuer with exactly one full company row, whose
    SEC data covers the issuer; it never has SEC data of its own.
    """
    rows = _rows(collection, rows)
    flags = {}
    for row in rows:
        value = row.get("market_only", False)
        if type(value) is not bool:
            raise ValueError(f"Company {row.get('symbol')!r} market_only must be boolean")
        if value and row.get("predecessor_ciks"):
            raise ValueError(f"Market-only {row['symbol']!r} cannot list predecessor_ciks")
        flags[row["symbol"]] = value
    primary = [int(r["issuer_cik"]) for r in rows if not flags[r["symbol"]]]
    for row in rows:
        if flags[row["symbol"]] and primary.count(int(row["issuer_cik"])) != 1:
            raise ValueError(
                f"Market-only {row['symbol']!r} needs exactly one full company"
                " row with the same issuer_cik"
            )
    return flags


def refresh_symbols(collection=None):
    """Approved company symbols whose forward market series should be extended."""
    content = settings.collection() if collection is None else collection
    rows = content["companies"]
    _unique(rows, "companies")
    return [row["symbol"] for row in rows if market_refresh_active(row)]


def _benchmarks(collection, rows=None):
    rows = collection.get("benchmarks", []) if rows is None else list(rows)
    return {r["symbol"]: dict(r) for r in _unique(rows, "benchmarks")}


class _Companies(_Lazy):
    """The company identities; installing rows also installs their predecessors."""

    def use(self, rows):
        rows = list(rows.to_dict("records") if hasattr(rows, "to_dict") else rows)
        super().use(rows)
        _PREDECESSORS.use(rows)
        _MARKET_ONLY.use(rows)

    def reset(self):
        super().reset()
        _PREDECESSORS.reset()
        _MARKET_ONLY.reset()


_PREDECESSORS = _Lazy(_predecessors)
_MARKET_ONLY = _Lazy(_market_only)
COMPANIES = _Companies(_companies)
_BENCHMARK_ROWS = _Lazy(_benchmarks)


class _Field(Mapping):
    """One field of each benchmark, keyed by symbol."""

    def __init__(self, field):
        self._field = field

    def __getitem__(self, symbol):
        return _BENCHMARK_ROWS[symbol][self._field]

    def __iter__(self):
        return iter(_BENCHMARK_ROWS)

    def __len__(self):
        return len(_BENCHMARK_ROWS)


# Benchmark symbol -> description, and symbol -> first requested session.
BENCHMARKS = _Field("name")
BENCHMARK_STARTS = _Field("requested_start")


def use_benchmarks(rows):
    _BENCHMARK_ROWS.use(rows)


def reset():
    COMPANIES.reset()
    _BENCHMARK_ROWS.reset()


def quarantines_for(symbol):
    return [r for r in settings.reviews("fact_quarantines") if r["symbol"] == symbol]


def company(symbol):
    if symbol not in COMPANIES:
        raise ValueError("Not in collection.json: " + symbol)
    return dict(COMPANIES[symbol])


def market_only(symbol):
    """True for an extra share-class listing that has market data but no SEC data."""
    company(symbol)
    return _MARKET_ONLY[symbol]


def financial_symbols(symbols):
    """The symbols, in order, whose issuer SEC data is captured under them."""
    return [s for s in symbols if not market_only(s)]


def predecessor_ciks(symbol):
    """Earlier registrants whose SEC history belongs to this company, oldest first."""
    company(symbol)
    return list(_PREDECESSORS[symbol])


def metrics_for(symbol):
    spec = company(symbol)
    if spec["accounting_profile"] == "bank":
        return pilot_metrics("JPM")
    result = deepcopy(METRICS)
    # Sales and broader revenue totals can coexist with different values. Preserve
    # their reported tag bases rather than treating every revenue tag as an alias.
    unit, kind, mappings = result["revenue"]
    result["revenue"] = (
        unit,
        kind,
        [(ns, tag, "reported_" + tag) for ns, tag, _ in mappings],
    )
    # Taxonomy transitions do not make economically different measures aliases.
    # Retain these reported bases separately; never splice, sum, or zero-fill.
    result["operating_cash_flow"][2].append(
        (
            "us-gaap",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
            "continuing_operations",
        )
    )
    result["equity"][2].append(
        (
            "us-gaap",
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
            "including_noncontrolling_interest",
        )
    )
    result["dividends_paid"][2].append(
        ("us-gaap", "PaymentsOfOrdinaryDividends", "ordinary_dividends")
    )
    if symbol in {"AMZN", "NVDA"}:
        result["capex_productive_assets"] = (
            "USD",
            "duration",
            [
                (
                    "us-gaap",
                    "PaymentsToAcquireProductiveAssets",
                    "ppe_software_and_intangibles",
                )
            ],
        )
    if symbol == "XOM":
        result["long_term_debt_including_leases"] = (
            "USD",
            "instant",
            [
                (
                    "us-gaap",
                    "LongTermDebtAndCapitalLeaseObligations",
                    "debt_and_leases_reported_scope",
                )
            ],
        )
    if symbol == "BRK-B":
        result["cash_including_restricted"] = (
            "USD",
            "instant",
            [
                (
                    "us-gaap",
                    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
                    "cash_equivalents_and_restricted_cash",
                )
            ],
        )
    if symbol == "BRK-B":
        # Insurance/conglomerate earnings do not imply industrial FCF comparability.
        for key in (
            "operating_income",
            "operating_cash_flow",
            "capex_ppe",
            "current_long_term_debt",
            "noncurrent_long_term_debt",
        ):
            del result[key]
    return result


def applicability(symbol):
    selected = metrics_for(symbol)
    return [
        dict(
            symbol=symbol,
            metric=k,
            status="SELECTED" if k in selected else "NOT_SELECTED_PROFILE",
            reason=(
                "Reported basis retained; availability measured"
                if k in selected
                else "Accounting-profile comparability deferred; not a zero"
            ),
        )
        for k in sorted(set(METRICS) | set(selected))
    ]
