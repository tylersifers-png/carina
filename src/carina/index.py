"""Daily bars of the benchmark series, with their revision history, independent of the companies.

Which series to collect is the caller's decision: the ``benchmarks`` section of
``collection.json`` (symbol, name and first requested session). The dataset is
``staged/index`` in the data directory: one table, ``bars.parquet``, and a manifest.

Each row is one series' bar for one session, valid from ``realtime_start`` until
``realtime_end`` (empty while it is the current value). A refresh fetches each
series' whole history, so a value the provider revises later closes the old row and
opens a new one: every revision stays visible, as in the macro dataset. The adjusted
close counts as revised only beyond a relative 1e-5: Yahoo recomputes it on every
request and it moves by about one part in a million each time, while a real dividend
or split adjustment moves it by far more. Raw responses are not kept; their receipts
(with SHA-256) are.

Each series stands alone. A series whose response fails its checks (a missing or
extra session, an invalid price, a dropped stored session) keeps its stored rows and
is reported as a failure, while the others are still promoted. Nothing about the
companies can stop this dataset.

    carina index import-company   seed an empty index dataset from the company dataset's benchmark bars
    carina index refresh          fetch every benchmark, record additions and revisions, promote
    carina index verify           check the file hashes and that each bar has one current value
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from carina import common as sec, dataset, settings

SCHEMA = "carina-index-1.0"
STAGED = "staged/index"
TABLE = "bars.parquet"
COMPANY = "staged/company"
PRICES = ["Open", "High", "Low", "Close", "Adj Close"]
FIELDS = [*PRICES, "Volume", "Dividends", "Stock Splits"]
RAW = ["Open", "High", "Low", "Close", "Volume"]  # as traded; the rest follow vendor adjustment
KEY = ["symbol", "session_date"]
COLUMNS = [*KEY, *FIELDS, "realtime_start", "realtime_end"]
OPTIONAL = {"Capital Gains"}  # funds report it; not part of the bars


def plan() -> dict[str, dict]:
    """The benchmarks to collect, from ``collection.json``: symbol -> row."""
    rows = settings.collection().get("benchmarks", [])
    found = {r["symbol"]: dict(r) for r in rows}
    if len(found) != len(rows):
        raise ValueError("collection.json repeats a benchmark")
    if not found:
        raise ValueError("collection.json has no benchmarks")
    return found


def empty() -> pd.DataFrame:
    frame = pd.DataFrame({c: pd.Series(dtype="float64") for c in COLUMNS})
    for column in ("symbol", "session_date", "realtime_start", "realtime_end"):
        frame[column] = frame[column].astype("object")
    frame["Volume"] = frame["Volume"].astype("int64")
    return frame[COLUMNS]


def read(root=None) -> pd.DataFrame:
    path = Path(root or settings.data()) / STAGED / TABLE
    return pd.read_parquet(path) if path.exists() else empty()


def current(root=None) -> pd.DataFrame:
    """The latest value of every bar, without the revision columns."""
    table = read(root)
    return table[table.realtime_end.eq("")].drop(columns=["realtime_start", "realtime_end"]).reset_index(drop=True)


# --- Capture and checks --------------------------------------------------------------


def sessions(start: str, end: str) -> list[str]:
    import exchange_calendars as xcals

    return list(xcals.get_calendar("XNYS", start=start, end=end).sessions.strftime("%Y-%m-%d"))


def parse(raw: bytes, symbol: str, start: str, through: str) -> pd.DataFrame:
    """The provider CSV as bars, or ValueError naming what is wrong.

    The response must cover exactly the exchange sessions from ``start`` through
    ``through``, once each, with positive finite prices consistent with the day's range.
    """
    frame = pd.read_csv(io.BytesIO(raw))
    expected_columns = {"Date", *FIELDS}
    if set(frame.columns) not in (expected_columns, expected_columns | OPTIONAL):
        raise ValueError(f"Unexpected market columns: {symbol}")
    frame.insert(0, "session_date", frame.Date.astype(str).str[:10])
    expected = sessions(start, through)
    missing = sorted(set(expected) - set(frame.session_date))
    extra = sorted(set(frame.session_date) - set(expected))
    values = frame[FIELDS].to_numpy(dtype="float64")
    invalid = (
        ~np.isfinite(values).all(axis=1)
        | (frame[PRICES] <= 0).any(axis=1)
        | (frame.Low > frame[["Open", "Close"]].min(axis=1))
        | (frame.High < frame[["Open", "Close"]].max(axis=1))
        | (frame[["Volume", "Dividends", "Stock Splits"]] < 0).any(axis=1)
    )
    if missing or extra or frame.session_date.duplicated().any() or invalid.any():
        raise ValueError(
            f"Market coverage/price failure {symbol}: missing={len(missing)}, extra={len(extra)}, "
            f"invalid={int(invalid.sum())}"
            + (f" (first missing {missing[0]})" if missing else "")
        )
    frame.insert(0, "symbol", symbol)
    frame["Volume"] = frame["Volume"].astype("int64")
    return frame[[*KEY, *FIELDS]].sort_values("session_date").reset_index(drop=True)


def fetch(symbol: str, start: str, root: Path, through: str):
    """The provider's whole history of one series: (raw CSV bytes, receipt)."""
    from carina import store

    return store.market(symbol, start, root, through=through, cache="yfinance_cache_index")


EXACT = 1e-12
# Yahoo recomputes the adjusted close on every request: about 1e-6 relative noise, against
# at least ~1e-4 for a real dividend adjustment. Below this it is the same value.
TOLERANCE = {"Adj Close": 1e-5}


def same(left: pd.DataFrame, right: pd.DataFrame, fields=FIELDS) -> np.ndarray:
    """Row-wise equality of ``fields``: floats to a relative 1e-12 (``TOLERANCE`` per field), NaN equal to NaN."""
    equal = np.ones(len(left), dtype=bool)
    for column in fields:
        a, b = left[column].to_numpy(dtype="float64"), right[column].to_numpy(dtype="float64")
        equal &= np.isclose(a, b, rtol=TOLERANCE.get(column, EXACT), atol=0.0, equal_nan=True)
    return equal


def revise(table: pd.DataFrame, incoming: pd.DataFrame, as_of: str) -> tuple[pd.DataFrame, dict]:
    """Merge one series' fresh history: add new bars, record revised ones."""
    symbol = incoming.symbol.iloc[0]
    held = table[table.symbol.eq(symbol) & table.realtime_end.eq("")].set_index(KEY)
    fresh = incoming.set_index(KEY)
    dropped = held.index.difference(fresh.index)
    if len(dropped):
        raise ValueError(f"{symbol} response drops {len(dropped)} stored session(s), first {dropped[0][1]}")
    common = held.index.intersection(fresh.index)
    differs = ~same(held.loc[common], fresh.loc[common])
    changed = common[differs]
    added = fresh.index.difference(held.index)
    raw_changed = common[differs & ~same(held.loc[common], fresh.loc[common], RAW)]
    counts = dict(added=len(added), revised=len(changed), revised_raw=len(raw_changed))
    if not len(changed) and not len(added):
        return table, counts
    work = table.set_index(KEY)
    open_rows = work.realtime_end.eq("").to_numpy()
    replace = work.index.isin(changed) & open_rows
    same_day = replace & work.realtime_start.eq(as_of).to_numpy()
    work.loc[replace & ~same_day, "realtime_end"] = as_of
    work = work[~same_day]
    new = fresh.loc[changed.append(added)].reset_index()
    new["realtime_start"], new["realtime_end"] = as_of, ""
    result = pd.concat([work.reset_index(), new], ignore_index=True)
    if len(raw_changed):
        counts["first_raw_revision"] = raw_changed[0][1]
    return result.sort_values([*KEY, "realtime_start"]).reset_index(drop=True)[COLUMNS], counts


# --- Dataset -------------------------------------------------------------------------


def check(table: pd.DataFrame) -> None:
    if list(table.columns) != COLUMNS:
        raise ValueError("Index table has unexpected columns")
    if table.duplicated([*KEY, "realtime_start"]).any() or table[table.realtime_end.eq("")].duplicated(KEY).any():
        raise ValueError("Index table has overlapping values for one session")


def write(root, table, *, receipts, as_of, failures=None, imported=None) -> dict:
    """Write a candidate beside the staged dataset, then swap it in with lineage."""
    root = Path(root)
    staged = root / STAGED
    dataset.recover(staged)
    lineage, base = [], None
    if (staged / dataset.MANIFEST).exists():
        raw = (staged / dataset.MANIFEST).read_bytes()
        previous = json.loads(raw)
        dataset.verify_files(staged, previous)
        base = sec.digest(raw)
        lineage = [*previous.get("lineage", []), base]
        receipts = {**previous.get("receipts", {}), **receipts}
        imported = imported or previous.get("imported")
    check(table)
    new = staged.with_name(staged.name + ".new")
    if new.exists():
        shutil.rmtree(new)
    new.mkdir(parents=True)
    dataset.write_parquet(new / TABLE, table.reset_index(drop=True)[COLUMNS])
    now = table[table.realtime_end.eq("")]
    manifest = dict(
        schema=SCHEMA,
        status="VERIFIED",
        as_of=as_of,
        built_at=sec.now(),
        code_commit=sec.code_version(),
        base_manifest_sha256=base,
        lineage=lineage,
        series={s: dict(first=g.session_date.min(), last=g.session_date.max(), sessions=len(g)) for s, g in now.groupby("symbol")},
        rows=len(table),
        current_rows=len(now),
        receipts=receipts,
        failures=failures or {},
        files=dataset.inventory(new),
    )
    if imported:
        manifest["imported"] = imported
    (new / dataset.MANIFEST).write_bytes(sec.encoded(manifest))
    dataset.swap_in(new, staged)
    return manifest


def import_company(root=None, *, as_of=None, company=None) -> dict:
    """Seed an empty index dataset with the benchmark bars already in the company dataset.

    The rows keep their verified values, so readers switching datasets see the same
    history; later refreshes record any provider difference as a revision.
    """
    root = Path(root or settings.data()).resolve()
    if (root / STAGED / dataset.MANIFEST).exists():
        raise ValueError("The index dataset already exists; import only seeds an empty one")
    company = Path(company) if company else root / COMPANY
    raw = (company / dataset.MANIFEST).read_bytes()
    manifest = json.loads(raw)
    dataset.verify_files(company, manifest)
    wanted = sorted(set(plan()) & set(manifest["benchmarks"]))
    if not wanted:
        raise ValueError("The company dataset holds none of the planned benchmarks")
    bars = dataset.read_table(company, "daily_bars", columns=[*KEY, *FIELDS], filters=[("symbol", "in", wanted)])
    as_of = as_of or datetime.now(timezone.utc).date().isoformat()
    table = bars.assign(Volume=bars.Volume.astype("int64"), realtime_start=as_of, realtime_end="")
    table = table.sort_values(KEY).reset_index(drop=True)[COLUMNS]
    imported = dict(source=COMPANY if company == root / COMPANY else str(company), manifest_sha256=sec.digest(raw), symbols=wanted, as_of=as_of)
    return write(root, table, receipts={}, as_of=as_of, imported=imported)


def refresh(root=None, *, through=None, as_of=None, fetcher=None) -> dict:
    """Fetch every planned benchmark, record additions and revisions, and promote."""
    root = Path(root or settings.data()).resolve()
    through = through or sec.last_completed(datetime.now(timezone.utc))
    as_of = as_of or datetime.now(timezone.utc).date().isoformat()
    fetcher = fetcher or fetch
    table = read(root)
    receipts, changes, failures = {}, {}, {}
    for symbol, row in sorted(plan().items()):
        try:
            raw, receipt = fetcher(symbol, row["requested_start"], root, through)
            if receipt.get("symbol") != symbol or receipt.get("sha256") != sec.digest(raw):
                raise ValueError(f"Receipt does not match the {symbol} response")
            incoming = parse(raw, symbol, row["requested_start"], through)
            table, counts = revise(table, incoming, as_of)
        except Exception as exc:  # one series' failure must not stop the others
            failures[symbol] = f"{type(exc).__name__}: {exc}"[:500]
            continue
        receipts[symbol] = dict(receipt, last_session=incoming.session_date.max())
        changes[symbol] = counts
    manifest = write(root, table, receipts=receipts, as_of=as_of, failures=failures)
    print("INDEX_CHANGES=" + json.dumps(changes, sort_keys=True), flush=True)
    return manifest


def verify(root=None) -> dict:
    root = Path(root or settings.data()).resolve()
    staged = root / STAGED
    manifest = json.loads((staged / dataset.MANIFEST).read_bytes())
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Not an index dataset manifest")
    dataset.verify_files(staged, manifest)
    check(read(root))
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="carina index", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("refresh", help="fetch every benchmark, record additions and revisions, promote")
    run.add_argument("--through", help="Last completed session to include (default: the latest)")
    run.add_argument("--as-of", help="Date the values are recorded as of (default: today, UTC)")
    seed = sub.add_parser("import-company", help="seed an empty index dataset from the company dataset")
    seed.add_argument("--as-of", help="Date the imported values are recorded as of (default: today, UTC)")
    seed.add_argument("--company", help="Company dataset to read (default: staged/company in the data directory)")
    sub.add_parser("verify", help="check file hashes and one current value per bar")
    args = parser.parse_args(argv)
    root = settings.data().resolve()
    if args.action == "verify":
        manifest = verify(root)
        print(json.dumps(dict(verified=True, series=manifest["series"]), sort_keys=True))
        return 0
    if args.action == "import-company":
        manifest = import_company(root, as_of=args.as_of, company=args.company)
        print(json.dumps(dict(imported=manifest["imported"], series=manifest["series"]), sort_keys=True))
        return 0
    manifest = refresh(root, through=args.through, as_of=args.as_of)
    print(json.dumps(dict(series=manifest["series"]), sort_keys=True))
    if manifest["failures"]:
        print("INDEX_FAILURES=" + json.dumps(manifest["failures"], sort_keys=True), flush=True)
        return 1
    return 0
