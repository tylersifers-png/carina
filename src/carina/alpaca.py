"""Alpaca daily bars and corporate actions, kept as a reference dataset beside the others.

The dataset is ``staged/reference/alpaca`` in the data directory. It is evidence from a
second provider, kept so that other datasets can be compared with it; nothing here
changes them. It holds:

- ``bars.parquet``: Alpaca's unadjusted (``adjustment=raw``) daily bars, one row per
  symbol and session, with the revision columns ``realtime_start`` and ``realtime_end``
  (empty while it is the current value). Unadjusted bars do not change when a later
  split or dividend occurs, so a revision is a real change in the provider's data;
- ``corporate_actions.parquet``: the provider's splits, dividends and other configured
  actions, keyed by the provider's action id, versioned the same way; and
- ``captures/<capture_id>.jsonl.gz``: every HTTP response of each capture, exactly as
  received (one JSON line per request with its parameters, status, time and SHA-256).
  Credentials are never written.

What to collect is the caller's decision: the ``alpaca_reference`` section of
``collection.json`` (feed, first bar session, first corporate-action date, overlap and
action types) and its symbols, which are the companies whose market refresh is active
plus the benchmarks that are listed securities (an index such as ``^GSPC`` is not
available). Credentials come from the ``APCA_API_KEY_ID`` and ``APCA_API_SECRET_KEY``
environment variables.

The first capture backfills from the configured first session. Later captures fetch
each symbol from a few sessions before its latest stored bar, so a provider revision of
recent bars is recorded, and corporate actions whose process date falls in a window
around the capture. Alpaca refuses consolidated-feed queries ending within the last 15
minutes on its free plan, so a capture ends at the latest session completed at least
16 minutes earlier and asks for bars up to that session's start (New York midnight),
which is that session's bar stamp.

A capture promotes only if every response is valid; otherwise nothing changes.

    carina alpaca capture   fetch new bars and corporate actions, record revisions, promote
    carina alpaca verify    check the file hashes, the captures and one current value per key
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import gzip
import json
import os
from pathlib import Path
import shutil
import time
from typing import Callable

import numpy as np
import pandas as pd

from carina import common, dataset, settings

SCHEMA = "carina-alpaca-reference-1.0"
STAGED = "staged/reference/alpaca"
BARS = "bars.parquet"
ACTIONS = "corporate_actions.parquet"
CAPTURES = "captures"
BASE_URL = "https://data.alpaca.markets"
BAR_FIELDS = ["open", "high", "low", "close", "volume", "trade_count", "vwap"]
BAR_KEYS = {"t": "timestamp", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "n": "trade_count", "vw": "vwap"}
BAR_KEY = ["symbol", "session_date"]
BAR_COLUMNS = ["symbol", "provider_symbol", "session_date", *BAR_FIELDS, "feed", "capture_id", "realtime_start", "realtime_end"]
ACTION_KEY = ["action_id"]
ACTION_DATES = ["ex_date", "record_date", "payable_date", "process_date"]
ACTION_COLUMNS = ["action_id", "action_type", "symbol", "provider_symbol", *ACTION_DATES, "detail", "capture_id", "realtime_start", "realtime_end"]
NAMED = ["symbol", "new_symbol", "old_symbol", "source_symbol", "target_symbol", "acquirer_symbol", "acquiree_symbol"]
CONFIG = {"feed", "bars_start", "corporate_actions_start", "overlap_sessions", "action_lookback_days", "action_lookahead_days", "corporate_action_types"}
SYMBOLS_PER_REQUEST = 100
PAGE_LIMIT = 10000
QUIET_MINUTES = 16
RETRIES = 5

Fetcher = Callable[[str, dict], tuple[int, bytes, dict]]


# --- Plan ---------------------------------------------------------------------------


def plan(collection: dict | None = None) -> dict:
    """The configuration and symbols to collect, from ``collection.json``."""
    from carina import registry

    content = settings.collection() if collection is None else collection
    config = content.get("alpaca_reference")
    if not isinstance(config, dict) or set(config) != CONFIG:
        raise ValueError("collection.json needs an alpaca_reference section with exactly: " + ", ".join(sorted(CONFIG)))
    if config["feed"] not in {"sip", "iex"}:
        raise ValueError("alpaca_reference.feed must be sip or iex")
    for name in ("bars_start", "corporate_actions_start"):
        datetime.strptime(config[name], "%Y-%m-%d")
    for name in ("overlap_sessions", "action_lookback_days", "action_lookahead_days"):
        if not isinstance(config[name], int) or config[name] < 0:
            raise ValueError(f"alpaca_reference.{name} must be a non-negative integer")
    if not config["corporate_action_types"] or len(set(config["corporate_action_types"])) != len(config["corporate_action_types"]):
        raise ValueError("alpaca_reference.corporate_action_types must be nonempty and unique")
    symbols = list(registry.refresh_symbols(content))
    symbols += [row["symbol"] for row in content.get("benchmarks", []) if not row["symbol"].startswith("^")]
    if len(symbols) != len(set(symbols)):
        raise ValueError("A symbol is both a company and a benchmark")
    return dict(config=dict(config), symbols=sorted(symbols))


def provider_symbol(symbol: str) -> str:
    """Alpaca writes share classes with a dot (``BRK.B``) where Yahoo uses a dash."""
    return symbol.replace("-", ".")


def sessions(start: str, end: str) -> list[str]:
    """NYSE sessions from ``start`` to ``end``, both included (one day is allowed)."""
    import exchange_calendars as xcals

    # The calendar needs start before end, so ask for a day more and drop it.
    after = (datetime.fromisoformat(end) + timedelta(days=1)).date().isoformat()
    found = xcals.get_calendar("XNYS", start=start, end=after).sessions.strftime("%Y-%m-%d")
    return [day for day in found if day <= end]


def ready_session(now: datetime) -> str:
    """The latest session completed at least ``QUIET_MINUTES`` before ``now``."""
    return common.last_completed(now - timedelta(minutes=QUIET_MINUTES))


def session_start(session: str) -> str:
    """A session's New York midnight in UTC: the stamp of its daily bar."""
    return pd.Timestamp(session, tz="America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


# --- HTTP ---------------------------------------------------------------------------


def credentials() -> dict[str, str]:
    key, secret = os.environ.get("APCA_API_KEY_ID", ""), os.environ.get("APCA_API_SECRET_KEY", "")
    if not key or not secret:
        raise RuntimeError("Set APCA_API_KEY_ID and APCA_API_SECRET_KEY to capture Alpaca data")
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def fetch(path: str, params: dict) -> tuple[int, bytes, dict]:
    """One GET against the market-data API: (status, body, headers)."""
    import requests

    response = requests.get(BASE_URL + path, params=params, headers={**credentials(), "Accept": "application/json", "User-Agent": common.UA}, timeout=60)
    return response.status_code, response.content, dict(response.headers)


class Session:
    """Sends requests with retries and keeps every response for the capture file."""

    def __init__(self, fetcher: Fetcher, sleep: Callable[[float], None] = time.sleep):
        self.fetcher, self.sleep, self.log = fetcher, sleep, []

    def get(self, path: str, params: dict) -> dict:
        for attempt in range(RETRIES):
            requested = common.now()
            try:
                status, body, headers = self.fetcher(path, params)
            except OSError as exc:
                if attempt == RETRIES - 1:
                    raise
                self.sleep(2**attempt)
                continue
            headers = {str(k).lower(): v for k, v in (headers or {}).items()}
            self.log.append(dict(path=path, params=params, status=status, requested_at=requested, retrieved_at=common.now(),
                                 sha256=common.digest(body), bytes=len(body), body=body.decode("utf-8", errors="replace")))
            if status == 200:
                return json.loads(body)
            if status == 429 or status >= 500:
                if attempt < RETRIES - 1:
                    reset = headers.get("x-ratelimit-reset")
                    wait = max(1.0, float(reset) - time.time()) if reset and status == 429 else 2.0**attempt
                    self.sleep(min(wait, 60.0))
                    continue
            if status == 403 and b"recent SIP" in body:
                raise RuntimeError("SOURCE_NOT_READY: Alpaca refused recent consolidated data; capture later")
            raise RuntimeError(f"Alpaca {path} returned HTTP {status}: {body[:200].decode(errors='replace')}")
        raise RuntimeError(f"Alpaca {path} kept failing after {RETRIES} attempts")

    def pages(self, path: str, params: dict):
        token = None
        while True:
            page = self.get(path, {**params, **({"page_token": token} if token else {})})
            yield page
            token = page.get("next_page_token")
            if not token:
                return


# --- Parsing and checks -------------------------------------------------------------


def parse_bars(responses: list[dict], wanted: dict[str, str], start: str, through: str, feed: str, capture_id: str) -> pd.DataFrame:
    """Bars of one request's pages, or ValueError naming what is wrong."""
    by_provider = {provider_symbol(s): s for s in wanted}
    rows = []
    for page in responses:
        for provider, bars in (page.get("bars") or {}).items():
            if provider not in by_provider:
                raise ValueError(f"Alpaca returned an unrequested symbol: {provider}")
            for bar in bars:
                if set(bar) != set(BAR_KEYS):
                    raise ValueError(f"Unexpected Alpaca bar fields for {provider}: {sorted(bar)}")
                rows.append({BAR_KEYS[k]: v for k, v in bar.items()} | {"symbol": by_provider[provider], "provider_symbol": provider})
    frame = pd.DataFrame(rows, columns=["symbol", "provider_symbol", *BAR_KEYS.values()])
    stamps = pd.to_datetime(frame.timestamp, utc=True).dt.tz_convert("America/New_York")
    if len(frame) and not (stamps.dt.hour.eq(0) & stamps.dt.minute.eq(0)).all():
        raise ValueError("An Alpaca daily bar is not stamped at New York midnight")
    frame["session_date"] = stamps.dt.strftime("%Y-%m-%d")
    allowed = set(sessions(start, through))
    prices = frame[["open", "high", "low", "close"]].to_numpy(dtype="float64")
    vwap = frame.vwap.to_numpy(dtype="float64")
    invalid = (
        ~frame.session_date.isin(allowed)
        | ~np.isfinite(prices).all(axis=1)
        | ~np.isfinite(vwap)
        | (prices <= 0).any(axis=1)
        # A session without trades (the provider still sends a bar at the last price) has no VWAP.
        | ((vwap <= 0) & (frame.trade_count > 0)) | (vwap < 0)
        | (frame.low > frame[["open", "close"]].min(axis=1))
        | (frame.high < frame[["open", "close"]].max(axis=1))
        | (frame[["volume", "trade_count"]] < 0).any(axis=1)
    )
    if invalid.any() or frame.duplicated(BAR_KEY).any():
        first = frame[invalid].head(1).to_dict("records")
        raise ValueError(f"Invalid Alpaca bars: {int(invalid.sum())} invalid, {int(frame.duplicated(BAR_KEY).sum())} duplicated" + (f", first {first[0]}" if first else ""))
    frame["volume"], frame["trade_count"] = frame.volume.astype("int64"), frame.trade_count.astype("int64")
    frame["feed"], frame["capture_id"] = feed, capture_id
    return frame.drop(columns=["timestamp"])


def parse_actions(responses: list[dict], wanted: list[str], capture_id: str) -> pd.DataFrame:
    by_provider = {provider_symbol(s): s for s in wanted}
    rows = []
    for page in responses:
        for kind, actions in (page.get("corporate_actions") or {}).items():
            for action in actions:
                # Most actions name one symbol; name changes, spin-offs and mergers name two.
                # The row belongs to the first named symbol that is collected, else the first named.
                names = [action[k] for k in NAMED if action.get(k)]
                named = next((n for n in names if n in by_provider), names[0] if names else "")
                if "id" not in action:
                    raise ValueError(f"An Alpaca {kind} action has no id")
                rows.append(dict(
                    action_id=action["id"], action_type=kind, symbol=by_provider.get(named, ""), provider_symbol=named,
                    **{d: action.get(d) or "" for d in ACTION_DATES},
                    detail=json.dumps(action, sort_keys=True, separators=(",", ":")), capture_id=capture_id,
                ))
    frame = pd.DataFrame(rows, columns=[c for c in ACTION_COLUMNS if not c.startswith("realtime")])
    # An action naming two collected symbols comes back in each of their requests: keep one.
    repeated = frame[frame.duplicated(ACTION_KEY, keep=False)]
    if repeated.groupby("action_id").detail.nunique().gt(1).any():
        raise ValueError("Alpaca returned one corporate action with two different contents")
    return frame.drop_duplicates(ACTION_KEY).reset_index(drop=True)


def merge(table: pd.DataFrame, incoming: pd.DataFrame, key: list[str], fields: list[str], columns: list[str], as_of: str) -> tuple[pd.DataFrame, dict]:
    """Add new rows and record changed ones; a key absent from ``incoming`` keeps its stored row."""
    held = table[table.realtime_end.eq("")].set_index(key)
    fresh = incoming.set_index(key)
    common_keys = held.index.intersection(fresh.index)
    left, right = held.loc[common_keys, fields], fresh.loc[common_keys, fields]
    differs = np.zeros(len(common_keys), dtype=bool)
    for field in fields:
        a, b = left[field], right[field]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            differs |= ~np.isclose(a.to_numpy(dtype="float64"), b.to_numpy(dtype="float64"), rtol=1e-12, atol=0.0, equal_nan=True)
        else:
            differs |= a.astype(str).to_numpy() != b.astype(str).to_numpy()
    changed, added = common_keys[differs], fresh.index.difference(held.index)
    counts = dict(added=len(added), revised=len(changed))
    if not len(changed) and not len(added):
        return table, counts
    work = table.set_index(key)
    replace = work.index.isin(changed) & work.realtime_end.eq("").to_numpy()
    same_day = replace & work.realtime_start.eq(as_of).to_numpy()
    work.loc[replace & ~same_day, "realtime_end"] = as_of
    work = work[~same_day]
    new = fresh.loc[changed.append(added)].reset_index()
    new["realtime_start"], new["realtime_end"] = as_of, ""
    result = pd.concat([work.reset_index(), new], ignore_index=True)
    return result.sort_values([*key, "realtime_start"]).reset_index(drop=True)[columns], counts


def empty(columns: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame({c: pd.Series(dtype="object") for c in columns})
    for c in ("open", "high", "low", "close", "vwap"):
        if c in frame:
            frame[c] = frame[c].astype("float64")
    for c in ("volume", "trade_count"):
        if c in frame:
            frame[c] = frame[c].astype("int64")
    return frame


def read(root=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    staged = Path(root or settings.data()) / STAGED
    bars = pd.read_parquet(staged / BARS) if (staged / BARS).exists() else empty(BAR_COLUMNS)
    actions = pd.read_parquet(staged / ACTIONS) if (staged / ACTIONS).exists() else empty(ACTION_COLUMNS)
    return bars, actions


def current(root=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The latest value of every bar and corporate action, without the revision columns."""
    bars, actions = read(root)
    strip = lambda t: t[t.realtime_end.eq("")].drop(columns=["realtime_start", "realtime_end"]).reset_index(drop=True)
    return strip(bars), strip(actions)


def check(bars: pd.DataFrame, actions: pd.DataFrame) -> None:
    if list(bars.columns) != BAR_COLUMNS or list(actions.columns) != ACTION_COLUMNS:
        raise ValueError("Alpaca reference tables have unexpected columns")
    for table, key in ((bars, BAR_KEY), (actions, ACTION_KEY)):
        if table.duplicated([*key, "realtime_start"]).any() or table[table.realtime_end.eq("")].duplicated(key).any():
            raise ValueError("Alpaca reference table has overlapping values for one key")


# --- Capture ------------------------------------------------------------------------


def _requests(symbols: list[str], bars: pd.DataFrame, config: dict, through: str) -> list[tuple[str, list[str]]]:
    """(start, symbols) groups: a held symbol restarts a few sessions before its latest bar."""
    latest = bars[bars.realtime_end.eq("")].groupby("symbol").session_date.max().to_dict()
    calendar = sessions(config["bars_start"], through)
    starts: dict[str, list[str]] = {}
    for symbol in symbols:
        if symbol in latest and latest[symbol] in calendar:
            position = max(0, calendar.index(latest[symbol]) - config["overlap_sessions"])
            start = calendar[position]
        else:
            start = config["bars_start"]
        starts.setdefault(start, []).append(symbol)
    return [(start, group[i:i + SYMBOLS_PER_REQUEST]) for start, group in sorted(starts.items()) for i in range(0, len(group), SYMBOLS_PER_REQUEST)]


def capture(root=None, *, now: datetime | None = None, fetcher: Fetcher | None = None, sleep=time.sleep) -> dict:
    """Fetch new bars and corporate actions, record revisions, and promote; nothing changes on failure."""
    root = Path(root or settings.data()).resolve()
    now = now or datetime.now(timezone.utc)
    planned = plan()
    config, symbols = planned["config"], planned["symbols"]
    through = ready_session(now)
    if through < config["bars_start"]:
        raise ValueError("No completed session on or after alpaca_reference.bars_start")
    as_of = now.date().isoformat()
    capture_id = "alpaca-" + now.strftime("%Y%m%dT%H%M%SZ")
    staged = root / STAGED
    dataset.recover(staged)
    bars, actions = read(root)
    session = Session(fetcher or fetch, sleep)

    held_before = set(bars[bars.realtime_end.eq("")].symbol)
    counts = dict(bars_added=0, bars_revised=0, actions_added=0, actions_revised=0)
    returned: set[str] = set()
    for start, group in _requests(symbols, bars, config, through):
        params = dict(symbols=",".join(provider_symbol(s) for s in group), timeframe="1Day", start=start, end=session_start(through),
                      adjustment="raw", feed=config["feed"], limit=PAGE_LIMIT, sort="asc")
        incoming = parse_bars(list(session.pages("/v2/stocks/bars", params)), {s: s for s in group}, start, through, config["feed"], capture_id)
        returned |= set(incoming.symbol)
        bars, merged = merge(bars, incoming, BAR_KEY, ["provider_symbol", *BAR_FIELDS, "feed"], BAR_COLUMNS, as_of)
        counts["bars_added"] += merged["added"]
        counts["bars_revised"] += merged["revised"]

    # Corporate actions: a symbol new to the dataset gets its whole history; the others get a
    # window of process dates around this session (Alpaca posts some actions late, and a
    # dividend's process date is its payable date, after the ex-date).
    through_day = datetime.strptime(through, "%Y-%m-%d").date()
    recent = max(config["corporate_actions_start"], (through_day - timedelta(days=config["action_lookback_days"])).isoformat())
    action_end = (through_day + timedelta(days=config["action_lookahead_days"])).isoformat()
    windows: dict[str, list[str]] = {}
    for symbol in symbols:
        windows.setdefault(recent if symbol in held_before else config["corporate_actions_start"], []).append(symbol)
    action_groups = [(start, group[i:i + SYMBOLS_PER_REQUEST]) for start, group in sorted(windows.items()) for i in range(0, len(group), SYMBOLS_PER_REQUEST)]
    pages = []
    for action_start, group in action_groups:
        params = dict(symbols=",".join(provider_symbol(s) for s in group), types=",".join(config["corporate_action_types"]),
                      start=action_start, end=action_end, limit=1000, sort="asc")
        pages += list(session.pages("/v1/corporate-actions", params))
    incoming = parse_actions(pages, symbols, capture_id)
    actions, merged = merge(actions, incoming, ACTION_KEY, ["action_type", "symbol", "provider_symbol", *ACTION_DATES, "detail"], ACTION_COLUMNS, as_of)
    counts["actions_added"], counts["actions_revised"] = merged["added"], merged["revised"]

    raw = b"".join(common.encoded(entry) for entry in session.log)
    packed = gzip.compress(raw, mtime=0)
    receipt = dict(capture_id=capture_id, requested_at=session.log[0]["requested_at"] if session.log else common.now(),
                   through=through, as_of=as_of, requests=len(session.log), file=f"{CAPTURES}/{capture_id}.jsonl.gz",
                   sha256=common.digest(packed), payload_sha256=common.digest(raw),
                   bar_window=dict(end=session_start(through)), action_windows=[list(w) for w in sorted({(start, action_end) for start, _ in action_groups})],
                   symbols_without_bars=sorted(set(symbols) - returned), **counts)
    manifest = write(root, bars, actions, capture=(capture_id, packed, receipt), as_of=as_of, through=through, config=config, symbols=symbols)
    return dict(manifest=manifest, receipt=receipt)


def _series(held: pd.DataFrame) -> dict:
    """Each symbol's first and last bar, bar count, and sessions in between without a bar."""
    if not len(held):
        return {}
    from bisect import bisect_left, bisect_right

    calendar = sessions(held.session_date.min(), held.session_date.max())
    found = {}
    for symbol, group in held.groupby("symbol"):
        first, last = group.session_date.min(), group.session_date.max()
        expected = bisect_right(calendar, last) - bisect_left(calendar, first)
        found[symbol] = dict(first=first, last=last, sessions=len(group), gaps=expected - group.session_date.nunique())
    return found


def write(root, bars, actions, *, capture, as_of, through, config, symbols) -> dict:
    """Write a candidate beside the staged dataset (keeping earlier captures), then swap it in."""
    root = Path(root)
    staged = root / STAGED
    check(bars, actions)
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
    dataset.write_parquet(new / BARS, bars.reset_index(drop=True)[BAR_COLUMNS])
    dataset.write_parquet(new / ACTIONS, actions.reset_index(drop=True)[ACTION_COLUMNS])
    held = bars[bars.realtime_end.eq("")]
    open_actions = actions[actions.realtime_end.eq("")]
    manifest = dict(
        schema=SCHEMA,
        status="VERIFIED",
        provider="alpaca",
        as_of=as_of,
        through=through,
        built_at=common.now(),
        code_commit=common.code_version(),
        base_manifest_sha256=base,
        lineage=lineage,
        config=config,
        symbols=symbols,
        series=_series(held),
        rows=dict(bars=len(bars), current_bars=len(held), actions=len(actions), current_actions=len(open_actions)),
        action_types=open_actions.action_type.value_counts().sort_index().to_dict(),
        captures=captures,
        files=dataset.inventory(new),
    )
    (new / dataset.MANIFEST).write_bytes(common.encoded(manifest))
    verify_folder(new)
    dataset.swap_in(new, staged)
    return manifest


def verify_folder(folder: Path) -> dict:
    manifest = json.loads((folder / dataset.MANIFEST).read_bytes())
    if manifest.get("schema") != SCHEMA or manifest.get("status") != "VERIFIED":
        raise ValueError("Not an Alpaca reference manifest")
    dataset.verify_files(folder, manifest)
    files = {f"{CAPTURES}/{p.name}" for p in (folder / CAPTURES).iterdir()}
    if files != {r["file"] for r in manifest["captures"].values()}:
        raise ValueError("Alpaca capture files do not match the manifest")
    for receipt in manifest["captures"].values():
        packed = (folder / receipt["file"]).read_bytes()
        if common.digest(packed) != receipt["sha256"] or common.digest(gzip.decompress(packed)) != receipt["payload_sha256"]:
            raise ValueError("Alpaca capture hash mismatch: " + receipt["file"])
    check(pd.read_parquet(folder / BARS), pd.read_parquet(folder / ACTIONS))
    return manifest


def verify(root=None) -> dict:
    root = Path(root or settings.data()).resolve()
    return verify_folder(root / STAGED)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="carina alpaca", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("capture", help="fetch new bars and corporate actions, record revisions, promote")
    sub.add_parser("verify", help="check file hashes, captures and one current value per key")
    args = parser.parse_args(argv)
    root = settings.data().resolve()
    if args.action == "verify":
        manifest = verify(root)
        print(json.dumps(dict(verified=True, through=manifest["through"], rows=manifest["rows"], captures=len(manifest["captures"])), sort_keys=True))
        return 0
    try:
        result = capture(root)
    except RuntimeError as exc:
        print(str(exc), flush=True)
        return 1
    receipt = result["receipt"]
    print(json.dumps({k: receipt[k] for k in ("capture_id", "through", "requests", "bars_added", "bars_revised", "actions_added", "actions_revised", "symbols_without_bars")}, sort_keys=True))
    return 0
