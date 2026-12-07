"""Closed daily price histories stitched from decided source segments.

The dataset is ``staged/history`` in the data directory. Each history is a security
whose daily prices the company dataset does not hold, put together from one or more
segments: a source, the symbol the source used and the sessions it supplies. Which
segments make up a history, and any change to a source's events, is the caller's
decision, in ``histories.json``; Carina names sources but not why a history exists, and
treats each history's id as an opaque key.

For each segment Carina captures the source's raw daily bars and corporate actions,
keeping every response, then:

- drops bars without trades (a provider can send a bar at a frozen price for a symbol
  nobody traded);
- applies the decided event changes (an event booked as another kind, or refused);
- stitches the segments with :mod:`carina.stitching`, so a split or dividend in a later
  segment adjusts the earlier ones; and
- raises ``REVIEW`` flags, which ``history_acknowledgements`` in ``reviews.json``
  decides, bound to each flag's evidence:

  ``SEGMENT_BREAK``
      a segment's first session does not continue the previous segment's close;
  ``UNCONFIRMED_SPLIT``
      a split the source's own closes do not show;
  ``UNVALUED_DISTRIBUTION``
      a spin-off whose new shares have no close on the ex-date, so it is left out;
  ``SEGMENT_EMPTY``
      a segment for which the source returned no traded bar.

Files:

- ``bars.parquet``: raw (unadjusted) bars by source, symbol and session, with the
  fetch that brought them;
- ``source_events.parquet``: each source's own splits, cash dividends and valued
  spin-offs, as captured;
- ``events.parquet``: each history's merged event list after the decided changes;
- ``returns.parquet``: one row per history and session: the raw close, its source and
  symbol, the session's events, price and total returns, and split- and fully adjusted
  closes;
- ``flags.json``: the review flags and their status;
- ``captures/<capture_id>.jsonl.gz``: every response of each capture, as received.
  Credentials are never written.

Sources:

``alpaca``
    raw daily bars (``adjustment=raw``) and corporate actions from Alpaca's market-data
    API; credentials from ``APCA_API_KEY_ID`` and ``APCA_API_SECRET_KEY``. A spin-off is
    valued at the new shares' close on the ex-date, from a further bar request.
``yahoo``
    the yfinance wrapper's unadjusted history (``auto_adjust=False``), from the segment
    start to the latest completed session. Its prices and dividends are split-adjusted,
    so Carina multiplies back every later split in the response. Yahoo answers for
    whoever holds a symbol today, so use it only where that is the same security.

A segment the source has no prices for (Yahoo no longer lists the symbol) does not stop a
capture: it is recorded under ``failed`` in the manifest, stays empty (``SEGMENT_EMPTY``)
and is asked for again at the next capture. Any other source error stops the capture and
changes nothing.

Commands:

    carina history capture [--refetch]   fetch segments not yet held, rebuild, promote
    carina history build                 rebuild from the held captures (no network)
    carina history verify                check files and captures, and rebuild to compare
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
import gzip
import json
from pathlib import Path
import shutil
import time
from typing import Callable

import numpy as np
import pandas as pd

from carina import alpaca, common, crosscheck, dataset, settings, stitching

SCHEMA = "carina-history-1.0"
DECISIONS_SCHEMA = "carina-histories-1.0"
STAGED = "staged/history"
BARS = "bars.parquet"
SOURCE_EVENTS = "source_events.parquet"
EVENTS = "events.parquet"
RETURNS = "returns.parquet"
FLAGS = "flags.json"
CAPTURES = "captures"
SOURCES = ("alpaca", "yahoo")
BAR_COLUMNS = ["fetch", "source", "symbol", "session_date", "open", "high", "low", "close", "volume", "trade_count", "capture_id"]
SOURCE_EVENT_COLUMNS = ["fetch", "source", "symbol", "session_date", "kind", "value", "detail", "capture_id"]
EVENT_COLUMNS = ["history", "source", "symbol", "session_date", "kind", "value", "change"]
RETURN_COLUMNS = ["history", "session_date", "source", "symbol", "close", "split_ratio", "dividend", "distribution", "price_return",
                  "total_return", "cross_source_return", "split_adjusted_close", "adjusted_close"]
CAPTURE_CONFIG = {"alpaca_feed", "alpaca_action_types", "action_lookahead_days", "spin_off_child_days", "min_interval_seconds"}
THRESHOLDS = {"boundary_move", "split_move"}
HISTORY_KEYS = {"id", "segments"}
HISTORY_OPTIONAL = {"cik", "name", "event_changes", "evidence", "decided"}
CHANGE_KEYS = {"source", "symbol", "session_date", "kind", "action"}

YahooHistory = Callable[[str, str, str], tuple[bytes, dict]]


class HistoryError(ValueError):
    pass


class SourceMissing(HistoryError):
    """The source has no prices for a segment's symbol (Yahoo: a ticker no longer listed)."""


# --- Decisions ----------------------------------------------------------------------


def _day(value, where: str) -> str:
    try:
        return date.fromisoformat(value).isoformat()
    except (TypeError, ValueError):
        raise HistoryError(f"{where} must be a date (YYYY-MM-DD)") from None


def check_decisions(content: dict) -> dict:
    """Validate ``histories.json`` content and return it unchanged."""
    if content.get("schema") != DECISIONS_SCHEMA:
        raise HistoryError(f"histories.json must have schema {DECISIONS_SCHEMA}")
    capture = content.get("capture")
    if not isinstance(capture, dict) or set(capture) != CAPTURE_CONFIG:
        raise HistoryError("histories.json needs a capture section with exactly: " + ", ".join(sorted(CAPTURE_CONFIG)))
    if capture["alpaca_feed"] not in {"sip", "iex"}:
        raise HistoryError("capture.alpaca_feed must be sip or iex")
    for name in ("action_lookahead_days", "spin_off_child_days"):
        if not isinstance(capture[name], int) or capture[name] < 0:
            raise HistoryError(f"capture.{name} must be a non-negative integer")
    histories = content.get("histories")
    if not isinstance(histories, list):
        raise HistoryError("histories.json needs a histories list")
    seen = set()
    for item in histories:
        if not isinstance(item, dict) or not HISTORY_KEYS <= set(item) or set(item) - HISTORY_KEYS - HISTORY_OPTIONAL:
            raise HistoryError("Each history needs id and segments, and may add only: " + ", ".join(sorted(HISTORY_OPTIONAL)))
        hid = item["id"]
        if not isinstance(hid, str) or not hid or hid in seen:
            raise HistoryError(f"History ids must be unique nonempty strings: {hid!r}")
        seen.add(hid)
        segments = item["segments"]
        if not isinstance(segments, list) or not segments:
            raise HistoryError(f"History {hid} has no segments")
        for s in segments:
            if not isinstance(s, dict) or set(s) != {"source", "symbol", "start", "end"}:
                raise HistoryError(f"Each segment of {hid} needs exactly source, symbol, start and end")
            if s["source"] not in SOURCES:
                raise HistoryError(f"Unknown source in {hid}: {s['source']}")
            if not isinstance(s["symbol"], str) or not s["symbol"]:
                raise HistoryError(f"A segment of {hid} has no symbol")
            if _day(s["start"], f"{hid} segment start") > _day(s["end"], f"{hid} segment end"):
                raise HistoryError(f"A segment of {hid} ends before it starts")
        ordered = sorted(segments, key=lambda s: s["start"])
        if any(b["start"] <= a["end"] for a, b in zip(ordered, ordered[1:])):
            raise HistoryError(f"Segments of {hid} overlap")
        for change in item.get("event_changes", []):
            if not isinstance(change, dict) or not CHANGE_KEYS <= set(change) or set(change) - CHANGE_KEYS - {"to_kind"}:
                raise HistoryError(f"Each event change of {hid} needs exactly: " + ", ".join(sorted(CHANGE_KEYS)) + " (and to_kind to rebook)")
            _day(change["session_date"], f"{hid} event change date")
            if change["kind"] not in stitching.KINDS:
                raise HistoryError(f"Unknown event kind in {hid}: {change['kind']}")
            if change["action"] == "rebook":
                if change.get("to_kind") not in stitching.KINDS - {"split", change["kind"]}:
                    raise HistoryError(f"A rebooking in {hid} needs to_kind dividend or distribution, other than kind")
            elif change["action"] != "refuse" or "to_kind" in change:
                raise HistoryError(f"Event change actions are rebook or refuse ({hid})")
    return content


def decisions() -> dict:
    return check_decisions(settings.load("histories.json"))


def thresholds() -> dict:
    try:
        found = settings.thresholds("history")
    except KeyError:
        found = {}
    if set(found) != THRESHOLDS or not all(isinstance(v, (int, float)) and v > 0 for v in found.values()):
        raise HistoryError("thresholds.json needs a history section with positive " + " and ".join(sorted(THRESHOLDS)))
    return found


def fetches(content: dict) -> dict[str, dict]:
    """One fetch per distinct segment: ``source:symbol:start:end``."""
    found = {}
    for item in content["histories"]:
        for s in item["segments"]:
            found[fetch_key(s)] = dict(s)
    return dict(sorted(found.items()))


def fetch_key(segment: dict) -> str:
    return f"{segment['source']}:{segment['symbol']}:{segment['start']}:{segment['end']}"


# --- Sources ------------------------------------------------------------------------


def _empty(columns: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame({c: pd.Series(dtype="object") for c in columns})
    for c in ("open", "high", "low", "close", "value"):
        if c in frame:
            frame[c] = frame[c].astype("float64")
    for c in ("volume", "trade_count"):
        if c in frame:
            frame[c] = frame[c].astype("int64")
    return frame


def spin_offs(actions: pd.DataFrame, symbol: str) -> list[dict]:
    """The parent's side of each spin-off: ex-date, the new symbol and new shares per parent share."""
    found = []
    for r in actions[actions.action_type.eq("spin_offs")].itertuples(index=False):
        d = json.loads(r.detail)
        if d.get("source_symbol") != alpaca.provider_symbol(symbol):
            continue  # the new company's copy of the record
        new, old = float(d.get("new_rate") or 0), float(d.get("source_rate") or 1)
        if new > 0 and old > 0 and d.get("new_symbol") and r.ex_date:
            found.append(dict(ex_date=r.ex_date, child=d["new_symbol"], ratio=new / old, action_id=r.action_id))
    return found


def capture_alpaca(segment: dict, key: str, capture: dict, session: alpaca.Session, capture_id: str,
                   sleep: Callable[[float], None]) -> tuple[pd.DataFrame, pd.DataFrame]:
    symbol, start, end = segment["symbol"], segment["start"], segment["end"]
    feed = capture["alpaca_feed"]

    def bars_of(ticker: str, first: str, last: str) -> pd.DataFrame:
        pages = list(session.pages("/v2/stocks/bars", dict(
            symbols=alpaca.provider_symbol(ticker), timeframe="1Day", start=first, end=alpaca.session_start(last),
            adjustment="raw", feed=feed, limit=alpaca.PAGE_LIMIT, sort="asc")))
        sleep(capture["min_interval_seconds"])
        return alpaca.parse_bars(pages, {ticker: ticker}, first, last, feed, capture_id)

    raw = bars_of(symbol, start, end)
    action_end = (date.fromisoformat(end) + timedelta(days=capture["action_lookahead_days"])).isoformat()
    pages = list(session.pages("/v1/corporate-actions", dict(
        symbols=alpaca.provider_symbol(symbol), types=",".join(capture["alpaca_action_types"]),
        start=start, end=action_end, limit=1000, sort="asc")))
    sleep(capture["min_interval_seconds"])
    actions = alpaca.parse_actions(pages, [symbol], capture_id)
    actions = actions[actions.ex_date.between(start, end)]

    bars = raw.assign(fetch=key, source="alpaca", symbol=symbol)[BAR_COLUMNS]
    events = []
    split = crosscheck.split_events(actions)
    split = split[split.symbol.eq(symbol)]
    events += [dict(session_date=r.session_date, kind="split", value=float(r.ratio), detail="") for r in split.itertuples()]
    cash = crosscheck.dividend_events(actions)
    cash = cash[cash.symbol.eq(symbol)]
    events += [dict(session_date=r.session_date, kind="dividend", value=float(r.rate), detail="") for r in cash.itertuples()]
    for spin in spin_offs(actions, symbol):
        last = (date.fromisoformat(spin["ex_date"]) + timedelta(days=capture["spin_off_child_days"])).isoformat()
        child = bars_of(spin["child"].replace(".", "-"), spin["ex_date"], last)
        on_ex = child[child.session_date.eq(spin["ex_date"]) & child.trade_count.gt(0)]
        value = spin["ratio"] * float(on_ex.close.iloc[0]) if len(on_ex) else np.nan
        events.append(dict(session_date=spin["ex_date"], kind="distribution", value=value,
                           detail=json.dumps(dict(child=spin["child"], ratio=spin["ratio"], action_id=spin["action_id"]), sort_keys=True)))
    frame = pd.DataFrame(events, columns=["session_date", "kind", "value", "detail"]).assign(fetch=key, source="alpaca", symbol=symbol, capture_id=capture_id)
    return bars, frame[SOURCE_EVENT_COLUMNS]


def yahoo_history(symbol: str, start: str, end: str) -> tuple[bytes, dict]:
    """The yfinance wrapper's CSV from ``start`` to ``end`` (exclusive), and the listing's metadata."""
    import yfinance as yf

    from yfinance.exceptions import YFTickerMissingError

    ticker = yf.Ticker(symbol)
    try:
        frame = ticker.history(start=start, end=end, raise_errors=True, **common.PARAMETERS)
    except YFTickerMissingError as exc:  # also no prices in the range; rate limits and other errors still stop the capture
        raise SourceMissing(f"Yahoo {symbol}: {exc}") from None
    meta = ticker.get_history_metadata()
    keep = {k: meta.get(k) for k in ("symbol", "currency", "longName", "shortName", "instrumentType", "exchangeName", "firstTradeDate")}
    return frame.to_csv().encode(), json.loads(json.dumps(keep, default=str))


def parse_yahoo(raw: bytes, segment: dict, key: str, capture_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Unadjusted bars and events inside the segment, undoing every later split in the response."""
    import io

    frame = pd.read_csv(io.BytesIO(raw))
    expected = {"Open", "High", "Low", "Close", "Volume", "Dividends", "Stock Splits"}
    if not expected <= set(frame.columns):
        raise HistoryError(f"Unexpected Yahoo columns for {segment['symbol']}: {sorted(frame.columns)}")
    frame["session_date"] = pd.to_datetime(frame.iloc[:, 0], utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    frame = frame.sort_values("session_date").reset_index(drop=True)
    if frame.session_date.duplicated().any():
        raise HistoryError(f"Yahoo returned two rows for one session of {segment['symbol']}")
    split = frame["Stock Splits"].replace(0, 1.0).fillna(1.0).to_numpy(dtype="float64")
    later = np.r_[np.cumprod(split[::-1])[::-1][1:], 1.0]  # splits strictly after each session
    out = pd.DataFrame(dict(session_date=frame.session_date, open=frame.Open * later, high=frame.High * later, low=frame.Low * later,
                            close=frame.Close * later, volume=np.rint(frame.Volume.fillna(0) / later).astype("int64"), trade_count=-1))
    window = frame.session_date.between(segment["start"], segment["end"]).to_numpy()
    prices = out[["open", "high", "low", "close"]].to_numpy(dtype="float64")
    valid = np.isfinite(prices).all(axis=1) & (prices > 0).all(axis=1)
    out = out[window & valid]
    bars = out.assign(fetch=key, source="yahoo", symbol=segment["symbol"], capture_id=capture_id)[BAR_COLUMNS]
    events = []
    for i in np.flatnonzero(window):
        day = frame.session_date[i]
        if frame["Stock Splits"].fillna(0)[i] > 0:
            events.append(dict(session_date=day, kind="split", value=float(frame["Stock Splits"][i]), detail=""))
        if frame.Dividends.fillna(0)[i] > 0:
            events.append(dict(session_date=day, kind="dividend", value=float(frame.Dividends[i] * later[i]), detail=""))
    ev = pd.DataFrame(events, columns=["session_date", "kind", "value", "detail"]).assign(fetch=key, source="yahoo", symbol=segment["symbol"], capture_id=capture_id)
    return bars, ev[SOURCE_EVENT_COLUMNS]


def capture_yahoo(segment: dict, key: str, history: YahooHistory, capture_id: str, through: str, log: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    exclusive = (date.fromisoformat(through) + timedelta(days=1)).isoformat()
    requested = common.now()
    try:
        raw, meta = history(segment["symbol"], segment["start"], exclusive)
    except SourceMissing as exc:
        log.append(dict(source="yahoo", symbol=segment["symbol"], start=segment["start"], end=exclusive, requested_at=requested,
                        retrieved_at=common.now(), error=str(exc)[:300]))
        raise
    log.append(dict(source="yahoo", symbol=segment["symbol"], start=segment["start"], end=exclusive, requested_at=requested,
                    retrieved_at=common.now(), metadata=meta, sha256=common.digest(raw), bytes=len(raw), body=raw.decode("utf-8", errors="replace")))
    if meta.get("currency") not in (None, "USD"):
        raise HistoryError(f"Yahoo {segment['symbol']} is not priced in USD")
    return parse_yahoo(raw, segment, key, capture_id)


# --- Build --------------------------------------------------------------------------


def _flag(flags: list, rule: str, history: str, session_date: str, evidence: dict) -> None:
    evidence = json.loads(json.dumps(evidence, sort_keys=True, default=float))
    flags.append(dict(id=common.digest(common.encoded([rule, history, session_date])), rule=rule, history=history, session_date=session_date,
                      severity="REVIEW", evidence=evidence, evidence_sha256=common.digest(common.encoded(evidence)), status="OPEN"))


def _latest(table: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    """One row per key: where two fetches overlap, the later capture wins."""
    return table.sort_values("capture_id").drop_duplicates(key, keep="last")


def build_tables(bars: pd.DataFrame, source_events: pd.DataFrame, content: dict, limits: dict,
                 acknowledged: list[dict] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """``(returns, events, flags)`` from held raw data and the decisions; no network."""
    flags: list[dict] = []
    all_returns, all_events = [], []
    for item in content["histories"]:
        hid = item["id"]
        segments = sorted(item["segments"], key=lambda s: s["start"])
        seg_bars, seg_events = [], []
        for s in segments:
            key = fetch_key(s)
            b = bars[bars.fetch.eq(key)]
            if s["source"] == "alpaca":
                b = b[b.trade_count.ne(0) & b.volume.ne(0)]
            b = _latest(b, ["source", "symbol", "session_date"])
            if b.empty:
                _flag(flags, "SEGMENT_EMPTY", hid, s["start"], dict(segment=s))
            seg_bars.append(b.assign(series=hid))
            e = _latest(source_events[source_events.fetch.eq(key)], ["source", "symbol", "session_date", "kind"])
            unvalued = e.kind.eq("distribution") & e.value.isna()
            for r in e[unvalued].itertuples():
                _flag(flags, "UNVALUED_DISTRIBUTION", hid, r.session_date, dict(source=r.source, symbol=r.symbol, detail=json.loads(r.detail or "{}")))
            seg_events.append(e[~unvalued].assign(series=hid, change=""))
        hb = pd.concat(seg_bars, ignore_index=True)
        he = pd.concat(seg_events, ignore_index=True)
        for change in item.get("event_changes", []):
            match = he.source.eq(change["source"]) & he.symbol.eq(change["symbol"]) & he.session_date.eq(change["session_date"]) & he.kind.eq(change["kind"])
            if match.sum() != 1:
                raise HistoryError(f"{hid}: the event change {change} matches {int(match.sum())} events, not one")
            if change["action"] == "refuse":
                he = he[~match]
            else:
                he.loc[match, ["kind", "change"]] = [change["to_kind"], f"rebooked from {change['kind']}"]
        # A rebooking can put two events of one kind on a session: add them up.
        he = (he.groupby(["series", "source", "symbol", "session_date", "kind"], as_index=False)
                .agg(value=("value", "sum"), change=("change", lambda c: "; ".join(x for x in c if x))))
        # A split the source's own closes do not show.
        ordered = hb.sort_values(["source", "session_date"]).assign(previous_close=lambda t: t.groupby("source").close.shift(1))
        judged = he[he.kind.eq("split")].merge(ordered[["source", "session_date", "close", "previous_close"]], on=["source", "session_date"]).dropna(subset=["previous_close"])
        reach = np.log1p(limits["split_move"])
        for r in judged.itertuples():
            raw_move, adjusted = abs(np.log(r.close / r.previous_close)), abs(np.log(r.value * r.close / r.previous_close))
            if adjusted > reach and adjusted > raw_move:
                _flag(flags, "UNCONFIRMED_SPLIT", hid, r.session_date, dict(source=r.source, symbol=r.symbol, ratio=r.value, close=r.close, previous_close=r.previous_close))
        assignments = pd.DataFrame([dict(series=hid, source=s["source"], start_session=s["start"], end_session=s["end"]) for s in segments])
        stitched = stitching.stitch(hb[stitching.BAR_COLUMNS], he[stitching.EVENT_COLUMNS], assignments)
        symbols = hb.set_index(["source", "session_date"]).symbol
        stitched["symbol"] = symbols.reindex(list(zip(stitched.source, stitched.session_date))).to_numpy()
        # Each later segment's first session must continue the previous segment's close.
        reach = np.log1p(limits["boundary_move"])
        for previous, s in zip(segments, segments[1:]):
            inside = stitched[stitched.session_date.between(s["start"], s["end"])]
            before = stitched[stitched.session_date < s["start"]]
            if inside.empty or before.empty:
                continue
            first, last = inside.iloc[0], before.iloc[-1]
            move = float(first.price_return)
            if np.isfinite(move) and abs(np.log1p(move)) > reach:
                _flag(flags, "SEGMENT_BREAK", hid, first.session_date, dict(
                    source=first.source, symbol=first.symbol, close=float(first.close), previous_source=last.source,
                    previous_symbol=last.symbol, previous_session=last.session_date, previous_close=float(last.close), move=move))
        all_returns.append(stitched.rename(columns={"series": "history"})[RETURN_COLUMNS])
        all_events.append(he.rename(columns={"series": "history"})[EVENT_COLUMNS])
    returns = pd.concat(all_returns, ignore_index=True) if all_returns else _empty(RETURN_COLUMNS)
    events = pd.concat(all_events, ignore_index=True) if all_events else _empty(EVENT_COLUMNS)
    returns["cross_source_return"] = returns.cross_source_return.astype(bool)
    decisions_by_id = {d["flag_id"]: d for d in (acknowledged or [])}
    if len(decisions_by_id) != len(acknowledged or []):
        raise HistoryError("Duplicate history acknowledgements")
    for flag in flags:
        d = decisions_by_id.get(flag["id"])
        if d is not None and d.get("evidence_sha256") == flag["evidence_sha256"]:
            flag.update(status="REVIEWED", decision=d)
    flags.sort(key=lambda f: (f["history"], f["session_date"], f["rule"]))
    return returns.sort_values(["history", "session_date"]).reset_index(drop=True), events.sort_values(["history", "session_date", "kind"]).reset_index(drop=True), flags


# --- Storage ------------------------------------------------------------------------


def read(root=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    staged = Path(root or settings.data()) / STAGED
    bars = pd.read_parquet(staged / BARS) if (staged / BARS).exists() else _empty(BAR_COLUMNS)
    events = pd.read_parquet(staged / SOURCE_EVENTS) if (staged / SOURCE_EVENTS).exists() else _empty(SOURCE_EVENT_COLUMNS)
    return bars, events


def returns(root=None) -> pd.DataFrame:
    """The stitched histories of a verified dataset, for callers."""
    folder = Path(root or settings.data()) / STAGED
    verify_files(folder)
    return pd.read_parquet(folder / RETURNS)


def _summary(returns: pd.DataFrame, content: dict) -> dict:
    found = {}
    by_history = dict(list(returns.groupby("history"))) if len(returns) else {}
    for item in content["histories"]:
        rows = by_history.get(item["id"])
        found[item["id"]] = dict(
            segments=len(item["segments"]),
            sessions=0 if rows is None else len(rows),
            first="" if rows is None else rows.session_date.min(),
            last="" if rows is None else rows.session_date.max(),
            sources={} if rows is None else rows.source.value_counts().sort_index().to_dict(),
        )
    return found


def write(root: Path, bars: pd.DataFrame, source_events: pd.DataFrame, content: dict, limits: dict, acknowledged: list,
          *, captured: tuple[str, bytes, dict] | None, as_of: str, fetched: dict[str, str], failed: dict[str, dict] | None = None) -> dict:
    """Rebuild, write a candidate beside the staged dataset (keeping earlier captures), then swap it in."""
    staged = root / STAGED
    built_returns, built_events, flags = build_tables(bars, source_events, content, limits, acknowledged)
    lineage, base, captures = [], None, {}
    new = staged.with_name(staged.name + ".new")
    if new.exists():
        shutil.rmtree(new)
    if (staged / dataset.MANIFEST).exists():
        raw = (staged / dataset.MANIFEST).read_bytes()
        previous = json.loads(raw)
        dataset.verify_files(staged, previous)
        base, lineage, captures = common.digest(raw), [*previous.get("lineage", []), common.digest(raw)], dict(previous["captures"])
        if (staged / CAPTURES).exists():
            shutil.copytree(staged / CAPTURES, new / CAPTURES)
    (new / CAPTURES).mkdir(parents=True, exist_ok=True)
    if captured is not None:
        capture_id, packed, receipt = captured
        (new / receipt["file"]).write_bytes(packed)
        captures[capture_id] = receipt
    dataset.write_parquet(new / BARS, bars.reset_index(drop=True)[BAR_COLUMNS])
    dataset.write_parquet(new / SOURCE_EVENTS, source_events.reset_index(drop=True)[SOURCE_EVENT_COLUMNS])
    dataset.write_parquet(new / EVENTS, built_events[EVENT_COLUMNS])
    dataset.write_parquet(new / RETURNS, built_returns[RETURN_COLUMNS])
    (new / FLAGS).write_bytes(common.encoded(flags))
    manifest = dict(
        schema=SCHEMA,
        status="VERIFIED",
        as_of=as_of,
        built_at=common.now(),
        code_commit=common.code_version(),
        base_manifest_sha256=base,
        lineage=lineage,
        decisions=content,
        decisions_sha256=common.digest(common.encoded(content)),
        thresholds=limits,
        acknowledgements=acknowledged,
        histories=_summary(built_returns, content),
        rows=dict(bars=len(bars), source_events=len(source_events), events=len(built_events), returns=len(built_returns)),
        flags=dict(open=sum(f["status"] == "OPEN" for f in flags), reviewed=sum(f["status"] == "REVIEWED" for f in flags),
                   rules={r: sum(f["rule"] == r for f in flags) for r in sorted({f["rule"] for f in flags})}),
        fetches=fetched,
        failed=failed or {},
        captures=captures,
        files=dataset.inventory(new),
    )
    (new / dataset.MANIFEST).write_bytes(common.encoded(manifest))
    verify_folder(new)
    dataset.swap_in(new, staged)
    return manifest


def capture(root=None, *, now: datetime | None = None, refetch: bool = False, fetcher: alpaca.Fetcher | None = None,
            yahoo: YahooHistory | None = None, sleep=time.sleep) -> dict:
    """Fetch the segments not yet held (all with ``refetch``), rebuild and promote; nothing changes on failure.

    A segment the source has no prices for is recorded under ``failed`` in the manifest, left empty (so it is
    flagged ``SEGMENT_EMPTY``) and tried again at the next capture.
    """
    root = Path(root or settings.data()).resolve()
    now = now or datetime.now(timezone.utc)
    content, limits, acknowledged = decisions(), thresholds(), settings.reviews("history_acknowledgements")
    capture_config = content["capture"]
    wanted = fetches(content)
    staged = root / STAGED
    dataset.recover(staged)
    bars, source_events = read(root)
    held = {}
    if (staged / dataset.MANIFEST).exists():
        held = dict(json.loads((staged / dataset.MANIFEST).read_bytes()).get("fetches", {}))
    todo = [k for k in wanted if refetch or k not in held]
    capture_id = "history-" + now.strftime("%Y%m%dT%H%M%SZ")
    through = common.last_completed(now)
    session = alpaca.Session(fetcher or alpaca.fetch, sleep)
    yahoo_log: list = []
    new_bars, new_events, failed = [], [], {}
    for key in todo:
        segment = wanted[key]
        if segment["source"] == "alpaca":
            b, e = capture_alpaca(segment, key, capture_config, session, capture_id, sleep)
        else:
            try:
                b, e = capture_yahoo(segment, key, yahoo or yahoo_history, capture_id, through, yahoo_log)
            except SourceMissing as exc:
                failed[key] = dict(capture_id=capture_id, error=str(exc)[:300])
                continue
        new_bars.append(b)
        new_events.append(e)
    # Keep only the fetches the decisions still name; a refetched one is replaced.
    keep_bars = bars[bars.fetch.isin(wanted) & ~bars.fetch.isin(todo)]
    keep_events = source_events[source_events.fetch.isin(wanted) & ~source_events.fetch.isin(todo)]
    bars = pd.concat([keep_bars, *new_bars], ignore_index=True) if new_bars else keep_bars
    source_events = pd.concat([keep_events, *new_events], ignore_index=True) if new_events else keep_events
    fetched = {k: v for k, v in held.items() if k in wanted}
    fetched.update({k: capture_id for k in todo if k not in failed})
    captured = None
    if todo:
        entries = [dict(source="alpaca", **e) for e in session.log] + yahoo_log
        raw = b"".join(common.encoded(e) for e in entries)
        packed = gzip.compress(raw, mtime=0)
        receipt = dict(capture_id=capture_id, requested_at=entries[0]["requested_at"] if entries else common.now(), through=through,
                       requests=len(entries), fetches=[k for k in todo if k not in failed], failed=sorted(failed), file=f"{CAPTURES}/{capture_id}.jsonl.gz",
                       sha256=common.digest(packed), payload_sha256=common.digest(raw),
                       bars=int(sum(len(b) for b in new_bars)), events=int(sum(len(e) for e in new_events)))
        captured = (capture_id, packed, receipt)
    manifest = write(root, bars, source_events, content, limits, acknowledged, captured=captured, as_of=now.date().isoformat(),
                     fetched=fetched, failed=failed)
    return dict(manifest=manifest, receipt=captured[2] if captured else None)


def build(root=None, *, now: datetime | None = None) -> dict:
    """Rebuild from the held captures after a decision change; every named segment must already be held."""
    root = Path(root or settings.data()).resolve()
    now = now or datetime.now(timezone.utc)
    content, limits, acknowledged = decisions(), thresholds(), settings.reviews("history_acknowledgements")
    staged = root / STAGED
    dataset.recover(staged)
    previous = json.loads((staged / dataset.MANIFEST).read_bytes()) if (staged / dataset.MANIFEST).exists() else {}
    held, failed = previous.get("fetches", {}), previous.get("failed", {})
    missing = sorted(set(fetches(content)) - set(held) - set(failed))
    if missing:
        raise HistoryError("Segments not captured yet (run carina history capture): " + ", ".join(missing))
    bars, source_events = read(root)
    wanted = fetches(content)
    fetched = {k: v for k, v in held.items() if k in wanted}
    return write(root, bars[bars.fetch.isin(wanted)], source_events[source_events.fetch.isin(wanted)], content, limits, acknowledged,
                 captured=None, as_of=now.date().isoformat(), fetched=fetched, failed={k: v for k, v in failed.items() if k in wanted})


# --- Verify -------------------------------------------------------------------------


def verify_files(folder: Path) -> dict:
    manifest = json.loads((folder / dataset.MANIFEST).read_bytes())
    if manifest.get("schema") != SCHEMA or manifest.get("status") != "VERIFIED":
        raise HistoryError("Not a history manifest")
    dataset.verify_files(folder, manifest)
    return manifest


def verify_folder(folder: Path) -> dict:
    """Check hashes and captures, then rebuild from the held raw data and the recorded decisions."""
    manifest = verify_files(folder)
    files = {f"{CAPTURES}/{p.name}" for p in (folder / CAPTURES).iterdir()} if (folder / CAPTURES).exists() else set()
    if files != {r["file"] for r in manifest["captures"].values()}:
        raise HistoryError("History capture files do not match the manifest")
    for receipt in manifest["captures"].values():
        packed = (folder / receipt["file"]).read_bytes()
        if common.digest(packed) != receipt["sha256"] or common.digest(gzip.decompress(packed)) != receipt["payload_sha256"]:
            raise HistoryError("History capture hash mismatch: " + receipt["file"])
    bars, source_events = pd.read_parquet(folder / BARS), pd.read_parquet(folder / SOURCE_EVENTS)
    if set(bars.fetch) - set(manifest["fetches"]) or set(source_events.fetch) - set(manifest["fetches"]):
        raise HistoryError("History rows belong to a fetch the manifest does not list")
    content = check_decisions(manifest["decisions"])
    built_returns, built_events, flags = build_tables(bars, source_events, content, manifest["thresholds"], manifest["acknowledgements"])
    pd.testing.assert_frame_equal(pd.read_parquet(folder / RETURNS), built_returns[RETURN_COLUMNS], check_dtype=False)
    pd.testing.assert_frame_equal(pd.read_parquet(folder / EVENTS), built_events[EVENT_COLUMNS], check_dtype=False)
    if json.loads((folder / FLAGS).read_bytes()) != json.loads(common.encoded(flags)):
        raise HistoryError("History flags do not match a rebuild")
    return manifest


def verify(root=None) -> dict:
    root = Path(root or settings.data()).resolve()
    return verify_folder(root / STAGED)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="carina history", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    cap = sub.add_parser("capture", help="fetch segments not yet held, rebuild, promote")
    cap.add_argument("--refetch", action="store_true", help="fetch every segment again")
    sub.add_parser("build", help="rebuild from the held captures (no network)")
    sub.add_parser("verify", help="check files and captures, and rebuild to compare")
    args = parser.parse_args(argv)
    root = settings.data().resolve()
    try:
        if args.action == "verify":
            manifest = verify(root)
            result = dict(verified=True, histories=len(manifest["histories"]), rows=manifest["rows"], flags=manifest["flags"])
        elif args.action == "build":
            manifest = build(root)
            result = dict(built=True, histories=len(manifest["histories"]), rows=manifest["rows"], flags=manifest["flags"])
        else:
            out = capture(root, refetch=args.refetch)
            receipt = out["receipt"] or {}
            result = dict(capture_id=receipt.get("capture_id"), fetches=len(receipt.get("fetches", [])), requests=receipt.get("requests", 0),
                          rows=out["manifest"]["rows"], flags=out["manifest"]["flags"])
    except (RuntimeError, HistoryError) as exc:
        print(str(exc), flush=True)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0
