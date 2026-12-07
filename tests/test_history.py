import gzip
import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from carina import alpaca, cli, history, settings

NOW = datetime(2020, 3, 2, 23, 0, tzinfo=timezone.utc)
CAPTURE = dict(alpaca_feed="sip", alpaca_action_types=["cash_dividend", "forward_split", "spin_off"], action_lookahead_days=30,
               spin_off_child_days=5, min_interval_seconds=0)
LIMITS = dict(boundary_move=0.15, split_move=0.15)
KEY, SECRET = "PKTESTKEYID", "test-secret-value"


def seg(source, symbol, start, end):
    return dict(source=source, symbol=symbol, start=start, end=end)


def write_decisions(folder, histories, acknowledgements=()):
    folder.mkdir(exist_ok=True)
    (folder / "histories.json").write_text(json.dumps(dict(schema=history.DECISIONS_SCHEMA, capture=CAPTURE, histories=histories)))
    (folder / "thresholds.json").write_text(json.dumps(dict(schema="carina-thresholds-1.0", history=LIMITS)))
    (folder / "reviews.json").write_text(json.dumps(dict(schema="carina-reviews-1.0", history_acknowledgements=list(acknowledgements))))
    settings.configure(decisions=folder)


class Provider:
    """A fake market-data API. Prices are invented: each symbol has a base and rises 1 a session."""

    def __init__(self):
        self.calls, self.base, self.no_trades, self.actions = [], {"OLD": 30.0, "KID": 8.0}, set(), []

    def __call__(self, path, params):
        self.calls.append((path, dict(params)))
        symbol = params["symbols"]
        if path == "/v2/stocks/bars":
            end = pd.Timestamp(params["end"]).tz_convert("America/New_York").strftime("%Y-%m-%d")
            bars = []
            for i, day in enumerate(alpaca.sessions("2020-01-02", end)):
                if day < params["start"]:
                    continue
                close = self.base.get(symbol, 20.0) + i
                trades = 0 if (symbol, day) in self.no_trades else 10
                bars.append(dict(t=alpaca.session_start(day), o=close, h=close + 1, l=close - 1, c=close, v=trades * 100, n=trades, vw=close if trades else 0))
            body = dict(bars={symbol: bars} if bars else {}, next_page_token=None)
        else:
            found = {}
            for a in self.actions:
                if symbol in {a.get("symbol"), a.get("source_symbol")} and params["start"] <= a["process_date"] <= params["end"]:
                    found.setdefault(a["kind"], []).append({k: v for k, v in a.items() if k != "kind"})
            body = dict(corporate_actions=found, next_page_token=None)
        return 200, json.dumps(body).encode(), {}


def yahoo_csv(rows):
    """yfinance-style CSV: prices and dividends adjusted for every later split in the response."""
    frame = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume", "Dividends", "Stock Splits"])
    return frame.to_csv(index=False).encode()


class Yahoo:
    def __init__(self, csv):
        self.csv, self.calls = csv, []

    def __call__(self, symbol, start, end):
        self.calls.append((symbol, start, end))
        return self.csv, dict(symbol=symbol, currency="USD", longName="Invented Corp")


# Yahoo NEW: 2020-02-03..2020-02-07, then a 2-for-1 split on 2020-02-06. Its raw closes are
# 80, 81, 82 (before) and 41.5, 42 (after), so Yahoo writes 40, 40.5, 41, 41.5, 42.
YAHOO_ROWS = [
    ["2020-02-03 00:00:00-05:00", 40, 40, 40, 40.0, 2000, 0, 0],
    ["2020-02-04 00:00:00-05:00", 40.5, 40.5, 40.5, 40.5, 2000, 0.5, 0],
    ["2020-02-05 00:00:00-05:00", 41, 41, 41, 41.0, 2000, 0, 0],
    ["2020-02-06 00:00:00-05:00", 41.5, 41.5, 41.5, 41.5, 1000, 0, 2.0],
    ["2020-02-07 00:00:00-05:00", 42, 42, 42, 42.0, 1000, 0, 0],
]


@pytest.fixture()
def keys(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", KEY)
    monkeypatch.setenv("APCA_API_SECRET_KEY", SECRET)


def test_decisions_are_checked():
    base = dict(schema=history.DECISIONS_SCHEMA, capture=CAPTURE)
    good = dict(id="h1", segments=[seg("alpaca", "OLD", "2020-01-02", "2020-01-31")])
    assert history.check_decisions(dict(base, histories=[good]))
    bad = [
        dict(id="h1", segments=[seg("alpaca", "OLD", "2020-01-02", "2020-01-31"), seg("yahoo", "NEW", "2020-01-31", "2020-02-07")]),
        dict(id="h1", segments=[seg("other", "OLD", "2020-01-02", "2020-01-31")]),
        dict(id="h1", segments=[seg("alpaca", "OLD", "2020-01-31", "2020-01-02")]),
        dict(good, event_changes=[dict(source="alpaca", symbol="OLD", session_date="2020-01-10", kind="dividend", action="rebook", to_kind="split")]),
        dict(good, reason="not allowed"),
    ]
    for item in bad:
        with pytest.raises(history.HistoryError):
            history.check_decisions(dict(base, histories=[item]))
    with pytest.raises(history.HistoryError):
        history.check_decisions(dict(base, histories=[good, good]))


def test_yahoo_prices_are_unadjusted_for_later_splits():
    bars, events = history.parse_yahoo(yahoo_csv(YAHOO_ROWS), seg("yahoo", "NEW", "2020-02-03", "2020-02-07"), "k", "c1")
    assert bars.close.tolist() == [80.0, 81.0, 82.0, 41.5, 42.0]
    assert bars.volume.tolist() == [1000, 1000, 1000, 1000, 1000]
    assert events[["session_date", "kind", "value"]].values.tolist() == [["2020-02-04", "dividend", 1.0], ["2020-02-06", "split", 2.0]]
    # A segment keeps only its own sessions, but later splits in the response still count.
    bars, events = history.parse_yahoo(yahoo_csv(YAHOO_ROWS), seg("yahoo", "NEW", "2020-02-03", "2020-02-04"), "k", "c1")
    assert bars.close.tolist() == [80.0, 81.0] and events.kind.tolist() == ["dividend"]


def frames(bars, events=()):
    b = pd.DataFrame([dict(fetch=f, source=s, symbol=y, session_date=d, open=c, high=c, low=c, close=c, volume=100, trade_count=t, capture_id="c1")
                      for f, s, y, d, c, t in bars], columns=history.BAR_COLUMNS)
    e = pd.DataFrame([dict(fetch=f, source=s, symbol=y, session_date=d, kind=k, value=v, detail="", capture_id="c1") for f, s, y, d, k, v in events],
                     columns=history.SOURCE_EVENT_COLUMNS)
    return b, e


def content(*histories):
    return dict(schema=history.DECISIONS_SCHEMA, capture=CAPTURE, histories=list(histories))


def test_segments_stitch_and_later_events_adjust_earlier_ones():
    a, y = seg("alpaca", "OLD", "2020-01-02", "2020-01-06"), seg("yahoo", "NEW", "2020-01-07", "2020-01-09")
    ka, ky = history.fetch_key(a), history.fetch_key(y)
    bars, events = frames(
        [(ka, "alpaca", "OLD", "2020-01-02", 100.0, 5), (ka, "alpaca", "OLD", "2020-01-03", 101.0, 5), (ka, "alpaca", "OLD", "2020-01-06", 102.0, 0),
         (ky, "yahoo", "NEW", "2020-01-07", 101.5, -1), (ky, "yahoo", "NEW", "2020-01-08", 51.0, -1), (ky, "yahoo", "NEW", "2020-01-09", 52.0, -1)],
        [(ky, "yahoo", "NEW", "2020-01-08", "split", 2.0), (ka, "alpaca", "OLD", "2020-01-03", "dividend", 1.0)])
    returns, merged, flags = history.build_tables(bars, events, content(dict(id="h1", segments=[a, y])), LIMITS)
    # The no-trade bar of 2020-01-06 is dropped; the next session uses the stitched previous close.
    assert returns.session_date.tolist() == ["2020-01-02", "2020-01-03", "2020-01-07", "2020-01-08", "2020-01-09"]
    assert returns.symbol.tolist() == ["OLD", "OLD", "NEW", "NEW", "NEW"]
    assert returns.cross_source_return.tolist() == [False, False, True, False, False]
    assert returns.split_adjusted_close.tolist()[:3] == [50.0, 50.5, 50.75]
    assert returns.total_return.round(6).tolist()[1] == round(102.0 / 100.0 - 1, 6)
    assert merged.kind.tolist() == ["dividend", "split"] and flags == []


def test_a_break_between_segments_is_flagged_and_can_be_acknowledged():
    a, y = seg("alpaca", "OLD", "2020-01-02", "2020-01-03"), seg("alpaca", "OTHER", "2020-01-06", "2020-01-07")
    ka, ky = history.fetch_key(a), history.fetch_key(y)
    bars, events = frames([(ka, "alpaca", "OLD", "2020-01-02", 10.0, 5), (ka, "alpaca", "OLD", "2020-01-03", 10.0, 5),
                           (ky, "alpaca", "OTHER", "2020-01-06", 30.0, 5), (ky, "alpaca", "OTHER", "2020-01-07", 30.0, 5)])
    decided = content(dict(id="h1", segments=[a, y]))
    _, _, flags = history.build_tables(bars, events, decided, LIMITS)
    assert [(f["rule"], f["session_date"], f["status"]) for f in flags] == [("SEGMENT_BREAK", "2020-01-06", "OPEN")]
    assert flags[0]["evidence"]["previous_symbol"] == "OLD" and flags[0]["evidence"]["move"] == pytest.approx(2.0)
    ack = dict(flag_id=flags[0]["id"], evidence_sha256=flags[0]["evidence_sha256"], rationale="invented")
    _, _, flags = history.build_tables(bars, events, decided, LIMITS, [ack])
    assert flags[0]["status"] == "REVIEWED"
    _, _, flags = history.build_tables(bars, events, decided, LIMITS, [dict(ack, evidence_sha256="0" * 64)])
    assert flags[0]["status"] == "OPEN"


def test_event_changes_rebook_or_refuse_exactly_one_event():
    a = seg("alpaca", "OLD", "2020-01-02", "2020-01-07")
    k = history.fetch_key(a)
    bars, events = frames([(k, "alpaca", "OLD", d, c, 5) for d, c in [("2020-01-02", 20.0), ("2020-01-03", 20.0), ("2020-01-06", 10.0), ("2020-01-07", 10.0)]],
                          [(k, "alpaca", "OLD", "2020-01-03", "dividend", 3.0), (k, "alpaca", "OLD", "2020-01-06", "split", 2.0)])
    item = dict(id="h1", segments=[a])
    returns, _, flags = history.build_tables(bars, events, content(item), LIMITS)
    assert [f["rule"] for f in flags] == []
    rebook = dict(source="alpaca", symbol="OLD", session_date="2020-01-03", kind="dividend", action="rebook", to_kind="distribution")
    returns, merged, _ = history.build_tables(bars, events, content(dict(item, event_changes=[rebook])), LIMITS)
    assert merged.set_index("session_date").loc["2020-01-03", "change"] == "rebooked from dividend"
    assert returns.set_index("session_date").price_return["2020-01-03"] == pytest.approx(23.0 / 20.0 - 1)
    refuse = dict(source="alpaca", symbol="OLD", session_date="2020-01-06", kind="split", action="refuse")
    returns, merged, _ = history.build_tables(bars, events, content(dict(item, event_changes=[refuse])), LIMITS)
    assert "split" not in set(merged.kind) and returns.price_return.iloc[2] == pytest.approx(-0.5)
    with pytest.raises(history.HistoryError, match="matches 0 events"):
        history.build_tables(bars, events, content(dict(item, event_changes=[dict(refuse, session_date="2020-01-07")])), LIMITS)


def test_a_split_the_closes_do_not_show_is_flagged():
    a = seg("yahoo", "OLD", "2020-01-02", "2020-01-06")
    k = history.fetch_key(a)
    bars, events = frames([(k, "yahoo", "OLD", d, 20.0, -1) for d in ("2020-01-02", "2020-01-03", "2020-01-06")],
                          [(k, "yahoo", "OLD", "2020-01-03", "split", 1.25)])
    _, _, flags = history.build_tables(bars, events, content(dict(id="h1", segments=[a])), LIMITS)
    assert [(f["rule"], f["session_date"]) for f in flags] == [("UNCONFIRMED_SPLIT", "2020-01-03")]


def test_capture_build_and_verify(tmp_path, keys):
    provider = Provider()
    provider.no_trades.add(("OLD", "2020-01-06"))
    provider.actions = [
        dict(kind="cash_dividends", id="d1", symbol="OLD", ex_date="2020-01-15", record_date="2020-01-16", payable_date="2020-01-30",
             process_date="2020-01-30", rate=0.4),
        dict(kind="spin_offs", id="s1", source_symbol="OLD", new_symbol="KID", ex_date="2020-01-21", process_date="2020-01-21",
             source_rate=1, new_rate=0.5),
    ]
    yahoo = Yahoo(yahoo_csv(YAHOO_ROWS))
    a, y = seg("alpaca", "OLD", "2020-01-02", "2020-01-31"), seg("yahoo", "NEW", "2020-02-03", "2020-02-07")
    decided = tmp_path / "decisions"
    write_decisions(decided, [dict(id="security:invented", cik=1, name="Invented Corp", segments=[a, y], evidence="invented")])
    out = history.capture(tmp_path, now=NOW, fetcher=provider, yahoo=yahoo, sleep=lambda s: None)
    manifest = out["manifest"]
    assert out["receipt"]["fetches"] == [history.fetch_key(a), history.fetch_key(y)]
    assert manifest["histories"]["security:invented"]["sessions"] == 20 + 5  # 21 January sessions less the no-trade bar, plus February
    events = pd.read_parquet(tmp_path / history.STAGED / history.EVENTS)
    distribution = events[events.kind.eq("distribution")]
    assert distribution.session_date.tolist() == ["2020-01-21"] and distribution.value.tolist() == [0.5 * (8.0 + 12)]
    assert sorted(events.kind) == ["distribution", "dividend", "dividend", "split"]
    flags = json.loads((tmp_path / history.STAGED / history.FLAGS).read_bytes())
    assert [f["rule"] for f in flags] == ["SEGMENT_BREAK"]  # Alpaca ends at 50, Yahoo starts at 80
    captured = gzip.decompress((tmp_path / history.STAGED / out["receipt"]["file"]).read_bytes())
    assert SECRET.encode() not in captured and KEY.encode() not in captured
    history.verify(tmp_path)

    # Nothing new to fetch: no requests, the same returns.
    before = len(provider.calls)
    again = history.capture(tmp_path, now=NOW, fetcher=provider, yahoo=yahoo, sleep=lambda s: None)
    assert again["receipt"] is None and len(provider.calls) == before and len(yahoo.calls) == 1

    # A decision change rebuilds without the network; a segment not held is refused.
    write_decisions(decided, [dict(id="security:invented", segments=[a, y])], [dict(flag_id=flags[0]["id"], evidence_sha256=flags[0]["evidence_sha256"], rationale="invented")])
    rebuilt = history.build(tmp_path, now=NOW)
    assert rebuilt["flags"] == dict(open=0, reviewed=1, rules={"SEGMENT_BREAK": 1}) and len(rebuilt["captures"]) == 1
    write_decisions(decided, [dict(id="security:invented", segments=[a, seg("yahoo", "NEW", "2020-02-03", "2020-02-06")])])
    with pytest.raises(history.HistoryError, match="not captured"):
        history.build(tmp_path, now=NOW)

    # A tampered table fails verification.
    path = tmp_path / history.STAGED / history.RETURNS
    frame = pd.read_parquet(path)
    frame.loc[0, "close"] = 1.0
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError):
        history.verify(tmp_path)


def test_an_unvalued_spin_off_is_left_out_and_flagged(tmp_path, keys):
    provider = Provider()
    provider.no_trades.add(("KID", "2020-01-21"))
    provider.actions = [dict(kind="spin_offs", id="s1", source_symbol="OLD", new_symbol="KID", ex_date="2020-01-21", process_date="2020-01-21",
                             source_rate=1, new_rate=0.5)]
    write_decisions(tmp_path / "decisions", [dict(id="h1", segments=[seg("alpaca", "OLD", "2020-01-02", "2020-01-31")])])
    manifest = history.capture(tmp_path, now=NOW, fetcher=provider, yahoo=Yahoo(b""), sleep=lambda s: None)["manifest"]
    assert manifest["flags"]["rules"] == {"UNVALUED_DISTRIBUTION": 1}
    assert "distribution" not in set(pd.read_parquet(tmp_path / history.STAGED / history.EVENTS).kind)


def test_a_one_session_segment_is_captured(tmp_path, keys):
    one = seg("alpaca", "OLD", "2020-01-31", "2020-01-31")
    write_decisions(tmp_path / "decisions", [dict(id="h1", segments=[seg("alpaca", "OLD", "2020-01-02", "2020-01-29"), one])])
    history.capture(tmp_path, now=NOW, fetcher=Provider(), yahoo=Yahoo(b""), sleep=lambda s: None)
    returns = pd.read_parquet(tmp_path / history.STAGED / history.RETURNS)
    assert returns.session_date.max() == "2020-01-31" and "2020-01-30" not in set(returns.session_date)


def test_a_yahoo_symbol_without_prices_is_flagged_and_retried(tmp_path, keys):
    class Missing(Yahoo):
        def __call__(self, symbol, start, end):
            self.calls.append((symbol, start, end))
            raise history.SourceMissing(f"Yahoo {symbol}: possibly delisted")

    a, y = seg("alpaca", "OLD", "2020-01-02", "2020-01-31"), seg("yahoo", "NEW", "2020-02-03", "2020-02-07")
    write_decisions(tmp_path / "decisions", [dict(id="h1", segments=[a, y])])
    out = history.capture(tmp_path, now=NOW, fetcher=Provider(), yahoo=Missing(b""), sleep=lambda s: None)
    manifest = out["manifest"]
    assert list(manifest["failed"]) == [history.fetch_key(y)] and list(manifest["fetches"]) == [history.fetch_key(a)]
    assert out["receipt"]["failed"] == [history.fetch_key(y)] and manifest["flags"]["rules"] == {"SEGMENT_EMPTY": 1}
    history.verify(tmp_path)
    assert history.build(tmp_path, now=NOW)["failed"] == manifest["failed"]  # no network: the failed segment stays failed
    # The next capture asks again, and only for the failed segment.
    yahoo = Yahoo(yahoo_csv(YAHOO_ROWS))
    again = history.capture(tmp_path, now=NOW, fetcher=Provider(), yahoo=yahoo, sleep=lambda s: None)
    assert yahoo.calls and again["receipt"]["fetches"] == [history.fetch_key(y)] and again["manifest"]["failed"] == {}
    assert again["manifest"]["flags"]["rules"] == {"SEGMENT_BREAK": 1}


def test_cli_verify(tmp_path, keys, capsys):
    write_decisions(tmp_path / "decisions", [dict(id="h1", segments=[seg("alpaca", "OLD", "2020-01-02", "2020-01-10")])])
    history.capture(tmp_path, now=NOW, fetcher=Provider(), yahoo=Yahoo(b""), sleep=lambda s: None)
    assert cli.main(["--data", str(tmp_path), "--decisions", str(tmp_path / "decisions"), "history", "verify"]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["verified"] is True
