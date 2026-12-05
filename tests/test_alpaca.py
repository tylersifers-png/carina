import gzip
import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from carina import alpaca, cli, settings

START = "2026-11-23"
FIRST_NOW = datetime(2026, 12, 4, 23, 0, tzinfo=timezone.utc)  # Friday, 18:00 in New York
NEXT_NOW = datetime(2026, 12, 8, 23, 0, tzinfo=timezone.utc)  # Tuesday
CONFIG = dict(feed="sip", bars_start=START, corporate_actions_start="2016-01-01", overlap_sessions=2,
              action_lookback_days=30, action_lookahead_days=90, corporate_action_types=["cash_dividend", "forward_split"])
KEY, SECRET = "PKTESTKEYID", "test-secret-value"


@pytest.fixture()
def decisions(tmp_path, monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", KEY)
    monkeypatch.setenv("APCA_API_SECRET_KEY", SECRET)
    return write_collection(tmp_path, ["AAA", "BRK-B"])


def write_collection(tmp_path, companies, inactive=()):
    folder = tmp_path / "decisions"
    folder.mkdir(exist_ok=True)
    rows = [dict(symbol=s, issuer_cik=i + 1, name=s, sector="X", accounting_profile="operating_company", requested_start="2016-01-01",
                 **({"market_refresh_active": False} if s in inactive else {})) for i, s in enumerate(companies)]
    benchmarks = [dict(symbol="^IDX", name="An index", requested_start=START), dict(symbol="ETF", name="A fund", requested_start=START)]
    (folder / "collection.json").write_text(json.dumps(dict(schema="carina-collection-1.0", companies=rows, benchmarks=benchmarks, alpaca_reference=CONFIG)))
    settings.configure(decisions=folder)
    return folder


class Provider:
    """A fake market-data API: bars for every session, a few corporate actions, small pages."""

    def __init__(self, page=7):
        self.page, self.calls, self.override, self.skip, self.extra, self.errors = page, [], {}, set(), {}, []
        self.actions = [
            dict(kind="cash_dividends", id="div-1", symbol="AAA", ex_date="2026-11-25", process_date="2026-12-10", rate=0.25),
            dict(kind="forward_splits", id="split-1", symbol="BRK.B", ex_date="2020-08-31", process_date="2020-08-31", old_rate=1, new_rate=4),
            # A name change names both symbols, so it comes back for each.
            dict(kind="name_changes", id="name-1", old_symbol="OLD", new_symbol="AAA", process_date="2019-05-01"),
        ]

    def bar(self, symbol, day, i):
        close = 100.0 + i + (10 if symbol == "ETF" else 0)
        bar = dict(t=alpaca.session_start(day), o=close - 0.5, h=close + 1, l=close - 1, c=close, v=1000 + i, n=10 + i, vw=close)
        return {**bar, **self.override.get((symbol, day), {})}

    def __call__(self, path, params):
        self.calls.append((path, dict(params)))
        if self.errors:
            return self.errors.pop(0)
        if path == "/v2/stocks/bars":
            end = pd.Timestamp(params["end"]).tz_convert("America/New_York").strftime("%Y-%m-%d")
            rows = [(s, day, i) for s in params["symbols"].split(",") if s not in self.skip
                    for i, day in enumerate(alpaca.sessions(START, end)) if day >= params["start"]]
            rows += self.extra.get("bars", [])
        else:
            wanted = set(params["symbols"].split(","))
            rows = [a for a in self.actions if wanted & {a.get("symbol"), a.get("old_symbol"), a.get("new_symbol")} and params["start"] <= a["process_date"] <= params["end"]]
        offset = int(params.get("page_token", 0))
        chunk, following = rows[offset:offset + self.page], offset + self.page
        token = str(following) if following < len(rows) else None
        if path == "/v2/stocks/bars":
            body = dict(bars={}, next_page_token=token)
            for symbol, day, i in chunk:
                body["bars"].setdefault(symbol, []).append(self.bar(symbol, day, i))
        else:
            body = dict(corporate_actions={}, next_page_token=token)
            for action in chunk:
                body["corporate_actions"].setdefault(action["kind"], []).append({k: v for k, v in action.items() if k != "kind"})
        return 200, json.dumps(body).encode(), {"X-RateLimit-Remaining": "199"}


def sleeps():
    found = []
    return found, found.append


def test_the_plan_reads_its_section_and_maps_share_classes(decisions, tmp_path):
    planned = alpaca.plan()
    assert planned["symbols"] == ["AAA", "BRK-B", "ETF"]  # the index is not a listed security
    assert alpaca.provider_symbol("BRK-B") == "BRK.B"
    write_collection(tmp_path, ["AAA", "BRK-B"], inactive=("AAA",))
    assert alpaca.plan()["symbols"] == ["BRK-B", "ETF"]
    content = json.loads((decisions / "collection.json").read_text())
    del content["alpaca_reference"]["feed"]
    with pytest.raises(ValueError, match="alpaca_reference"):
        alpaca.plan(content)


def test_a_capture_waits_for_the_close_and_ends_at_the_session_stamp():
    assert alpaca.ready_session(datetime(2026, 12, 4, 21, 10, tzinfo=timezone.utc)) == "2026-12-03"  # 16:10 New York
    assert alpaca.ready_session(datetime(2026, 12, 4, 21, 20, tzinfo=timezone.utc)) == "2026-12-04"
    assert alpaca.session_start("2026-12-04") == "2026-12-04T05:00:00Z"
    assert alpaca.session_start("2026-07-02") == "2026-07-02T04:00:00Z"


def test_a_first_capture_backfills_bars_and_actions_and_keeps_every_response(tmp_path, decisions):
    provider = Provider()
    result = alpaca.capture(tmp_path, now=FIRST_NOW, fetcher=provider)
    receipt, manifest = result["receipt"], result["manifest"]
    assert manifest["through"] == "2026-12-04" and manifest["schema"] == alpaca.SCHEMA
    assert manifest["series"]["BRK-B"] == dict(first=START, last="2026-12-04", sessions=9, gaps=0)  # Thanksgiving is closed
    bar_calls = [p for path, p in provider.calls if path == "/v2/stocks/bars"]
    assert bar_calls[0]["symbols"] == "AAA,BRK.B,ETF" and bar_calls[0]["end"] == "2026-12-04T05:00:00Z" and bar_calls[0]["adjustment"] == "raw"
    assert len(bar_calls) == 4 and receipt["requests"] == 5  # 27 bars in pages of 7, then one page of actions
    bars, actions = alpaca.current(tmp_path)
    assert len(bars) == 27 and set(bars.provider_symbol) == {"AAA", "BRK.B", "ETF"}
    assert set(actions.action_id) == {"div-1", "split-1", "name-1"} and receipt["actions_added"] == 3 and receipt["actions_revised"] == 0
    assert actions.set_index("action_id").loc["split-1", "symbol"] == "BRK-B" and actions.set_index("action_id").loc["name-1", "symbol"] == "AAA"
    packed = (tmp_path / alpaca.STAGED / receipt["file"]).read_bytes()
    lines = [json.loads(line) for line in gzip.decompress(packed).splitlines()]
    assert len(lines) == 5 and all(line["status"] == 200 for line in lines)
    assert KEY.encode() not in gzip.decompress(packed) and SECRET.encode() not in gzip.decompress(packed)
    assert alpaca.verify(tmp_path)["captures"] == {receipt["capture_id"]: receipt}


def test_a_later_capture_overlaps_records_revisions_and_backfills_a_new_symbol(tmp_path, decisions):
    provider = Provider(page=1000)
    first = alpaca.capture(tmp_path, now=FIRST_NOW, fetcher=provider)
    provider.calls.clear()
    provider.override[("AAA", "2026-12-03")] = dict(c=150.0, h=151.0)  # the provider corrects a recent bar
    write_collection(tmp_path, ["AAA", "BRK-B", "NEW"])
    second = alpaca.capture(tmp_path, now=NEXT_NOW, fetcher=provider)["receipt"]
    starts = {p["start"]: p["symbols"] for path, p in provider.calls if path == "/v2/stocks/bars"}
    assert starts == {"2026-12-02": "AAA,BRK.B,ETF", START: "NEW"}  # two sessions before the latest stored bar
    action_starts = {p["start"]: p["symbols"] for path, p in provider.calls if path == "/v1/corporate-actions"}
    assert action_starts == {"2026-11-08": "AAA,BRK.B,ETF", "2016-01-01": "NEW"}
    assert second["bars_added"] == 3 * 2 + 11 and second["bars_revised"] == 1 and second["actions_added"] == 0
    bars, _ = alpaca.read(tmp_path)
    history = bars[(bars.symbol == "AAA") & (bars.session_date == "2026-12-03")]
    assert list(history.close) == [107.0, 150.0] and list(history.realtime_end) == ["2026-12-08", ""]
    manifest = alpaca.verify(tmp_path)
    assert len(manifest["captures"]) == 2 and len(manifest["lineage"]) == 1 and first["receipt"]["capture_id"] in manifest["captures"]


def test_an_invalid_response_changes_nothing(tmp_path, decisions):
    provider = Provider(page=1000)
    alpaca.capture(tmp_path, now=FIRST_NOW, fetcher=provider)
    before = (tmp_path / alpaca.STAGED / "manifest.json").read_bytes()
    provider.override[("ETF", "2026-12-07")] = dict(l=500.0)  # low above the close
    with pytest.raises(ValueError, match="Invalid Alpaca bars"):
        alpaca.capture(tmp_path, now=NEXT_NOW, fetcher=provider)
    assert (tmp_path / alpaca.STAGED / "manifest.json").read_bytes() == before
    provider.override.clear()
    provider.extra["bars"] = [("ZZZ", "2026-12-07", 0)]
    with pytest.raises(ValueError, match="unrequested symbol"):
        alpaca.capture(tmp_path, now=NEXT_NOW, fetcher=provider)
    assert (tmp_path / alpaca.STAGED / "manifest.json").read_bytes() == before


def test_recent_data_refusal_is_reported_and_rate_limits_are_retried(tmp_path, decisions):
    provider = Provider(page=1000)
    provider.errors = [(403, b'{"message":"subscription does not permit querying recent SIP data"}', {})]
    with pytest.raises(RuntimeError, match="SOURCE_NOT_READY"):
        alpaca.capture(tmp_path, now=FIRST_NOW, fetcher=provider)
    assert not (tmp_path / alpaca.STAGED).exists()
    provider.errors = [(429, b"slow down", {}), (503, b"busy", {})]
    waited, sleep = sleeps()
    receipt = alpaca.capture(tmp_path, now=FIRST_NOW, fetcher=provider, sleep=sleep)["receipt"]
    assert len(waited) == 2 and receipt["requests"] == 4  # two refused attempts are kept with the rest


def test_a_symbol_without_bars_is_reported_and_a_session_without_trades_is_kept(tmp_path, decisions):
    provider = Provider(page=1000)
    provider.skip.add("ETF")
    provider.override[("AAA", "2026-12-01")] = dict(o=105.0, h=105.0, l=105.0, c=105.0, v=0, n=0, vw=0.0)
    receipt = alpaca.capture(tmp_path, now=FIRST_NOW, fetcher=provider)["receipt"]
    assert receipt["symbols_without_bars"] == ["ETF"]
    bars, _ = alpaca.current(tmp_path)
    assert bars.set_index(["symbol", "session_date"]).loc[("AAA", "2026-12-01"), "trade_count"] == 0


def test_verify_catches_a_changed_capture(tmp_path, decisions):
    receipt = alpaca.capture(tmp_path, now=FIRST_NOW, fetcher=Provider(page=1000))["receipt"]
    path = tmp_path / alpaca.STAGED / receipt["file"]
    path.write_bytes(gzip.compress(b"{}\n", mtime=0))
    with pytest.raises(ValueError):
        alpaca.verify(tmp_path)


def test_the_command_needs_credentials(tmp_path, decisions, monkeypatch, capsys):
    monkeypatch.delenv("APCA_API_SECRET_KEY")
    assert cli.main(["--data", str(tmp_path), "--decisions", str(decisions), "alpaca", "capture"]) == 1
    assert "APCA_API_KEY_ID and APCA_API_SECRET_KEY" in capsys.readouterr().out


def test_an_action_naming_two_collected_symbols_is_kept_once(tmp_path, decisions, monkeypatch):
    monkeypatch.setattr(alpaca, "SYMBOLS_PER_REQUEST", 1)
    provider = Provider(page=1000)
    provider.actions.append(dict(kind="name_changes", id="name-2", old_symbol="ETF", new_symbol="AAA", process_date="2024-01-02"))
    receipt = alpaca.capture(tmp_path, now=FIRST_NOW, fetcher=provider)["receipt"]
    action_calls = [p["symbols"] for path, p in provider.calls if path == "/v1/corporate-actions"]
    assert action_calls == ["AAA", "BRK.B", "ETF"] and receipt["actions_revised"] == 0
    _, actions = alpaca.current(tmp_path)
    assert actions.action_id.tolist().count("name-2") == 1 and actions.set_index("action_id").loc["name-2", "symbol"] == "AAA"
