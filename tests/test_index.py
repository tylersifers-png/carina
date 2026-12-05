import json

import pandas as pd
import pytest

from carina import common as sec, dataset, index, settings, sync

START, THROUGH = "2026-11-23", "2026-12-04"
NEXT = "2026-12-07"


@pytest.fixture()
def decisions(tmp_path):
    folder = tmp_path / "decisions"
    folder.mkdir()
    rows = [
        dict(symbol="^IDX", name="An index", requested_start=START),
        dict(symbol="ETF", name="A fund", requested_start=START),
    ]
    (folder / "collection.json").write_text(json.dumps(dict(schema="carina-collection-1.0", companies=[], benchmarks=rows)))
    settings.configure(decisions=folder)
    return folder


def bars(symbol, through=THROUGH, *, base=100.0, drop=(), bad=(), adjust=1.0, bump=()):
    days = [d for d in index.sessions(START, through) if d not in drop]
    rows = []
    for i, day in enumerate(days):
        close = base + i
        open_ = close - 0.5 + (1.0 if day in bump else 0.0)
        high, low = close + 1.0 + (1.0 if day in bump else 0.0), close - 1.0
        if day in bad:
            low = -1.0
        rows.append(dict(Date=day + " 00:00:00-05:00", Open=open_, High=high, Low=low, Close=close, **{"Adj Close": close * adjust}, Volume=1000 + i, Dividends=0.0, **{"Stock Splits": 0.0}))
    return pd.DataFrame(rows).to_csv(index=False).encode()


def fetcher(responses):
    calls = []

    def fetch(symbol, start, root, through):
        calls.append((symbol, start, through))
        body = responses[symbol]
        if isinstance(body, Exception):
            raise body
        raw = body(through) if callable(body) else body
        return raw, dict(symbol=symbol, sha256=sec.digest(raw), requested_start=start, last_session=through)

    fetch.calls = calls
    return fetch


def test_a_first_refresh_builds_the_dataset_with_receipts(tmp_path, decisions):
    fetch = fetcher({"^IDX": bars("^IDX"), "ETF": bars("ETF", base=50.0)})
    manifest = index.refresh(tmp_path, through=THROUGH, as_of="2026-12-04", fetcher=fetch)
    assert manifest["schema"] == index.SCHEMA and manifest["failures"] == {}
    assert manifest["series"]["^IDX"] == dict(first=START, last=THROUGH, sessions=9)  # Thanksgiving is closed
    assert set(manifest["receipts"]) == {"^IDX", "ETF"} and manifest["lineage"] == []
    now = index.current(tmp_path)
    assert list(now.columns) == [*index.KEY, *index.FIELDS] and len(now) == 18
    assert index.verify(tmp_path)["current_rows"] == 18


def test_new_sessions_are_added_and_revisions_are_kept(tmp_path, decisions):
    index.refresh(tmp_path, through=THROUGH, as_of="2026-12-04", fetcher=fetcher({"^IDX": bars("^IDX"), "ETF": bars("ETF")}))
    # a dividend re-adjusts the fund's whole history; the index's raw open of one day is corrected
    later = fetcher({"^IDX": bars("^IDX", NEXT, bump=("2026-12-01",)), "ETF": bars("ETF", NEXT, adjust=0.99)})
    manifest = index.refresh(tmp_path, through=NEXT, as_of="2026-12-07", fetcher=later)
    assert manifest["series"]["ETF"]["last"] == NEXT and len(manifest["lineage"]) == 1
    table = index.read(tmp_path)
    etf = table[table.symbol.eq("ETF")]
    assert len(etf) == 9 + 9 + 1  # nine closed, nine reopened, one added
    old = etf[etf.session_date.eq("2026-12-01")].sort_values("realtime_start")
    assert old.realtime_end.tolist() == ["2026-12-07", ""] and old["Adj Close"].iloc[1] == pytest.approx(old["Adj Close"].iloc[0] * 0.99)
    current = index.current(tmp_path).set_index(index.KEY)
    assert current.loc[("^IDX", "2026-12-01"), "Open"] == current.loc[("^IDX", "2026-12-01"), "Close"] + 0.5


def test_the_change_counts_separate_raw_revisions(tmp_path, decisions, capsys):
    index.refresh(tmp_path, through=THROUGH, as_of="2026-12-04", fetcher=fetcher({"^IDX": bars("^IDX"), "ETF": bars("ETF")}))
    capsys.readouterr()
    index.refresh(tmp_path, through=NEXT, as_of="2026-12-07", fetcher=fetcher({"^IDX": bars("^IDX", NEXT, bump=("2026-12-01",)), "ETF": bars("ETF", NEXT, adjust=0.99)}))
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("INDEX_CHANGES="))
    changes = json.loads(line.split("=", 1)[1])
    assert changes["^IDX"] == dict(added=1, revised=1, revised_raw=1, first_raw_revision="2026-12-01")
    assert changes["ETF"] == dict(added=1, revised=9, revised_raw=0)


def test_adjusted_close_noise_is_not_a_revision(tmp_path, decisions, capsys):
    index.refresh(tmp_path, through=THROUGH, as_of="2026-12-04", fetcher=fetcher({"^IDX": bars("^IDX"), "ETF": bars("ETF")}))
    before = index.read(tmp_path)
    capsys.readouterr()
    # the provider's per-request recomputation: about one part in a million
    index.refresh(tmp_path, through=THROUGH, as_of="2026-12-05", fetcher=fetcher({"^IDX": bars("^IDX"), "ETF": bars("ETF", adjust=1 + 1.3e-6)}))
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("INDEX_CHANGES="))
    assert json.loads(line.split("=", 1)[1])["ETF"] == dict(added=0, revised=0, revised_raw=0)
    pd.testing.assert_frame_equal(index.read(tmp_path), before)  # the stored values stand
    # a real adjustment (a dividend) is recorded, and the raw prices are still compared exactly
    index.refresh(tmp_path, through=THROUGH, as_of="2026-12-06", fetcher=fetcher({"^IDX": bars("^IDX", base=100.0000001), "ETF": bars("ETF", adjust=0.997)}))
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("INDEX_CHANGES="))
    changes = json.loads(line.split("=", 1)[1])
    sessions = len(index.sessions(START, THROUGH))
    assert changes["ETF"]["revised"] == sessions and changes["ETF"]["revised_raw"] == 0
    assert changes["^IDX"]["revised_raw"] == sessions


def test_an_unchanged_refresh_adds_nothing(tmp_path, decisions):
    responses = {"^IDX": bars("^IDX"), "ETF": bars("ETF")}
    index.refresh(tmp_path, through=THROUGH, as_of="2026-12-04", fetcher=fetcher(responses))
    before = index.read(tmp_path)
    index.refresh(tmp_path, through=THROUGH, as_of="2026-12-05", fetcher=fetcher(responses))
    pd.testing.assert_frame_equal(index.read(tmp_path), before)


def test_one_failed_series_keeps_its_rows_and_does_not_stop_the_others(tmp_path, decisions):
    index.refresh(tmp_path, through=THROUGH, as_of="2026-12-04", fetcher=fetcher({"^IDX": bars("^IDX"), "ETF": bars("ETF")}))
    failing = {
        "^IDX": bars("^IDX", NEXT),
        "ETF": bars("ETF", NEXT, drop=("2026-12-02",)),  # a missing session
    }
    manifest = index.refresh(tmp_path, through=NEXT, as_of="2026-12-07", fetcher=fetcher(failing))
    assert manifest["series"]["^IDX"]["last"] == NEXT and manifest["series"]["ETF"]["last"] == THROUGH
    assert "missing=1" in manifest["failures"]["ETF"] and "2026-12-02" in manifest["failures"]["ETF"]
    for broken in (bars("ETF", NEXT, bad=("2026-12-07",)), OSError("provider unreachable")):
        manifest = index.refresh(tmp_path, through=NEXT, as_of="2026-12-08", fetcher=fetcher({"^IDX": bars("^IDX", NEXT), "ETF": broken}))
        assert manifest["series"]["ETF"]["last"] == THROUGH and "ETF" in manifest["failures"]


def test_a_response_that_drops_a_stored_session_is_refused(tmp_path, decisions):
    index.refresh(tmp_path, through=THROUGH, as_of="2026-12-04", fetcher=fetcher({"^IDX": bars("^IDX"), "ETF": bars("ETF")}))
    table = index.read(tmp_path)
    extra = table[table.symbol.eq("ETF")].iloc[:1].assign(session_date="2026-11-22")  # a stored bar the provider no longer has
    index.write(tmp_path, pd.concat([table, extra]).sort_values(index.KEY).reset_index(drop=True), receipts={}, as_of="2026-12-04")
    manifest = index.refresh(tmp_path, through=THROUGH, as_of="2026-12-05", fetcher=fetcher({"^IDX": bars("^IDX"), "ETF": bars("ETF")}))
    assert "drops 1 stored session" in manifest["failures"]["ETF"]


def test_a_receipt_that_does_not_match_the_response_fails(tmp_path, decisions):
    def lying(symbol, start, root, through):
        return bars(symbol), dict(symbol=symbol, sha256="0" * 64)

    manifest = index.refresh(tmp_path, through=THROUGH, as_of="2026-12-04", fetcher=lying)
    assert set(manifest["failures"]) == {"^IDX", "ETF"} and manifest["current_rows"] == 0


def company_dataset(root, symbols):
    folder = root / index.COMPANY
    frames = []
    for symbol in symbols:
        frame = pd.read_csv(pd.io.common.BytesIO(bars(symbol)))
        frame.insert(0, "session_date", frame.Date.str[:10])
        frame.insert(0, "symbol", symbol)
        frames.append(frame.drop(columns=["Date"]))
    dataset.write_table(folder, "daily_bars", pd.concat(frames, ignore_index=True))
    manifest = dict(schema="company-fixture", benchmarks=symbols, files=dataset.inventory(folder))  # only daily_bars; the full member set is not needed here
    (folder / dataset.MANIFEST).write_bytes(sec.encoded(manifest))
    return manifest


def test_import_seeds_an_empty_dataset_from_the_company_bars_once(tmp_path, decisions):
    company_dataset(tmp_path, ["^IDX", "OTHER"])
    manifest = index.import_company(tmp_path, as_of="2026-12-04")
    assert manifest["imported"]["symbols"] == ["^IDX"] and manifest["series"] == {"^IDX": dict(first=START, last=THROUGH, sessions=9)}
    with pytest.raises(ValueError, match="already exists"):
        index.import_company(tmp_path)
    # the next refresh finds nothing changed for the imported series and adds the other
    manifest = index.refresh(tmp_path, through=THROUGH, as_of="2026-12-05", fetcher=fetcher({"^IDX": bars("^IDX"), "ETF": bars("ETF")}))
    assert manifest["imported"]["symbols"] == ["^IDX"] and set(manifest["series"]) == {"^IDX", "ETF"}
    assert int(index.read(tmp_path).realtime_end.ne("").sum()) == 0


def test_verify_detects_tampering(tmp_path, decisions):
    index.refresh(tmp_path, through=THROUGH, as_of="2026-12-04", fetcher=fetcher({"^IDX": bars("^IDX"), "ETF": bars("ETF")}))
    path = tmp_path / index.STAGED / index.TABLE
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(Exception):
        index.verify(tmp_path)


def test_the_index_dataset_is_a_sync_target_and_a_command():
    from carina import cli

    assert sync.DATASETS["index"] == index.STAGED
    assert "index" in cli.COMMANDS
