import json

import pandas as pd
import pytest

from carina import cli, crosscheck

LIMITS = dict(close_relative=0.0005, close_absolute=0.01, total_return=0.001, price_relative=0.001, volume_relative=0.25,
              dividend_relative=0.01, dividend_absolute=0.001)
DAYS = ["2023-01-03", "2023-01-04", "2023-01-05", "2023-01-06", "2023-01-09"]
RAW = [100.0, 102.0, 101.0, 52.0, 53.0]  # a 2-for-1 split on 01-06
DIVIDEND_DAY, SPLIT_DAY = "2023-01-05", "2023-01-06"


def primary():
    """Yahoo's view: prices and the 1.00 dividend split-adjusted, adjusted close from the dividend."""
    close = [c / 2 if d < SPLIT_DAY else c for c, d in zip(RAW, DAYS)]
    factor = 1 - 0.5 / close[1]
    rows = []
    for day, c in zip(DAYS, close):
        rows.append(dict(symbol="AAA", session_date=day, Open=c - 0.5, High=c + 1, Low=c - 1, Close=c,
                         **{"Adj Close": c * factor if day < DIVIDEND_DAY else c}, Volume=2000.0 if day < SPLIT_DAY else 1000.0,
                         Dividends=0.5 if day == DIVIDEND_DAY else 0.0, **{"Stock Splits": 2.0 if day == SPLIT_DAY else 0.0}, dataset="company"))
    return pd.DataFrame(rows)


def reference():
    rows = [dict(symbol="AAA", session_date=d, open=c - (1 if d < SPLIT_DAY else 0.5), high=c + (2 if d < SPLIT_DAY else 1),
                 low=c - (2 if d < SPLIT_DAY else 1), close=c, volume=1000.0) for d, c in zip(DAYS, RAW)]
    return pd.DataFrame(rows)


def action(kind, ex_date, symbol="AAA", **detail):
    return dict(action_type=kind, symbol=symbol, ex_date=ex_date, detail=json.dumps(dict(detail, ex_date=ex_date)))


def actions(*extra, split=True):
    rows = [action("cash_dividends", DIVIDEND_DAY, rate=1.0, foreign=False, special=False)]
    if split:
        rows.append(action("forward_splits", SPLIT_DAY, old_rate=1, new_rate=2))
    return pd.DataFrame([*rows, *extra])


def run(prim=None, ref=None, acts=None):
    findings, compared = crosscheck.compare(primary() if prim is None else prim, reference() if ref is None else ref,
                                            actions() if acts is None else acts, LIMITS,
                                            bars_start=DAYS[0], actions_start="2016-01-01", end=DAYS[-1])
    return findings, compared


def checks(findings):
    return sorted((f["check"], f["session_date"]) for f in findings)


def test_sources_that_agree_after_splits_and_dividends_have_no_findings():
    findings, compared = run()
    assert findings == []
    assert compared["CLOSE"] == 5 and compared["TOTAL_RETURN"] == 4 and compared["SPLIT"] == 1 and compared["DIVIDEND"] == 1


def test_a_different_close_is_a_close_and_a_total_return_finding():
    ref = reference()
    ref.loc[1, "close"] = 102.3  # 0.3%: beyond 0.05% and the cent
    findings, _ = run(ref=ref)
    assert checks(findings) == [("CLOSE", "2023-01-04"), ("TOTAL_RETURN", "2023-01-04"), ("TOTAL_RETURN", "2023-01-05")]
    close = findings[0]
    assert close["severity"] == "review" and close["primary"] == 51.0 and close["reference"] == 51.15

    ref.loc[1, "close"] = 102.008  # within 0.05% after the split adjustment
    assert run(ref=ref)[0] == []


def test_a_split_the_sources_disagree_on_is_one_finding_not_one_per_earlier_price():
    findings, _ = run(acts=actions(split=False))
    assert checks(findings) == [("SPLIT", SPLIT_DAY)]
    assert findings[0]["detail"] == "only in the primary" and findings[0]["primary"] == 2.0

    spin_off = action("spin_offs", SPLIT_DAY, source_symbol="AAA", new_symbol="BBB", source_rate=1, new_rate=0.5)
    findings, _ = run(acts=actions(spin_off, split=False))
    assert findings[0]["detail"] == "only in the primary; the reference records a spin-off that day"

    ratio = actions(split=False)
    ratio = pd.concat([ratio, pd.DataFrame([action("forward_splits", SPLIT_DAY, old_rate=1, new_rate=3)])], ignore_index=True)
    findings, _ = run(acts=ratio)
    assert [(f["check"], f["detail"], f["reference"]) for f in findings] == [("SPLIT", "ratios differ", 3.0)]


def test_dividends_are_compared_by_ex_date_and_split_adjusted_amount():
    net = actions()
    net.loc[0, "detail"] = json.dumps(dict(ex_date=DIVIDEND_DAY, rate=0.75, foreign=True))  # net of a 25% withholding
    findings, _ = run(acts=net)
    assert checks(findings) == [("DIVIDEND", DIVIDEND_DAY)]
    assert findings[0]["ratio"] == 0.75 and findings[0]["difference"] == 0.125

    extra = actions(action("cash_dividends", "2023-01-09", rate=0.2))
    findings, _ = run(acts=extra)
    assert [(f["session_date"], f["detail"], f["reference"]) for f in findings] == [("2023-01-09", "only in the reference", 0.2)]

    # The dividend is not part of the total-return check: Yahoo's adjusted close is
    # checked against its own dividend, and a dividend difference is reported once.
    assert not [f for f in run(acts=net)[0] if f["check"] == "TOTAL_RETURN"]


def test_actions_before_a_rename_belong_to_another_security():
    renamed = actions(action("cash_dividends", "2023-01-04", rate=9.0),  # the ticker's previous holder
                      dict(action_type="name_changes", symbol="AAA", ex_date="",
                           detail=json.dumps(dict(old_symbol="OLD", new_symbol="AAA", process_date="2023-01-05"))),
                      dict(action_type="name_changes", symbol="AAA", ex_date="",
                           detail=json.dumps(dict(old_symbol="AAA", new_symbol="AAA", process_date="2023-01-09"))))
    assert crosscheck.renamed(renamed) == {"AAA": "2023-01-05"}
    findings, compared = run(acts=renamed)
    assert findings == [] and compared["DIVIDEND"] == 1


def test_missing_sessions_and_report_only_differences():
    ref = reference().drop(index=2)
    ref.loc[0, "volume"] = 3000.0  # 50% more than Yahoo's split-adjusted 2000
    ref.loc[3, "high"] = 60.0
    findings, _ = run(ref=ref)
    assert [(f["check"], f["severity"], f["session_date"]) for f in findings if f["check"] != "TOTAL_RETURN"] == [
        ("SESSION_COVERAGE", "review", "2023-01-05"), ("HIGH", "report", "2023-01-06"), ("VOLUME", "report", "2023-01-03")]
    assert findings[0]["detail"] == "only in the primary"


def test_tolerances_are_the_callers_decision():
    assert crosscheck.tolerances(LIMITS) == LIMITS
    with pytest.raises(ValueError, match="cross_source"):
        crosscheck.tolerances({**LIMITS, "close_relative": -1})
    with pytest.raises(ValueError, match="cross_source"):
        crosscheck.tolerances({k: v for k, v in LIMITS.items() if k != "total_return"})
    assert crosscheck.tolerances({**LIMITS, "review_from": "2026-12-07"})["review_from"] == "2026-12-07"
    for bad in ("2026-13-01", "12/07/2026", 20261207):
        with pytest.raises(ValueError, match="review_from"):
            crosscheck.tolerances({**LIMITS, "review_from": bad})


def test_the_command_writes_the_report(tmp_path, monkeypatch, capsys):
    result = dict(window=dict(end=DAYS[-1]), review_findings=1, report_findings=0, counts={"CLOSE": dict(compared=5, findings=1)}, findings=[])
    monkeypatch.setattr(crosscheck, "report", lambda root: result)
    out = tmp_path / "reports" / "crosscheck.json"
    for _ in range(2):  # creates the folder, then replaces the report
        assert cli.main(["--data", str(tmp_path), "crosscheck", "alpaca", "--out", str(out)]) == 0
    assert json.loads(out.read_text()) == result and sorted(p.name for p in out.parent.iterdir()) == ["crosscheck.json"]
    assert capsys.readouterr().out.startswith('CROSSCHECK={"counts": {"CLOSE": 1}')
